"""Explicit table discovery: follow the modem's own pointers, never rank look-alikes.

Two md1rom structures lead to every combo table, on every family examined:

  mount table   rows of {u4 region tag | u28 source, u32 runtime VA, u32 length},
                one row per bank and profile column. Consecutive rows are
                contiguous in md1drdi, so the table proves itself by tiling the
                image from its first byte without a gap.

  root vector   N consecutive words, one per live profile of a bank. Word p is
                the runtime address, inside profile p's image, of a
                zero-terminated pointer list. The setters that install a profile
                (NL1_CAP_Drdi_Set_Rf_Band_Linkage_Comb and friends) index the
                vector by profile and walk the list to its zero.

A list therefore has a stated start (the root) and a stated end (the zero).
Nothing is trimmed, nothing is chosen because it is longest or nearest. When
the firmware does not single out one answer the caller must refuse.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field

import numpy as np

ROM_BASE = 0x90000000    # md1rom load address; only needed to name RAM copies
STUB_BYTES = 0x40        # unused profile columns hold a small zero-filled image
MIN_ROWS = 32
WITNESS_SPAN = 0x200     # the count words sit in the same root block


@dataclass(frozen=True)
class MountTable:
    offset: int
    tag: int
    base: int            # source value of the first md1drdi byte (0 on newer images)
    columns: int
    banks: tuple         # ((va, ((source_offset, length), ...per column)), ...)
    covered: int         # bytes of md1drdi the rows tile


@dataclass
class RootVector:
    offset: int                       # md1rom file offset of word 0
    lists: list                       # per profile: runtime addresses, zero excluded
    starts: list                      # per profile: file offset of the list
    code_refs: tuple = ()             # md1rom offsets of instructions loading this vector
    aliases: list = field(default_factory=list)   # stray words that point into the same lists

    @property
    def counts(self):
        return [len(x) for x in self.lists]


class RomIndex:
    """Aligned words of md1rom plus the addresses its code materialises."""

    def __init__(self, rom: bytes):
        self.rom = rom
        self.words = np.frombuffer(rom, dtype="<u4", count=len(rom) // 4)
        half = np.frombuffer(rom, dtype="<u2", count=len(rom) // 2)
        # nanoMIPS ADDIUPC[48]: 0x6003 | rt << 5, then a 32-bit displacement
        # from the next instruction. PC-relative, so no load address is assumed.
        at = np.flatnonzero((half[:-2] & 0xFC1F) == 0x6003)
        target = (at.astype(np.int64) * 2 + 6 + half[at + 1]
                  + (half[at + 2].astype(np.int64) << 16)) & 0xFFFFFFFF
        order = np.argsort(target, kind="stable")
        self._target, self._site = target[order], at[order] * 2
        # ADDIU[48] / LI[48]: 0x6001 / 0x6000 | rt << 5, then an absolute
        # address. Table[index] is often reached this way.
        fixed = np.flatnonzero((half[:-2] & 0xFC1E) == 0x6000)
        value = (half[fixed + 1] + (half[fixed + 2].astype(np.int64) << 16) - ROM_BASE) & 0xFFFFFFFF
        self._fixed_site, self._fixed_target = fixed * 2, value
        self.copies = self._boot_copies(half, at, target)

    def _boot_copies(self, half, at, target) -> list:
        """(md1rom source, runtime destination) of initialised data.

        Boot code loads the source, clears its alias bits with EXT rt,rs,0,28 and
        then loads the destination. Registers and the instruction gap differ
        between builds, so only that sequence is required.
        """
        reg, out = (half[at] >> 5) & 31, []
        where = {int(a): int(t) for a, t in zip(at, target)}
        stripped = np.zeros(len(at), dtype=np.int64)
        for gap in (4, 3, 2, 1):
            e = np.minimum(at + 2 + gap, len(half) - 2)
            hit = ((half[e] & 0xFC1F) == (0x8000 | reg)) & (half[e + 1] == 0xF6C0)
            stripped[hit] = gap
        for i in np.flatnonzero(stripped).tolist():
            source, after = int(target[i]) & 0x0FFFFFFF, int(at[i]) + 4 + int(stripped[i])
            dest = next((where[k] for k in range(after, after + 8) if k in where), None)
            if dest is not None and dest >= len(self.rom) and source < len(self.rom):
                out.append((source, (dest + ROM_BASE) & 0xFFFFFFFF))
        return sorted(set(out))

    def runtime(self, offset: int) -> list:
        """Runtime addresses an md1rom offset is copied to at boot."""
        # Copy lengths are not decoded: the region that applies is the last one
        # that starts at or before the offset.
        start = max((src for src, _ in self.copies if src <= offset), default=None)
        out = []
        for src, dest in self.copies:
            if src == start:
                va = (dest + offset - src) & 0xFFFFFFFF
                out += [va, (va & 0x1FFFFFFF) + 0x10000000, (va & 0x1FFFFFFF) | 0x80000000]
        return out

    def code_refs(self, offset: int) -> tuple:
        """Instructions that load this md1rom offset or its boot-time RAM copy."""
        out = set()
        for want in {offset, *((va - ROM_BASE) & 0xFFFFFFFF for va in self.runtime(offset))}:
            lo, hi = np.searchsorted(self._target, [want, want + 1])
            out.update(int(x) for x in self._site[lo:hi])
        return tuple(sorted(out))

    def table_loads(self, offset: int) -> tuple:
        """code_refs plus instructions that name the address outright."""
        return tuple(sorted({*self.code_refs(offset),
                             *self._fixed_site[self._fixed_target == offset].tolist()}))

    def loads_near(self, site: int, reach: int) -> dict:
        """md1rom offset -> instructions within ``reach`` of ``site`` that load it."""
        out = {}
        for sites, targets in ((self._site, self._target), (self._fixed_site, self._fixed_target)):
            keep = (np.abs(sites - site) < reach) & (targets < len(self.rom))
            for at, target in zip(sites[keep].tolist(), targets[keep].tolist()):
                out.setdefault(target, []).append(at)
        return out


def find_mount_tables(index: RomIndex, drdi: bytes) -> list:
    """Every coherent bank x profile table that tiles md1drdi from byte 0."""
    w = index.words.astype(np.int64)
    n = len(w) - 5
    if n <= 0:
        return []
    source, tag, length = w & 0x0FFFFFFF, w >> 28, w[2:]
    chained = ((tag[:n] == tag[3:n + 3]) & (length[:n] >= 0x10) & (length[:n] <= len(drdi))
               & (source[3:n + 3] == source[:n] + length[:n]))
    found, seen = [], set()
    for start in np.flatnonzero(chained).tolist():
        if start in seen:
            continue
        rows, at = [start], start
        while at < n and chained[at]:
            seen.add(at)
            at += 3
            rows.append(at)
        if len(rows) < MIN_ROWS:
            continue
        base = int(source[start])
        cells = [(int(w[r + 1]), int(source[r]) - base, int(w[r + 2])) for r in rows]
        covered = cells[-1][1] + cells[-1][2]
        # A non-zero base is only known from the table itself, so the tiling has
        # to account for the whole image before that base is believed.
        if covered > len(drdi) or (base and covered != len(drdi)):
            continue
        banks = []
        for va, src, ln in cells:
            if not banks or banks[-1][0] != va:
                banks.append((va, []))
            banks[-1][1].append((src, ln))
        widths = {len(cols) for _, cols in banks}
        if len(widths) != 1 or len({va for va, _ in banks}) != len(banks) or widths == {1}:
            continue
        found.append(MountTable(start * 4, int(tag[start]), base, widths.pop(),
                                tuple((va, tuple(cols)) for va, cols in banks), covered))
    return found


def is_stub(drdi: bytes, source: int, length: int) -> bool:
    return length <= STUB_BYTES and not any(drdi[source:source + length])


def terminated_list(im, va: int):
    """(file offset, pointers) of a zero-terminated list wholly inside ``im``."""
    if va % 4:
        return None
    off = im.resolve(va, 4)
    if off is None:
        return None
    at, step, parts = off, 256, []
    while True:
        count = min(step, (im.end_source - at) // 4)
        if count <= 0:
            return None                       # ran off the image: no terminator
        block = np.frombuffer(im.drdi, dtype="<u4", count=count, offset=at).astype(np.int64)
        zero = np.flatnonzero(block == 0)
        if len(zero):
            block = block[:zero[0]]
        raw = np.where(block >= im.alias, block - im.alias, block) if im.alias else block
        if ((raw < im.bank_va) | (raw >= im.end_va)).any():
            return None
        parts += block.tolist()
        if len(zero):
            return off, parts
        at, step = at + 4 * count, step * 4


def find_root_vectors(index: RomIndex, images: list) -> list:
    """Words in md1rom that root one non-empty list in every live profile.

    ``images`` must be the bank's live profiles in column order. A stray word
    can also land inside a real list and then roots a valid *tail* of it; such
    a hit shares every terminator with the full list and is recorded as an
    alias, not offered as a second table.
    """
    if not images:
        return []
    words, total = index.words, len(images)
    bounds = [(im.bank_va + im.alias, im.end_va + im.alias) for im in images]
    at = np.flatnonzero((words >= bounds[0][0]) & (words < min(bounds[0][1], 1 << 32)))
    at = at[at + total <= len(words)]
    for k, (lo, hi) in enumerate(bounds[1:], 1):
        column = words[at + k]
        at = at[(column >= lo) & (column < min(hi, 1 << 32))]
    cache, vectors = {}, []
    for i in at.tolist():
        lists, starts = [], []
        for k, im in enumerate(images):
            key = k, int(words[i + k])
            if key not in cache:
                cache[key] = terminated_list(im, key[1])
            if not cache[key] or not cache[key][1]:
                break
            starts.append(cache[key][0])
            lists.append(cache[key][1])
        else:
            vectors.append(RootVector(i * 4, lists, starts, index.code_refs(i * 4)))
    kept = []
    # Longest first, so a full list is seen before its tails.
    for v in sorted(vectors, key=lambda v: (-sum(v.counts), not v.code_refs, v.offset)):
        ends = [s + 4 * n for s, n in zip(v.starts, v.counts)]
        parent = next((k for k in kept if ends == [s + 4 * n for s, n in zip(k.starts, k.counts)]), None)
        # A vector loaded by code is never written off as a stray word.
        if parent is not None and (not v.code_refs or v.starts == parent.starts):
            parent.aliases.append(v.offset)
        else:
            kept.append(v)
    return sorted(kept, key=lambda v: v.offset)


def single_out(vectors: list) -> list:
    """Vectors the code loads outrank vectors nothing is seen to load."""
    loaded = [v for v in vectors if v.code_refs]
    return loaded or vectors


def count_witness(rom: bytes, vector: RootVector) -> dict:
    """The root block also stores the list lengths: per profile, or the maximum.

    This is a second statement by the firmware of a number the terminators
    already gave us. The per-profile list is word aligned, and an odd number of
    entries is padded with 0xFFFF, which keeps chance matches out.
    """
    counts = vector.counts
    if max(counts) > 0xFFFF:
        return {}
    lo, hi = max(0, vector.offset - WITNESS_SPAN), vector.offset + WITNESS_SPAN
    block, out = rom[lo:hi], {}
    padded = counts + [0xFFFF] * (len(counts) % 2)
    for name, values, align in (("per_profile_counts", padded, 4), ("max_count", [max(counts)], 2)):
        pattern, at = struct.pack("<%dH" % len(values), *values), -1
        while (at := block.find(pattern, at + 1)) >= 0:
            if (lo + at) % align == 0:
                out[name] = lo + at
                break
    return out
