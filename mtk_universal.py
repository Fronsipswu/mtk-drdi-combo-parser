"""Inputs:
    md1rom + md1drdi, or md1rom + Tensor-style md1drdi_hdr + md1drdi_data.
    --image accepts a packaged modem image or extracted-parts directory;
    mtk_containers unwraps recognized layers before container/grammar discovery."""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import struct
import sys
import traceback
from collections import Counter, defaultdict
from dataclasses import dataclass, replace, field
from pathlib import Path
from typing import Iterable, Optional

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None

HERE = Path(__file__).resolve().parent

def _import_shared():
    """Locate the project's shared exporter.

    mtk_export.py sits next to this file and includes the 0xB826 encoder.
    Search order: this folder, MTK_SHARED env var, ./shared.  Fail loudly
    rather than silently parsing with no ability to export.
    """
    cands = [HERE]
    env = os.environ.get("MTK_SHARED")
    if env:
        cands.append(Path(env))
    cands += [HERE / "shared"]
    tried = []
    for c in cands:
        tried.append(str(c))
        if (c / "mtk_export.py").is_file():
            sys.path.insert(0, str(c))
            import mtk_export as _m
            return _m, str(c)
    raise SystemExit("cannot locate mtk_export.py (shared exporter). Tried:"
                     + "".join("\n  " + t for t in tried)
                     + "\nSet MTK_SHARED to the directory that holds it.")

export, SHARED = _import_shared()

import mtk_bcs
import mtk_roots
from mtk_export import write_b0cd_v41
from mtk_tensor_secondary import decode_tensor_secondary
from mtk_trace import write_trace

VERSION = "0.8-bcs"

U32 = struct.Struct("<I")
D16 = struct.Struct("<IIII")
NRREC = struct.Struct("<HBB")
# Bandwidth-enum families proven in the corpus. New families must be
# added here explicitly -- the tool refuses to extrapolate an enum it has not
# seen, because a wrong bandwidth dictionary produces plausible-looking but
# wrong output, which is the exact failure mode this project treats as worst.
BW_FAMILIES = {
    "modern20": (5, 10, 15, 20, 25, 30, 40, 50, 60, 80,
                 100, 200, 400, 35, 45, 70, 90, 800, 1600, 2000),
    "legacy14": (5, 10, 15, 20, 25, 30, 40, 50, 60, 80,
                 90, 100, 200, 400),
    "nr15_13": (5, 10, 15, 20, 25, 30, 40, 50, 60, 80, 100, 200, 400),
}
BW20 = BW_FAMILIES["modern20"]
# Bandwidth dictionary for FeatureObj bw_code, per ROM family. The legacy14
# list found in md1rom (90 inserted before 100) is NOT the feature-code enum:
# MD800 feature objects use the 13-entry order shared with NR15 and the
# modern20 prefix (code 10 = 100 MHz). Proof on RG620T-EG: a captured UE
# capability advertises n40/n41/n77/n78/n79 at 100 MHz (never 90) where the
# feature objects carry code 10, while codes 8/9 = 60/80 MHz match the capture;
# the MD800 absent sentinel 03 0d 01 is "one past a 13-entry enum", the same
# convention as modern 03 14 01 (one past 20). The legacy14 site is still used
# to locate the neighbouring class-weight and band-map tables.
FEATURE_BW = {"legacy14": BW_FAMILIES["nr15_13"]}

LTE_WEIGHT_PREFIX = bytes((1, 2, 2, 3, 4, 5))
NR_WEIGHT_PREFIX = bytes((1, 2, 2, 3, 4, 2, 3, 4, 5, 6, 7, 8))
LTE_WEIGHTS_EXPECTED = (1, 2, 2, 3, 4, 5)
BANDMAP_PREFIX = bytes(list(range(49)) + list(range(65, 72)))
BANDMAP_LEN = 96
MAX_CLASS_WEIGHT = 32        # no observed class aggregates more than 32 carriers
MAX_LTE_BAND = 90            # highest real entry in every observed band map
ROW_DECODER_REACH = 0x1000   # bytes around the row decoder's bandwidth-enum load
MIN_UL_CAP_ROWS = 3          # shortest believable per-band uplink cap table
SCS = {0: 15, 1: 30, 2: 60, 3: 120, 4: 240}
DL_MIMO = {0: 2, 1: 4, 2: 8}
UL_MIMO = {0: 1, 1: 2, 2: 4}
LTE_UL_ABSENT = 6
NR_UL_ABSENT_CANON = 0x1C    # value the shared exporter expects; see RomTables.nr_ul_absent
SUPPORTED_BAND_SLOTS = 40
SUPPORTED_BAND_PAD = 0xFFFD


class UniversalError(RuntimeError):
    pass


class CheckError(UniversalError):
    pass


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def find_all(buf: bytes, pat: bytes, limit: Optional[int] = None) -> list[int]:
    out, start = [], 0
    while True:
        p = buf.find(pat, start)
        if p < 0:
            break
        out.append(p)
        if limit is not None and len(out) >= limit:
            break
        start = p + 1
    return out


def u16(buf: bytes, o: int) -> int:
    return struct.unpack_from("<H", buf, o)[0]


def u32(buf: bytes, o: int) -> int:
    return struct.unpack_from("<I", buf, o)[0]


@dataclass
class Issue:
    level: str
    code: str
    message: str
    context: dict = field(default_factory=dict)


@dataclass
class Reporter:
    issues: list[Issue] = field(default_factory=list)
    checks: list[dict] = field(default_factory=list)

    def info(self, code: str, msg: str, **ctx):
        self.issues.append(Issue("info", code, msg, ctx))

    def warn(self, code: str, msg: str, **ctx):
        self.issues.append(Issue("warning", code, msg, ctx))

    def fail(self, code: str, msg: str, **ctx):
        self.issues.append(Issue("error", code, msg, ctx))

    def check(self, name: str, passed: bool, **data):
        self.checks.append({"name": name, "passed": bool(passed), **data})
        if not passed:
            raise CheckError(f"check failed: {name}: {data}")

    def as_dict(self):
        return {
            "issues": [dataclasses.asdict(x) for x in self.issues],
            "checks": self.checks,
        }


@dataclass(frozen=True)
class RomTables:
    bw: tuple[int, ...]
    nr_weights: tuple[int, ...]
    lte_weights: tuple[int, ...]
    lte_band_map: tuple[int, ...]
    bw_off: int
    nr_weights_off: int
    lte_weights_off: int
    band_map_off: int
    bw_family: str = "modern20"
    band_map_off_alternatives: tuple[int, ...] = ()
    ul_caps: tuple[tuple[int, int], ...] = ()      # (NR band, highest uplink MHz)
    ul_caps_off: Optional[int] = None
    ul_caps_loaded_by: tuple[int, ...] = ()

    def uplink_mhz(self, band: int, code: int) -> int:
        """Uplink bandwidth after the per-band cap the row decoder applies."""
        return min(self.bw[code], dict(self.ul_caps).get(band, self.bw[code]))

    @property
    def nr_ul_absent(self) -> frozenset:
        """UL-class byte values meaning "this component carries no uplink".

        Firmware-dependent, and never to be hardcoded: 0x1c on modern
        Dimensity, additionally 0xff on Tensor, 0x11 on the MD800 legacy
        family.  The rule that generalises is structural rather than numeric --
        a UL byte with no weight in the discovered NR class table cannot denote
        carriers, so it must be an absent marker.  The claim is then *proved*
        per profile by the UL feature-closure check in FeatureResolver, which
        requires exactly zero active UL feature objects for every component
        that uses one.
        """
        w = self.nr_weights
        return frozenset(v for v in range(256) if v >= len(w) or w[v] == 0)

    def as_dict(self):
        d = dataclasses.asdict(self)
        d["nr_class_table_len"] = len(self.nr_weights)
        d["nr_ul_absent_low_values"] = sorted(v for v in self.nr_ul_absent if v < 64)[:12]
        for k in ("bw_off", "nr_weights_off", "lte_weights_off", "band_map_off"):
            d[k] = hex(d[k])
        d["ul_caps_off"] = None if self.ul_caps_off is None else hex(self.ul_caps_off)
        d["ul_caps_loaded_by"] = [hex(x) for x in self.ul_caps_loaded_by]
        d["band_map_off_alternatives"] = [hex(x) for x in self.band_map_off_alternatives]
        return d


def _bw_sites(rom: bytes, family: Optional[str] = None) -> list:
    """Locate every occurrence of a known bandwidth enum family.

    NR15 images may also carry the plain 14-entry list for other uses, so the
    NR15 loader names the family it needs instead of taking what turns up first.
    """
    out = []
    for fam, tbl in (() if family == "nr15_13" else BW_FAMILIES.items()):
        pat = struct.pack("<%dH" % len(tbl), *tbl)
        for o in find_all(rom, pat):
            # A short family must be terminated, otherwise we would clip a
            # longer table that merely shares a prefix.
            if len(tbl) < 20:
                if o + len(pat) + 2 > len(rom) or u16(rom, o + len(pat)) != 0:
                    continue
            out.append((fam, o, tbl))
    if not out:
        # NR15 stores {u8 enum, u8 pad, u16 MHz}, including an enum-13
        # terminator. Its unrelated 15-entry RF-frequency table is NOT the
        # NR feature enum (indices 9 and 10 have different meanings).
        tbl = BW_FAMILIES["nr15_13"]
        pat = b"".join(struct.pack("<BBH", i, 0, bw) for i, bw in enumerate(tbl))
        pat += struct.pack("<BBH", len(tbl), 0, 0)
        out.extend(("nr15_13", o, tbl) for o in find_all(rom, pat))
    return out


def _read_nr_weights(rom: bytes, off: int, cap: int = 96) -> tuple:
    """Read the NR class-weight table without assuming a terminator byte.

    Modern firmware ends the table with 0xff.  The MD800 legacy family does
    not -- it simply runs into unrelated data.  The portable rule is that a
    class weight is a small carrier count, so the table ends at the first byte
    that cannot be one.  Interior zeros are kept: they are unused class slots,
    and dropping them would shift every later class index.
    """
    vals = []
    for i in range(cap):
        if off + i >= len(rom):
            break
        b = rom[off + i]
        if b == 0xFF or b > MAX_CLASS_WEIGHT:
            break
        vals.append(b)
    while len(vals) > len(NR_WEIGHT_PREFIX) and vals[-1] == 0:
        # Trailing zeros carry no information; keeping the table minimal makes
        # "no weight" and "index out of range" the same statement.
        vals.pop()
    return tuple(vals)


def _lte_weight_sites(rom: bytes) -> list:
    return [o for o in find_all(rom, LTE_WEIGHT_PREFIX)
            if o + 8 <= len(rom) and rom[o + 6] == 0 and rom[o + 7] in (0, 0xFF)]


def _band_map_sites(rom: bytes) -> list:
    out = []
    for o in find_all(rom, BANDMAP_PREFIX):
        if o + BANDMAP_LEN > len(rom):
            continue
        # Byte 95 terminates the map.  Both 0x00 and 0xff are observed.
        if rom[o + BANDMAP_LEN - 1] not in (0, 0xFF):
            continue
        out.append(o)
    return out


def _loaded(index, sites, offset=lambda s: s):
    """Copies that modem code loads outrank copies nothing is seen to load."""
    return [s for s in sites if index.code_refs(offset(s))] or list(sites)


def _agreed_nr_weights(rom: bytes, sites) -> tuple:
    """Weights every loaded copy agrees on; a class past the first disagreement
    has no proven carrier count, so a row that uses it will not decode."""
    copies = [_read_nr_weights(rom, o) for o in sites]
    out = []
    for column in zip(*copies):
        if len(set(column)) > 1:
            break
        out.append(column[0])
    return tuple(out)


def _usable_band_map(raw: bytes) -> tuple:
    """Slots above MAX_LTE_BAND are reserved markers (252..255), not bands."""
    return tuple(b if b <= MAX_LTE_BAND else 0 for b in raw)


def _read_ul_caps(rom: bytes, off: int, bw) -> tuple:
    """Rows of {u16 band, u16 bandwidth code, u16 MHz} whose code and MHz agree."""
    rows = []
    while off + 6 <= len(rom):
        band, code, mhz = struct.unpack_from("<3H", rom, off)
        if not (rows[-1][0] if rows else 0) < band <= 512 or code >= len(bw):
            break
        if bw[code] != mhz:
            if len(rows) >= MIN_UL_CAP_ROWS:
                raise UniversalError("uplink bandwidth cap at %#x: n%d says %d MHz but its code means %d MHz"
                                     % (off, band, mhz, bw[code]))
            break
        rows.append((band, mhz))
        off += 6
    return tuple(rows)


def discover_uplink_caps(rom: bytes, index, bw, bw_offsets, weight_offsets) -> tuple:
    """(rows, md1rom offset, loading instructions) of the per-band uplink cap.

    The row decoder copies a carrier's uplink bandwidth from the feature table
    and then lowers it to this table's value. The table is taken from that code:
    it has to be loaded next to both the bandwidth enum and the class weights.
    """
    found = {}
    for site in {s for off in bw_offsets for s in index.table_loads(off)}:
        near = index.loads_near(site, ROW_DECODER_REACH)
        if not any(off in near for off in weight_offsets):
            continue
        for off, sites in near.items():
            rows = _read_ul_caps(rom, off, bw)
            if len(rows) >= MIN_UL_CAP_ROWS:
                found.setdefault(off, (rows, set()))[1].update(sites)
    if len(found) > 1:
        raise UniversalError("more than one uplink bandwidth cap table is loaded by the row decoder: "
                             + ", ".join(map(hex, sorted(found))))
    for off, (rows, sites) in found.items():
        return rows, off, tuple(sorted(sites))
    return (), None, ()


def discover_rom_tables(rom: bytes, rep: Reporter, index=None, family=None) -> RomTables:
    """Read the ROM dictionaries; where copies disagree, the code decides."""
    index = index or mtk_roots.RomIndex(rom)
    bws = _loaded(index, _bw_sites(rom, family), lambda s: s[1])
    if not bws:
        raise UniversalError(
            "no known MTK bandwidth enum found in md1rom. Known families: "
            + ", ".join("%s(%d entries)" % (k, len(v)) for k, v in BW_FAMILIES.items())
            + ". A new family must be added explicitly rather than inferred.")
    fams = set(f for f, _, _ in bws)
    if len(fams) > 1:
        raise UniversalError("md1rom matches more than one bandwidth enum family: %s" % sorted(fams))

    maps = _band_map_sites(rom)
    if not maps:
        raise UniversalError("no validated 96-byte LTE internal-band map found in md1rom")
    ltes = _loaded(index, _lte_weight_sites(rom))
    if not ltes:
        raise UniversalError("no validated LTE class-weight table found in md1rom")
    nrs = _loaded(index, find_all(rom, NR_WEIGHT_PREFIX))
    if not nrs:
        raise UniversalError("NR class-weight prefix 1,2,2,3,4,2,3,4,5,6,7,8 not found in md1rom")

    fam, bw_off, tbl = bws[0]
    bw = tuple(FEATURE_BW.get(fam, tbl))
    nrw = _agreed_nr_weights(rom, nrs)
    # Copies differ only in how they fill reserved slots; a difference in a
    # usable slot would rename bands, so it is a refusal and not a preference.
    bandmaps = {_usable_band_map(rom[o:o + BANDMAP_LEN]) for o in maps}
    if len(bandmaps) > 1:
        raise UniversalError("md1rom holds LTE band maps that disagree on real bands: "
                             + ", ".join(map(hex, maps)))
    rep.info("rom_tables", "read the ROM dictionaries", bw_family=fam, bw_entries=len(bw),
             bw_off=hex(bw_off), bw_loaded_by=[hex(x) for x in index.code_refs(bw_off)],
             nr_weights=[hex(o) for o in nrs], lte_weights=[hex(o) for o in ltes],
             band_maps=[hex(o) for o in maps], nr_class_table_len=len(nrw))
    caps, caps_off, caps_sites = discover_uplink_caps(rom, index, bw, [o for _, o, _ in bws], nrs)
    if caps:
        rep.info("uplink_caps", "read the per-band uplink bandwidth cap", rom_offset=hex(caps_off),
                 mhz={"n%d" % b: m for b, m in caps})
    elif fam == "modern20":
        rep.warn("uplink_caps", "no uplink bandwidth cap table found next to the row decoder; "
                    "uplink bandwidths are exported as stored and may be too high on a few bands")
    return RomTables(bw, nrw, LTE_WEIGHTS_EXPECTED, bandmaps.pop(), bw_off, nrs[0], ltes[0], maps[0],
                     bw_family=fam, band_map_off_alternatives=tuple(maps[1:]),
                     ul_caps=caps, ul_caps_off=caps_off, ul_caps_loaded_by=caps_sites)


@dataclass
class Image:
    bank_va: int
    profile: int
    source_offset: int
    length: int
    relocation: int
    drdi: bytes
    label: str = ""
    alias: int = 0
    @property
    def end_source(self) -> int:
        return self.source_offset + self.length

    @property
    def end_va(self) -> int:
        return self.bank_va + self.length

    def resolve(self, va: int, size: int = 1) -> Optional[int]:
        # Runtime pointers may carry a loader-defined alias (Tensor uses 0x60000000).
        raw = va - self.alias if self.alias and va >= self.alias else va
        off = raw - self.relocation
        if self.source_offset <= off and off + size <= self.end_source:
            return off
        return None

    def contains_va(self, va: int, size: int = 1) -> bool:
        return self.resolve(va, size) is not None

    def read(self, va: int, size: int) -> Optional[bytes]:
        o = self.resolve(va, size)
        return None if o is None else self.drdi[o:o + size]

    def u32(self, va: int) -> Optional[int]:
        o = self.resolve(va, 4)
        return None if o is None else u32(self.drdi, o)

    def u16(self, va: int) -> Optional[int]:
        o = self.resolve(va, 2)
        return None if o is None else u16(self.drdi, o)

    def to_dict(self):
        return {
            "bank_va": hex(self.bank_va), "profile": self.profile,
            "source_offset": hex(self.source_offset), "length": self.length,
            "relocation": hex(self.relocation), "alias": hex(self.alias), "label": self.label,
        }


@dataclass
class Bank:
    bank_va: int
    images: list[Image]
    table_index: int = -1

    @property
    def live_profiles(self):
        return [x.profile for x in self.images]

    def to_dict(self):
        return {"table_index": self.table_index, "bank_va": hex(self.bank_va),
                "live_profiles": self.live_profiles,
                "images": [x.to_dict() for x in self.images]}


class BaseLoader:
    name = "base"
    bw_family: Optional[str] = None      # set by a loader that needs one enum format
    def __init__(self, rom: bytes, drdi: bytes, rep: Reporter):
        self.rom, self.drdi, self.rep = rom, drdi, rep
        self.index = mtk_roots.RomIndex(rom)
        self.tables = discover_rom_tables(rom, rep, self.index, self.bw_family)
        self.banks: list[Bank] = []
        # stage -> {"status", "basis", ...}: how each table was found. Written
        # to report.json so a reader can see what a result rests on.
        self.evidence: dict[str, dict] = {}

    def list_banks(self) -> list[Bank]:
        return self.banks

    def capability(self) -> "CapabilityRoots":
        if not hasattr(self, "_capability"):
            self._capability = locate_candidates(self, self.rep)
        return self._capability

    def capability_bank(self) -> Bank:
        return self.capability().bank

    def lte_tables(self, cap: Bank, rep: Reporter):
        """Return (bank, {profile: [Combo]}) for the LTE CA namespace."""
        if not hasattr(self, "_lte"):
            self._lte = locate_lte(self, rep)
        return self._lte

    def lte_rows(self, bank: Bank) -> dict:
        """LTE CA rows physically stored in ``bank`` (empty for any other bank)."""
        lte_bank, rows = self.lte_tables(self.capability_bank(), self.rep)
        return rows if lte_bank is bank else {}


def discover_supported_band_list(loader: BaseLoader, bank: Optional[Bank],
                                 rat: str, rep: Reporter) -> dict:
    """Recover a firmware-authentic standalone supported-band list.

    Modern DRDI profiles carry a fixed 40-entry u16 table: a strictly
    increasing prefix of 3GPP band numbers followed by 0xfffd padding.  This
    is a different namespace from CA/EN-DC CandidateNodes.  A band can be
    supported for standalone operation without appearing in any stored CA
    row, so it must be reported separately rather than fabricated into an
    ``A``-class combination.

    Shape alone is not accepted.  The table's runtime address must also be
    referenced by an aligned word in md1rom, independently proving that the
    data is an initialized firmware object rather than a coincidental sorted
    sequence.  The bank role supplies the RAT: Bank 5-style LTE and Bank
    6-style NR tables use the same framing.
    """
    if bank is None or not bank.images:
        return {}
    rat = rat.upper()
    max_band = MAX_LTE_BAND if rat == "LTE" else 1024
    slot_bytes = 2 * SUPPORTED_BAND_SLOTS
    if np is not None:
        words = np.frombuffer(loader.rom, dtype="<u4", count=len(loader.rom) // 4)
    else:
        words = None
    profiles = {}
    for im in bank.images:
        lo = im.bank_va + im.alias
        hi = lo + im.length
        if words is not None:
            ptr_values = sorted(set(int(words[i]) for i in np.flatnonzero(
                (words >= lo) & (words + slot_bytes <= hi))))
        else:
            ptr_values = sorted(set(
                u32(loader.rom, o) for o in range(0, len(loader.rom) - 3, 4)
                if lo <= u32(loader.rom, o) and u32(loader.rom, o) + slot_bytes <= hi))
        candidates = []
        for va in ptr_values:
            off = im.resolve(va, slot_bytes)
            if off is None:
                continue
            vals = struct.unpack_from("<40H", im.drdi, off)
            try:
                used = vals.index(SUPPORTED_BAND_PAD)
            except ValueError:
                continue
            bands = vals[:used]
            if not (8 <= len(bands) < SUPPORTED_BAND_SLOTS):
                continue
            if (any(not (1 <= b <= max_band) for b in bands)
                    or any(a >= b for a, b in zip(bands, bands[1:]))
                    or any(v != SUPPORTED_BAND_PAD for v in vals[used:])):
                continue
            refs = tuple(find_all(loader.rom, struct.pack("<I", va)))
            candidates.append((off, va, tuple(bands), refs))
        # Duplicate ROM references to the same object collapse above.  More
        # than one differently-valued object would make the role ambiguous;
        # report it instead of silently selecting a convenient table.
        distinct = {c[2] for c in candidates}
        if len(distinct) > 1:
            rep.warn("supported_band_list_ambiguous",
                     "multiple differently-valued ROM-referenced supported-band lists in one profile",
                     rat=rat, bank_index=bank.table_index, profile=im.profile,
                     candidates=len(candidates))
            continue
        if candidates:
            off, va, bands, refs = min(candidates, key=lambda c: c[0])
            profiles[str(im.profile)] = {
                "bands": list(bands),
                "relative_off": hex(off - im.source_offset),
                "runtime_va": hex(va),
                "rom_pointer_refs": [hex(x) for x in refs],
            }
            rep.info("supported_band_list",
                     "recovered ROM-referenced standalone supported-band list",
                     rat=rat, bank_index=bank.table_index, profile=im.profile,
                     relative_off=hex(off - im.source_offset), bands=list(bands),
                     rom_pointer_refs=[hex(x) for x in refs])
    if not profiles:
        return {}
    sets = [set(v["bands"]) for v in profiles.values()]
    union = sorted(set().union(*sets))
    intersection = sorted(set.intersection(*sets))
    return {"rat": rat, "bank_index": bank.table_index,
            "bank_va": hex(bank.bank_va), "profiles": profiles,
            "union": union, "intersection": intersection,
            "profiles_consistent": all(s == sets[0] for s in sets[1:])}


def discover_supported_bands(loader: BaseLoader, cap: Bank,
                             lte_bank: Optional[Bank], rep: Reporter) -> dict:
    """Return standalone LTE/NR support separately from combination rows."""
    if isinstance(loader, Nr15Loader):
        return loader.decoder.supported_bands()
    out = {}
    lte = discover_supported_band_list(loader, lte_bank, "LTE", rep)
    nr = discover_supported_band_list(loader, cap, "NR", rep)
    if lte:
        out["lte"] = lte
    if nr:
        out["nr"] = nr
    return out


def annotate_band_participation(support: dict, capability_combos,
                                lte_combos) -> dict:
    """Add combination participation without treating support as a combo."""
    if "lte" in support:
        participating = sorted({c.band for row in lte_combos for c in row.lte})
        supported = set(support["lte"]["union"])
        support["lte"]["combination_participating"] = participating
        support["lte"]["supported_without_lte_ca_row"] = sorted(supported - set(participating))
    if "nr" in support:
        participating = sorted({c.band for row in capability_combos for c in row.nr})
        supported = set(support["nr"]["union"])
        support["nr"]["combination_participating"] = participating
        support["nr"]["supported_without_nr_combination_row"] = sorted(supported - set(participating))
    return support


def write_supported_bands(support: dict, out_dir: Path, stem: str) -> Optional[Path]:
    """Write a human-readable supported-band inventory when one is proved."""
    if not support:
        return None
    lines = ["# Firmware-supported bands; these are not synthetic CA combinations."]
    for key, label, missing_key in (
            ("lte", "LTE", "supported_without_lte_ca_row"),
            ("nr", "NR", "supported_without_nr_combination_row")):
        item = support.get(key)
        if not item:
            continue
        lines.append(f"{label}_SUPPORTED_BANDS=" + ",".join(map(str, item["union"])))
        lines.append(f"{label}_COMBINATION_PARTICIPATING_BANDS="
                     + ",".join(map(str, item.get("combination_participating", ()))))
        lines.append(f"{label}_SUPPORTED_WITHOUT_COMBINATION_ROW="
                     + ",".join(map(str, item.get(missing_key, ()))))
    path = out_dir / f"{stem}_supported_bands.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


class GridLoader(BaseLoader):
    """md1drdi mounted through the {source, runtime VA, length} table in md1rom."""
    name = "grid"

    def __init__(self, rom: bytes, drdi: bytes, rep: Reporter):
        super().__init__(rom, drdi, rep)
        self._mount()

    def _mount(self, base: Optional[int] = None):
        tables = mtk_roots.find_mount_tables(self.index, self.drdi)
        if base is not None:
            tables = [t for t in tables if t.base == base]
        if not tables:
            raise UniversalError("no md1rom mount table tiles this md1drdi; the two parts may come "
                                 "from different builds, or this container type is not known yet")
        if len({(t.columns, t.banks) for t in tables}) > 1:
            raise UniversalError("md1rom holds conflicting mount tables at "
                                 + ", ".join(hex(t.offset) for t in tables))
        table = tables[0]
        self.descriptor_table_off, self.columns = table.offset, table.columns
        self.banks = []
        for bi, (va, columns) in enumerate(table.banks):
            images, stub = [], None
            for pi, (src, ln) in enumerate(columns):
                if mtk_roots.is_stub(self.drdi, src, ln):
                    stub = pi if stub is None else stub
                    continue
                if stub is not None:
                    # Root vectors are indexed by column, so a gap would shift them.
                    raise UniversalError(f"bank {bi} has a live profile {pi} after unused column {stub}")
                images.append(Image(va, pi, src, ln, va - src, self.drdi,
                                    label=f"bank{bi}/profile{pi}"))
            self.banks.append(Bank(va, images, bi))
        self.evidence["container"] = {
            "status": "proven", "basis": "md1rom mount table tiles md1drdi without a gap",
            "rom_offset": hex(table.offset), "banks": len(self.banks), "columns": table.columns,
            "source_base": hex(table.base), "tiled_bytes": table.covered,
            "trailing_bytes": len(self.drdi) - table.covered}
        self.rep.info("grid_loader", "read the bank/profile mount table",
                      descriptor_table_off=hex(table.offset), columns=table.columns,
                      banks=len(self.banks), live_counts=[len(b.images) for b in self.banks])


class Nr15Loader(BaseLoader):
    """Older plain-offset grids with ROM roots and NR15 MIMO descriptors."""
    name = "nr15"
    bw_family = "nr15_13"

    @staticmethod
    def probe(rom: bytes, drdi: bytes) -> bool:
        from mtk_nr15 import header_geometry
        try:
            header_geometry(rom, drdi)
        except ValueError:
            return False
        values = BW_FAMILIES["nr15_13"]
        pattern = b"".join(struct.pack("<BBH", i, 0, bw) for i, bw in enumerate(values))
        pattern += struct.pack("<BBH", len(values), 0, 0)
        return pattern in rom

    def __init__(self, rom: bytes, drdi: bytes, rep: Reporter):
        import mtk_nr15
        super().__init__(rom, drdi, rep)
        try:
            _, source = mtk_nr15.header_geometry(rom, drdi)
        except ValueError as e:
            raise UniversalError(str(e)) from e
        GridLoader._mount(self, base=source)
        self.decoder = mtk_nr15.Nr15Decoder(sys.modules[__name__], self)
        rep.info("nr15_loader", "validated CHECK_HEADER-relative grid and older NR grammar",
                 source_offset=hex(source), descriptor_table_off=hex(self.descriptor_table_off))

    def capability_bank(self):
        return self.decoder.cap

    def lte_tables(self, cap, rep):
        return self.decoder.lte_tables()


class TensorCdfLoader(BaseLoader):
    """Tensor/Pixel split CDF: 0x30000 header + concatenated DRDI slot data.

    The loader exposes CDF slots as the same Image abstraction used by the
    modern descriptor grid.  Runtime VAs are aliased by 0x60000000; the shared
    grammar parser never needs to know this.
    """
    name = "tensor"
    ALIAS = 0x60000000

    def __init__(self, rom: bytes, header: bytes, data: bytes, rep: Reporter):
        self.header = header
        self._validate_header_shape()
        super().__init__(rom, data, rep)
        self.sections = [struct.unpack_from("<II", header, 4 + i*8) for i in range(20)]
        oo, osz = self.sections[0]
        self.slot_offsets = struct.unpack_from("<641I", header, oo)
        bo, bsz = self.sections[1]
        self.bank_bounds = struct.unpack_from("<11I", header, bo)
        self._validate_slots()
        self._build_banks()

    @staticmethod
    def probe(header: bytes) -> bool:
        if len(header) != 0x30000:
            return False
        try:
            sections=[struct.unpack_from("<II",header,4+i*8) for i in range(20)]
        except struct.error:
            return False
        return (sections[0][1] == 641*4 and sections[1][1] == 11*4
                and sections[2][1] == 640*48
                and all(164 <= off <= len(header) and size <= len(header) - off
                        for off, size in sections[:3]))

    def _validate_header_shape(self):
        if not self.probe(self.header):
            raise UniversalError("split-CDF header failed section geometry (expected 0x30000, 641 offsets, 11 bounds, 640 SHA-384 digests)")

    def _validate_slots(self):
        # Bounds and offsets must be monotone; every slot gets cryptographic
        # validation against the header before any capability bytes are trusted.
        if any(a >= b for a, b in zip(self.bank_bounds, self.bank_bounds[1:])):
            raise UniversalError("CDF bank bounds are not strictly increasing")
        if any(a>b for a,b in zip(self.slot_offsets,self.slot_offsets[1:])):
            raise UniversalError("CDF slot offsets are not monotone")
        if self.slot_offsets[-1] > len(self.drdi):
            raise UniversalError(f"CDF final slot offset {self.slot_offsets[-1]:#x} exceeds data size {len(self.drdi):#x}")
        if self.slot_offsets[-1] < len(self.drdi):
            self.rep.info("cdf_trailing_data","CDF data contains bytes after the 640 indexed slots",
                          indexed_end=hex(self.slot_offsets[-1]),data_size=hex(len(self.drdi)),
                          trailing_bytes=len(self.drdi)-self.slot_offsets[-1])
        digest_off,digest_size=self.sections[2]
        ok=bad=0
        for slot in range(640):
            st,en=self.slot_offsets[slot],self.slot_offsets[slot+1]
            exp=self.header[digest_off+slot*48:digest_off+(slot+1)*48]
            if hashlib.sha384(self.drdi[st:en]).digest()==exp: ok+=1
            else: bad+=1
        if bad:
            raise UniversalError(f"CDF SHA-384 validation failed for {bad}/640 slots")
        self.evidence["container"] = {
            "status": "proven", "basis": "split-CDF header; all 640 slot SHA-384 digests match",
            "banks": 10, "columns": 64, "tiled_bytes": self.slot_offsets[-1],
            "trailing_bytes": len(self.drdi) - self.slot_offsets[-1]}
        self.rep.info("cdf_integrity","validated all split-CDF slot SHA-384 digests",ok=ok,bad=bad)

    def _build_banks(self):
        banks=[]
        for bi in range(10):
            va=self.bank_bounds[bi]
            images=[]; seen_stub=False
            for pi in range(64):
                slot=bi*64+pi
                src=self.slot_offsets[slot]; ln=self.slot_offsets[slot+1]-src
                if ln <= 0x40:
                    seen_stub=True
                    continue
                if seen_stub:
                    raise UniversalError(f"CDF bank {bi} has live image after stub at profile {pi}")
                images.append(Image(va,pi,src,ln,va-src,self.drdi,label=f"cdf-bank{bi}/profile{pi}",alias=self.ALIAS))
            banks.append(Bank(va,images,bi))
        self.banks=banks
        self.rep.info("tensor_loader","discovered split-CDF banks/profiles",banks=len(banks),live_counts=[len(b.images) for b in banks],alias=hex(self.ALIAS))


@dataclass
class RawDescriptor:
    count: int
    records_ptr: int
    variant_count: int
    variant_ptr: int
    records: list[tuple]
    units: int
    fsc: list[tuple]
    is_nr: bool

    @property
    def variants(self) -> int:
        return self.variant_count // self.units if self.units else 0


@dataclass
class RawCandidate:
    va: int
    meta0: int
    meta1: int
    lte: Optional[RawDescriptor]
    nr: Optional[RawDescriptor]


class GrammarParser:
    def __init__(self, loader: BaseLoader, rep: Reporter):
        self.loader = loader
        self.tables = loader.tables
        self.rep = rep
        self._descriptor_image = None
        self._descriptors = {}

    def _parse_desc(self, im: Image, ptr: int, nr: bool, strict_fsc=True) -> Optional[RawDescriptor]:
        # Nodes share descriptors extensively. Scope the cache to the actual
        # Image object: profiles can reuse VAs with different source bytes.
        # Retain only one image so flat relocation probes cannot accumulate.
        if self._descriptor_image is not im:
            self._descriptors.clear()
            self._descriptor_image = im
        key = (ptr, nr, strict_fsc)
        if key not in self._descriptors:
            self._descriptors[key] = self._decode_desc(im, ptr, nr, strict_fsc)
        return self._descriptors[key]

    def _decode_desc(self, im: Image, ptr: int, nr: bool, strict_fsc=True) -> Optional[RawDescriptor]:
        do = im.resolve(ptr, 16)
        if do is None:
            return None
        cnt, rp, vc, vp = D16.unpack_from(im.drdi, do)
        if not (1 <= cnt <= 16):
            return None
        recsz = 4 if nr else 3
        ro = im.resolve(rp, cnt * recsz)
        if ro is None:
            return None
        records, units = [], 0
        if nr:
            for k in range(cnt):
                band, ul, dl = NRREC.unpack_from(im.drdi, ro + 4 * k)
                if not (1 <= band <= 1024):
                    return None
                if not (0 <= dl < len(self.tables.nr_weights)) or self.tables.nr_weights[dl] <= 0:
                    return None
                if ul not in self.tables.nr_ul_absent:
                    if not (0 <= ul < len(self.tables.nr_weights)) or self.tables.nr_weights[ul] <= 0:
                        return None
                records.append((band, ul, dl)); units += self.tables.nr_weights[dl]
            fs = 3
        else:
            for k in range(cnt):
                idx, ul, dl = struct.unpack_from("<BBB", im.drdi, ro + 3 * k)
                if not (0 <= idx < len(self.tables.lte_band_map)):
                    return None
                band = self.tables.lte_band_map[idx]
                # 0 and 0xff terminate/void a slot; 252..255 are reserved
                # markers present in one of the two band-map copies.  No real
                # LTE band exceeds MAX_LTE_BAND, so anything above it is a
                # mis-resolved index, not a capability.
                if band == 0 or band > MAX_LTE_BAND:
                    return None
                if not (0 <= dl < len(self.tables.lte_weights)) or self.tables.lte_weights[dl] <= 0:
                    return None
                if ul != LTE_UL_ABSENT and not (0 <= ul < len(self.tables.lte_weights)):
                    return None
                records.append((band, ul, dl)); units += self.tables.lte_weights[dl]
            fs = 2
        if units <= 0 or vc <= 0 or vc % units != 0:
            return None
        vo = im.resolve(vp, vc * fs)
        if vo is None:
            return None
        if nr:
            fsc = [tuple(im.drdi[vo + 3*k:vo + 3*k + 3]) for k in range(vc)]
            if strict_fsc and any(t[0] not in SCS for t in fsc):
                return None
        else:
            fsc = [tuple(im.drdi[vo + 2*k:vo + 2*k + 2]) for k in range(vc)]
            # second byte is code-proven DL-MIMO status; reject unknown/unsupported.
            if strict_fsc and any(t[1] not in (0, 1, 2, 3) for t in fsc):
                return None
        return RawDescriptor(cnt, rp, vc, vp, records, units, fsc, nr)

    def parse_candidate_va(self, im: Image, va: int) -> Optional[RawCandidate]:
        o = im.resolve(va, 16)
        if o is None:
            return None
        meta0, meta1, lp, nptr = D16.unpack_from(im.drdi, o)
        # A null pointer means "no such part". Any other value must resolve and
        # decode; a node with a pointer we cannot follow is not understood.
        lte = self._parse_desc(im, lp, False) if lp else None
        nr = self._parse_desc(im, nptr, True) if nptr else None
        if (lp and lte is None) or (nptr and nr is None) or (lte is None and nr is None):
            return None
        return RawCandidate(va, meta0, meta1, lte, nr)


@dataclass(frozen=True)
class FeatureObj:
    mimo_status: int
    bw_code: int
    channel_bw_90: int


@dataclass
class FeatureTable:
    root_off: int
    root_va: int
    objects: list[FeatureObj]

    def __len__(self): return len(self.objects)


@dataclass
class CapabilityRoots:
    bank: Bank
    vector: "mtk_roots.RootVector"
    rows: dict               # profile -> [RawCandidate], in firmware order
    parser: GrammarParser


def _decode_vectors(loader: BaseLoader, decode):
    """Decode every root vector of every bank; keep the ones that close entirely.

    ``decode(image, va)`` returns None for an entry it does not understand.
    Returns (complete, broken); broken entries say where a list that began well
    stopped making sense, which is what a new row format looks like.
    """
    complete, broken = [], []
    for bank in loader.banks:
        for vector in mtk_roots.find_root_vectors(loader.index, bank.images):
            rows, fault = {}, None
            for im, pointers in zip(bank.images, vector.lists):
                out = rows[im.profile] = []
                for k, va in enumerate(pointers):
                    row = decode(im, va)
                    if row is None:
                        raw = im.read(va, 16) or b""
                        fault = {"bank": bank.table_index, "rom_offset": hex(vector.offset),
                                 "profile": im.profile, "entry": k, "of": len(pointers),
                                 "va": hex(va), "bytes": raw.hex(" ", 4)}
                        break
                    out.append(row)
                if fault:
                    break
            if fault is None:
                complete.append((bank, vector, rows))
            elif sum(map(len, rows.values())) >= (4 if vector.code_refs else 32):
                broken.append(fault)
    return complete, broken


def _one_vector(found, broken, what: str):
    """Exactly one table may answer to ``what``; anything else is a refusal."""
    keep = mtk_roots.single_out([v for _, v, _ in found])
    found = [f for f in found if f[1] in keep]
    if len(found) == 1:
        return found[0]
    if found:
        raise UniversalError("md1rom roots %d different complete %s tables (%s); refusing to pick one"
                             % (len(found), what, ", ".join("bank %d @ %#x" % (b.table_index, v.offset)
                                                            for b, v, _ in found)))
    detail = ""
    if broken:
        worst = max(broken, key=lambda f: f["of"])
        detail = ("; the closest list stops at entry {entry} of {of} (bank {bank}, profile {profile}, "
                  "root {rom_offset}, node {va}: {bytes}), so this image may use a row format "
                  "that is not known yet".format(**worst))
    raise UniversalError("no md1rom root leads to a complete %s table%s" % (what, detail))


def _root_evidence(loader: BaseLoader, bank: Bank, vector) -> dict:
    witness = mtk_roots.count_witness(loader.rom, vector)
    return {
        "status": "proven" if vector.code_refs else "structural",
        "basis": ("modem code loads this root vector; every list is decoded from its root to its "
                  "terminating zero" if vector.code_refs else
                  "the only root vector whose lists all decode from root to terminating zero; "
                  "no instruction loading it was identified"),
        "bank": bank.table_index, "rom_offset": hex(vector.offset),
        "loaded_by": [hex(x) for x in vector.code_refs], "counts": vector.counts,
        "count_words": {k: hex(v) for k, v in witness.items()},
        "stray_words_ignored": [hex(x) for x in vector.aliases]}


def locate_candidates(loader: BaseLoader, rep: Reporter) -> CapabilityRoots:
    parser = GrammarParser(loader, rep)
    found, broken = _decode_vectors(loader, parser.parse_candidate_va)
    found = [f for f in found if any(c.nr for rows in f[2].values() for c in rows)]
    bank, vector, rows = _one_vector(found, broken, "NR/EN-DC candidate")
    evidence = loader.evidence["candidates"] = _root_evidence(loader, bank, vector)
    # The root block repeats the list lengths. Newer builds store one per
    # profile, the MD800 builds only the largest. A list cut short, or a root
    # that lands inside a list, still decodes; these words are what notices.
    counted = evidence["count_words"]
    evidence["length_check"] = ("every profile" if "per_profile_counts" in counted else
                                "largest profile only" if counted else "none")
    per_profile_expected = loader.tables.bw_family == "modern20"
    if "per_profile_counts" not in counted and (per_profile_expected or not counted):
        evidence["status"] = "structural"
        rep.warn("candidate_length_unconfirmed",
                 "the firmware's own count words do not match the candidate list lengths, so a list may "
                 "be cut short", rom_offset=hex(vector.offset), counts=vector.counts)
    rep.info("capability_bank", "followed the candidate root vector", bank_va=hex(bank.bank_va),
             bank_index=bank.table_index, live_profiles=len(bank.images),
             rom_offset=hex(vector.offset), counts=vector.counts)
    return CapabilityRoots(bank, vector, rows, parser)


@dataclass
class ProfileState:
    image: Image
    candidates: list[RawCandidate]
    candidate_info: dict
    dl_table: Optional[FeatureTable]=None
    ul_table: Optional[FeatureTable]=None
    feature_detail: dict=field(default_factory=dict)


def feature_references(tables: RomTables, rows: list) -> dict:
    """Feature ids used by one profile, plus the uplink carriers each band owes.

    Uplink carriers are balanced per band inside a variant, not per record: the
    MD800 images store n48 as {UL class B, one carrier} + {no UL class, two
    carriers} with one active uplink carrier in each record.
    """
    dl, ul, group, owed = [], [], [], []
    for c in rows:
        d = c.nr
        if not d:
            continue
        for variant in range(d.variants):
            cur, bands = variant * d.units, {}
            for band, ulc, dlc in d.records:
                if band not in bands:
                    bands[band] = len(owed)
                    owed.append(0)
                g = bands[band]
                owed[g] += 0 if ulc in tables.nr_ul_absent else tables.nr_weights[ulc]
                for _scs, ui, di in d.fsc[cur:cur + tables.nr_weights[dlc]]:
                    dl.append(di); ul.append(ui); group.append(g)
                cur += tables.nr_weights[dlc]
    return {"dl": np.unique(np.array(dl, dtype=np.int64)), "ul": np.array(ul, dtype=np.int64),
            "group": np.array(group, dtype=np.int64), "owed": np.array(owed, dtype=np.int64)}


def feature_fault(refs: dict, dl: FeatureTable, ul: FeatureTable) -> Optional[str]:
    """Why (dl, ul) cannot be this profile's tables, or None if everything closes."""
    if not len(refs["dl"]):
        return None
    if refs["dl"][-1] >= len(dl) or refs["ul"].max() >= len(ul):
        return "a feature id lies outside the table"
    if any(dl.objects[i].mimo_status == 3 for i in refs["dl"].tolist()):
        return "a downlink carrier refers to an unsupported object"
    active = np.array([o.mimo_status != 3 for o in ul.objects])[refs["ul"]]
    have = np.bincount(refs["group"], weights=active, minlength=len(refs["owed"]))
    bad = int((have != refs["owed"]).sum())
    return f"{bad} of {len(have)} uplink classes disagree with their active carriers" if bad else None


def locate_features(loader: BaseLoader, cap: CapabilityRoots, rep: Reporter):
    """The two feature root vectors of the capability bank, and which is which.

    Entry 0 of either table is the "unsupported" object {3, N, x}, where N is one
    past the firmware's bandwidth enum. That both identifies the vectors and
    checks the enum that was read from md1rom. Which one is downlink is fixed
    per build, so a direction has to hold for every profile, not for a majority.
    """
    size, found, foreign = len(loader.tables.bw), [], set()
    for vector in mtk_roots.find_root_vectors(loader.index, cap.bank.images):
        tables = []
        for im, pointers, start in zip(cap.bank.images, vector.lists, vector.starts):
            raw = [im.read(p, 3) for p in pointers]
            if any(r is None or r[0] > 3 or r[2] > 1 for r in raw) or raw[0][0] != 3:
                break
            tables.append(FeatureTable(start, start + im.relocation + im.alias,
                                       [FeatureObj(*r) for r in raw]))
        if len(tables) != len(cap.bank.images):
            continue
        sizes = {t.objects[0].bw_code for t in tables}
        if sizes != {size}:
            foreign |= sizes
        elif all(o.mimo_status == 3 or o.bw_code < size for t in tables for o in t.objects):
            found.append((vector, tables))
    keep = mtk_roots.single_out([v for v, _ in found])
    found = [f for f in found if f[0] in keep]
    if len(found) != 2:
        hint = (" (feature objects there declare a %s-entry bandwidth enum, the dictionary has %d)"
                % ("/".join(map(str, sorted(foreign))), size) if foreign else "")
        raise UniversalError("expected one downlink and one uplink feature root vector in bank %d, found %d%s"
                             % (cap.bank.table_index, len(found), hint))
    refs = {p: feature_references(loader.tables, rows) for p, rows in cap.rows.items()}
    trial = []
    for (dv, dt), (uv, ut) in (found, found[::-1]):
        faults = {im.profile: feature_fault(refs[im.profile], d, u)
                  for im, d, u in zip(cap.bank.images, dt, ut)}
        trial.append((sum(f is None for f in faults.values()), dv, dt, uv, ut,
                      {p: f for p, f in faults.items() if f}))
    trial.sort(key=lambda t: -t[0])
    good, dv, dt, uv, ut, faults = trial[0]
    if not good or (trial[1][0] and faults) or trial[1][0] == good:
        raise UniversalError("the downlink/uplink direction of the feature tables is not decided by the data: "
                             + "; ".join("%#x as downlink closes %d of %d profiles"
                                         % (t[1].offset, t[0], len(refs)) for t in trial))
    loaded = bool(dv.code_refs and uv.code_refs)
    loader.evidence["features"] = {
        "status": "proven" if loaded and not faults else "structural",
        "basis": "two root vectors carry feature objects; only this direction closes every reference",
        "dl_rom_offset": hex(dv.offset), "ul_rom_offset": hex(uv.offset),
        "loaded_by": [hex(x) for x in dv.code_refs + uv.code_refs],
        "bandwidth_enum_size": size, "dl_counts": dv.counts, "ul_counts": uv.counts,
        "unresolved_profiles": sorted(faults)}
    t = loader.tables
    if t.ul_caps:
        loader.evidence["uplink_cap"] = {
            "status": "proven",
            "basis": "the row decoder loads this table next to the bandwidth enum and the class weights",
            "rom_offset": hex(t.ul_caps_off), "loaded_by": [hex(x) for x in t.ul_caps_loaded_by],
            "max_uplink_mhz": {"n%d" % b: m for b, m in t.ul_caps}}
    rep.info("feature_orientation", "resolved the DL/UL feature root vectors",
             dl_rom_offset=hex(dv.offset), ul_rom_offset=hex(uv.offset), profiles=good)
    return {im.profile: (d, u) for im, d, u in zip(cap.bank.images, dt, ut)}, faults, (dv, uv)


def combo_key(cb: export.Combo):
    return (
        tuple((c.band,c.dl_class,c.ul_class,tuple(c.dl_mimo)) for c in cb.lte),
        tuple((c.band,c.dl_class,c.ul_class,
               tuple((x.scs_khz,x.dl_mimo,x.dl_bw_mhz,x.ul_mimo,x.ul_bw_mhz) for x in c.ccs)) for c in cb.nr)
    )


def decode_profile_combos(p: GrammarParser, s: ProfileState) -> list[export.Combo]:
    assert s.dl_table and s.ul_table
    out=[]
    for cand in s.candidates:
        nvar=cand.nr.variants if cand.nr else 1
        lvar=cand.lte.variants if cand.lte else 1
        if nvar!=lvar and nvar!=1 and lvar!=1:
            raise UniversalError(f"{s.image.label}: LTE/NR variant cardinalities incompatible: LTE={lvar} NR={nvar}")
        variants=max(nvar,lvar)
        for v in range(variants):
            lte_comps=[]; nr_comps=[]
            if cand.lte:
                d=cand.lte; var=0 if lvar==1 else v; cur=var*d.units
                for band,ul,dl in d.records:
                    n=p.tables.lte_weights[dl]; sl=d.fsc[cur:cur+n]; cur+=n
                    if len(sl)!=n: raise UniversalError("LTE cursor underflow")
                    mm=[]
                    for b0,b1 in sl:
                        if b1 not in DL_MIMO:
                            raise UniversalError(f"{s.image.label}: LTE DL MIMO status {b1} is unsupported/rejected")
                        mm.append(DL_MIMO[b1])
                    lte_comps.append(export.LteComponent(band,dl,ul,mm))
                if cur != (var+1)*d.units: raise UniversalError("LTE cursor exhaustion failed")
            if cand.nr:
                d=cand.nr; var=0 if nvar==1 else v; cur=var*d.units; balance=Counter()
                for band,ul,dl in d.records:
                    n=p.tables.nr_weights[dl]; sl=d.fsc[cur:cur+n]; cur+=n
                    ccs=[]; active_ul=0
                    for scs,ui,di in sl:
                        if scs not in SCS: raise UniversalError(f"invalid NR SCS enum {scs}")
                        if di>=len(s.dl_table) or ui>=len(s.ul_table): raise UniversalError("feature id escaped table")
                        dob=s.dl_table.objects[di]; uob=s.ul_table.objects[ui]
                        if dob.mimo_status not in DL_MIMO: raise UniversalError("DL feature references unsupported object")
                        dl_bw=p.tables.bw[dob.bw_code]
                        if uob.mimo_status in UL_MIMO:
                            active_ul+=1; um=UL_MIMO[uob.mimo_status]; ub=p.tables.uplink_mhz(band,uob.bw_code)
                        else:
                            um=ub=None
                        ccs.append(export.NrCC(SCS[scs],DL_MIMO[dob.mimo_status],dl_bw,um,ub))
                    exp=0 if ul in p.tables.nr_ul_absent else p.tables.nr_weights[ul]
                    balance[band]+=active_ul-exp   # owed per band, see feature_references
                    # Normalize all discovered absent sentinels to the shared exporter's canonical 0x1c.
                    ul_norm=NR_UL_ABSENT_CANON if ul in p.tables.nr_ul_absent else ul
                    nr_comps.append(export.NrComponent(band,dl,ul_norm,ccs))
                if cur != (var+1)*d.units: raise UniversalError("NR cursor exhaustion failed")
                if any(balance.values()): raise UniversalError(f"UL class/feature mismatch on {dict(balance)}")
            out.append(export.Combo(lte_comps,nr_comps,
                                    cand.meta0&0xFFFF if cand.lte else None,
                                    cand.meta0>>16 if cand.nr else None))
    return out


def dedup_exact(combos: Iterable[export.Combo]) -> list[export.Combo]:
    """Drop exact repeats. Equal rows only differ in BCS between profiles, so a
    union of profiles gets the union of their BCS masks."""
    seen={}
    for cb in combos:
        k=combo_key(cb); old=seen.setdefault(k,cb)
        both=(mtk_bcs.merged(old.lte_bcs,cb.lte_bcs),mtk_bcs.merged(old.nr_bcs,cb.nr_bcs))
        if both!=(old.lte_bcs,old.nr_bcs):
            seen[k]=replace(old,lte_bcs=both[0],nr_bcs=both[1])   # never edit a row another profile holds
    return list(seen.values())


# LTE row tables
@dataclass
class LteRow:
    off:int; combo:export.Combo; layout:str = "legacy32"


def parse_lte_fields(im: Image, c0_off: int, bcs_off: int, tables: RomTables) -> Optional[export.Combo]:
    """Validate one LTE CA row starting at the absolute offset of its count field.

    Two packagings of the same six fields are proven in the corpus:

      modern grid   contiguous 32-byte row, c0 at row+8
      MD800 legacy  pointer array -> row object, c0 at (va - relocation) + 4

    Only the framing differs, so the invariant work lives here and the two
    scanners below merely supply the address of the count field and of the
    u16 BCS mask that starts the row object.
    """
    if c0_off < im.source_offset or c0_off + 24 > im.end_source: return None
    c0,p0,c1,p1,c2,p2 = struct.unpack_from("<6I", im.drdi, c0_off)
    if not (1<=c0<=16): return None
    ro=im.resolve(p0,c0*3); mo=im.resolve(p1,c1)
    if ro is None or mo is None: return None
    recs=[]; units=0
    for k in range(c0):
        idx,ul,dl=struct.unpack_from("<BBB",im.drdi,ro+3*k)
        if idx>=len(tables.lte_band_map): return None
        band=tables.lte_band_map[idx]
        if band == 0 or band > MAX_LTE_BAND or dl >= 6 or (ul != LTE_UL_ABSENT and ul >= 6): return None
        units+=tables.lte_weights[dl]; recs.append((band,ul,dl))
    if c1!=units or c1<=0: return None
    mmraw=list(im.drdi[mo:mo+c1]);
    if any(x not in (2,3,4) for x in mmraw): return None
    cur=0; comps=[]
    for band,ul,dl in recs:
        n=tables.lte_weights[dl]; sl=mmraw[cur:cur+n];cur+=n
        # Proven common encoding in the LTE row table is actual-ish status 2->2Rx,3->4Rx.
        # 4->8Rx is allowed for forward compatibility.
        mmap={2:2,3:4,4:8}
        comps.append(export.LteComponent(band,dl,ul,[mmap[x] for x in sl]))
    if cur!=c1:return None
    return export.Combo(comps,[],u16(im.drdi,bcs_off))


def parse_lte_row(im: Image, off: int, tables: RomTables) -> Optional[LteRow]:
    """Modern contiguous 32-byte row: flags, sub, then the six shared fields."""
    if off < im.source_offset or off + 32 > im.end_source: return None
    cb = parse_lte_fields(im, off + 8, off, tables)
    return None if cb is None else LteRow(off, cb)


def parse_lte_row36(im: Image, off: int, tables: RomTables) -> Optional[LteRow]:
    """Extended contiguous LTE row used by newer grid firmware.

    The row is nine u32s::

      word0, flags, selector, component_count, component_ptr,
      mimo_count, dl_mimo_ptr, companion_mimo_ptr, component_count_copy

    ``word0`` is a table/object link (the first row can instead contain an
    initializer), while ``selector`` and the companion MIMO vector are not
    needed for the LTE CA projection.  They are nevertheless useful proof:
    both component counts must agree and both MIMO vectors must be in-range
    and use the same validated status alphabet.  This keeps the scanner from
    accepting a plausible-looking six-field window inside unrelated data.
    """
    if off < im.source_offset or off + 36 > im.end_source:
        return None
    _word0, flags, _selector, c0, p0, c1, p1, p2, c2 = struct.unpack_from(
        "<9I", im.drdi, off)
    if (flags >> 16) != 0xFFFF or not (1 <= c0 <= 16) or c2 != c0:
        return None
    ro = im.resolve(p0, c0 * 3)
    mo = im.resolve(p1, c1)
    companion = im.resolve(p2, c1)
    if ro is None or mo is None or companion is None or c1 <= 0:
        return None

    recs=[]; units=0
    for k in range(c0):
        idx,ul,dl=struct.unpack_from("<BBB",im.drdi,ro+3*k)
        if idx>=len(tables.lte_band_map): return None
        band=tables.lte_band_map[idx]
        if band == 0 or band > MAX_LTE_BAND or dl >= 6 or (ul != LTE_UL_ABSENT and ul >= 6):
            return None
        units+=tables.lte_weights[dl]; recs.append((band,ul,dl))
    if c1 != units:
        return None
    mmraw=list(im.drdi[mo:mo+c1])
    companion_raw=im.drdi[companion:companion+c1]
    if (any(x not in (2,3,4) for x in mmraw)
            or any(x not in (2,3,4) for x in companion_raw)):
        return None

    mmap={2:2,3:4,4:8}; cur=0; comps=[]
    for band,ul,dl in recs:
        n=tables.lte_weights[dl]; sl=mmraw[cur:cur+n]; cur+=n
        comps.append(export.LteComponent(band,dl,ul,[mmap[x] for x in sl]))
    if cur != c1:
        return None
    # BCS is probably the low half of flags, as in legacy32, but no image with this layout was available to check.
    return LteRow(off, export.Combo(comps,[]), "extended36")


# Where the component count sits inside an LTE CA row object. The row's address
# comes from the firmware's pointer list, so this is the only thing left to tell.
LTE_LAYOUTS = {
    "count_at_4": lambda im, off, t: parse_lte_fields(im, off + 4, off, t),
    "legacy32": lambda im, off, t: (r := parse_lte_row(im, off, t)) and r.combo,
    "extended36": lambda im, off, t: (r := parse_lte_row36(im, off, t)) and r.combo,
}


SETTER_SPAN = 0x100


def split_lte_lists(found: list):
    """Separate the LTE CA list from the second list kept beside it.

    The LTE setter loads two row lists. The capability builder reads only the
    first; the second is bounded by EL1D_RF_SAWLESS_BLACKLIST_MAX_Number_Size_Get
    on MT6993 and is empty on every newer image. A Redmi Note 12 Pro capture
    reports the first list row for row (807 of 807) and nothing from the second.
    The order in which the setter loads them is the same in all generations;
    their order in memory is not.
    """
    loaded = [f for f in found if f[1].code_refs]
    if len(loaded) != 2 or loaded[0][0] is not loaded[1][0]:
        return found, None
    first, second = sorted(loaded, key=lambda f: f[1].code_refs[0])
    if any(len(f[1].code_refs) != 1 for f in loaded) or \
            second[1].code_refs[0] - first[1].code_refs[0] > SETTER_SPAN:
        return found, None
    return [first], {"rom_offset": hex(second[1].offset), "counts": second[1].counts,
                     "exported": False, "reason": "not read by the capability builder"}


def beside_single_band_list(loader: BaseLoader, bank: Bank, vector) -> bool:
    """The LTE root block keeps the single-band list next to the CA list.

    Its objects start {band index, DL MIMO status}. Which side it is on differs
    by generation. A stray word that merely lands in the CA list lacks it.
    """
    step = 4 * len(bank.images)
    for side in (-step, step):
        for k, im in enumerate(bank.images):
            at = vector.offset + side + 4 * k
            if not 0 <= at <= len(loader.rom) - 4:
                break
            listed = mtk_roots.terminated_list(im, u32(loader.rom, at))
            objects = [im.read(va, 2) for va in listed[1]] if listed else []
            bands = [loader.tables.lte_band_map[o[0]] if o and o[0] < BANDMAP_LEN else 0 for o in objects]
            if not bands or not all(bands) or len(set(bands)) != len(bands) or any(o[1] not in (2, 3) for o in objects):
                break
        else:
            return True
    return False


def locate_lte(loader: BaseLoader, rep: Reporter):
    """Follow the LTE CA root vector. Returns (bank, {profile: [Combo]}).

    Rows are taken only from that list. Earlier versions also swept each bank
    for row-shaped data and so picked up LTE descriptors of the NR bank's
    single-carrier fallback nodes, reading their uplink byte as downlink MIMO.
    """
    found, broken = [], []
    for name, parse in LTE_LAYOUTS.items():
        def decode(im, va):
            off = im.resolve(va, 4)
            return None if off is None else parse(im, off, loader.tables)
        complete, partial = _decode_vectors(loader, decode)
        found += [(b, v, (name, rows)) for b, v, rows in complete]
        broken += partial
    loader.lte_rows_by_bank = {}
    found = [f for f in found if f[1].code_refs or beside_single_band_list(loader, f[0], f[1])]
    found, second = split_lte_lists(found)
    try:
        bank, vector, (layout, rows) = _one_vector(found, broken, "LTE CA")
    except UniversalError as exc:
        # NR/EN-DC stands on its own roots, so it is still reported, but an
        # empty LTE list must never read as "this modem has no LTE CA".
        loader.evidence["lte"] = {"status": "missing", "basis": str(exc)}
        rep.fail("lte_unresolved", str(exc))
        return None, {}
    rows = {p: dedup_exact(r) for p, r in rows.items()}
    loader.lte_rows_by_bank = {bank.table_index: rows}
    loader.evidence["lte"] = {**_root_evidence(loader, bank, vector), "row_layout": layout,
                              "second_list": second}
    rep.info("lte_bank", "followed the LTE CA root vector", bank_index=bank.table_index,
             bank_va=hex(bank.bank_va), rom_offset=hex(vector.offset), row_layout=layout,
             profiles={str(p): len(r) for p, r in rows.items()})
    return bank, rows


def extract_capability(loader:BaseLoader, profile_arg:str, rep:Reporter):
    if isinstance(loader, Nr15Loader):
        return loader.decoder.extract_capability(profile_arg)
    cap = loader.capability()
    tables, faults, (dv, uv) = locate_features(loader, cap, rep)
    states, unresolved = [], []
    for im, start, count in zip(cap.bank.images, cap.vector.starts, cap.vector.counts):
        if profile_arg != "all" and im.profile != int(profile_arg):
            continue
        rows = cap.rows[im.profile]
        info = {"file_offset": start, "relative_offset": start - im.source_offset, "count": count,
                "rom_root_word": hex(cap.vector.offset + 4 * im.profile),
                "nr_descriptors": sum(c.nr is not None for c in rows),
                "lte_descriptors": sum(c.lte is not None for c in rows),
                "source": "rom_root", "terminated": True}
        if im.profile in faults:
            # The candidate list is proved but its carriers are not, so the
            # profile contributes no rows and the union is marked incomplete.
            unresolved.append(im.profile)
            rep.fail("feature_pair_unresolved",
                     "feature references of this profile do not close; it is excluded from the union",
                     profile=im.profile, image=im.label, candidates=count, reason=faults[im.profile])
            continue
        dl, ul = tables[im.profile]
        states.append(ProfileState(im, rows, info, dl, ul, {
            "dl_len": len(dl), "ul_len": len(ul),
            "dl_root_relative": dl.root_off - im.source_offset,
            "ul_root_relative": ul.root_off - im.source_offset,
            "dl_rom_root_word": hex(dv.offset + 4 * im.profile),
            "ul_rom_root_word": hex(uv.offset + 4 * im.profile)}))
        rep.info("candidate_array", "candidate list read from its md1rom root",
                 bank_va=hex(cap.bank.bank_va), profile=im.profile, **info)
    if not states:
        raise UniversalError(f"requested profile {profile_arg} is not live in the capability bank"
                             if not unresolved else "no capability profile could be resolved")

    per_profile={}; union=[]
    for s in states:
        exact=dedup_exact(decode_profile_combos(cap.parser,s)); per_profile[s.image.profile]=exact; union.extend(exact)
    union=dedup_exact(union)

    lte_bank,lte_profiles=loader.lte_tables(cap.bank,rep)
    if profile_arg!="all" and lte_profiles:
        lte_profiles={k:v for k,v in lte_profiles.items() if k==int(profile_arg)}
    lte_union=dedup_exact(x for rows in lte_profiles.values() for x in rows)
    return cap.bank,states,per_profile,union,lte_bank,lte_profiles,lte_union,unresolved


def gui_family_counts(combos):
    """Separate single-carrier NR and mixed FR1/FR2 rows in the GUI.

    This is a band-based presentation classification, not proof of a separate
    firmware RF_NRDC namespace. A one-carrier NR row is not NR-CA.
    Keep the existing export classification intact.
    """
    endc, nr, lte = export.classify(combos, 1)
    nrdc = sum(any(c.band < 257 for c in row.nr)
               and any(c.band >= 257 for c in row.nr) for row in nr)
    nr_sa = sum(row.nr_physical_ccs == 1 for row in nr)
    return {"endc": len(endc), "nr_sa": nr_sa, "nrca": len(nr) - nrdc - nr_sa,
            "nrdc": nrdc, "lte": len(lte)}


def _secondary_combos(profile) -> list[export.Combo]:
    """Convert the secondary decoder's cycle-free dictionaries to shared rows."""
    out = []
    for row in profile.combos:
        lte = [export.LteComponent(int(c["band"]), int(c["dl_class"]),
                                   int(c["ul_class"]), list(c.get("dl_mimo", ())))
               for c in row.get("lte", ())]
        nr = []
        for c in row.get("nr", ()):
            nr.append(export.NrComponent(
                int(c["band"]), int(c["dl_class"]), int(c["ul_class"]),
                [export.NrCC(int(cc["scs_khz"]), int(cc["dl_mimo"]),
                             cc.get("dl_bw_mhz"), cc.get("ul_mimo"),
                             cc.get("ul_bw_mhz")) for cc in c.get("ccs", ())]))
        out.append(export.Combo(lte, nr, row.get("lte_bcs"), row.get("nr_bcs")))
    return dedup_exact(out)


def tensor_related_lte(loader: BaseLoader, secondary_profile: int,
                       lte_profiles: dict[int, list[export.Combo]]):
    """Return the Bank-5 rows selected by the split-CDF profile map.

    Tensor keeps independent selector maps for each bank.  A secondary profile
    may legitimately pair with more than one Bank-5 profile; preserving that
    union is more faithful than silently choosing the numerically equal slot.
    """
    if not isinstance(loader, TensorCdfLoader) or not lte_profiles:
        return dedup_exact(x for rows in lte_profiles.values() for x in rows)
    try:
        target_off, target_size = loader.sections[6 + 8]
        source_off, source_size = loader.sections[6 + 5]
        if target_size < 2 * 128 or source_size < 2 * 128:
            raise ValueError("CDF selector maps are shorter than 128 entries")
        target = struct.unpack_from("<128H", loader.header, target_off)
        source = struct.unpack_from("<128H", loader.header, source_off)
    except (IndexError, struct.error, ValueError):
        return dedup_exact(x for rows in lte_profiles.values() for x in rows)
    related = {int(source[i]) for i in range(128)
               if int(target[i]) == int(secondary_profile)
               and int(source[i]) in lte_profiles}
    if not related:
        return dedup_exact(x for rows in lte_profiles.values() for x in rows)
    return dedup_exact(x for profile in sorted(related) for x in lte_profiles[profile])


def tensor_secondary_summaries(loader: BaseLoader, profile_arg: str, rep: Reporter,
                               *, lte_profiles: dict[int, list[export.Combo]] | None = None,
                               lte_count: int = 0, combo_profiles: dict | None = None):
    """Decode optional Tensor bank-8 profiles for GUI rows/reporting."""
    if not isinstance(loader, TensorCdfLoader):
        return []
    decoded = decode_tensor_secondary(loader, 8, rep)
    out = []
    for item in decoded:
        if profile_arg != "all" and item.profile != int(profile_arg):
            continue
        combos = _secondary_combos(item)
        if combo_profiles is not None:
            combo_profiles[(item.bank_index, item.profile)] = combos
        counts = gui_family_counts(combos)
        related_lte = (tensor_related_lte(loader, item.profile, lte_profiles)
                       if lte_profiles is not None else ())
        out.append({"bank_index": item.bank_index, "bank_va": hex(item.bank_va),
                    "profile": item.profile, "decoded_rows": len(combos),
                    "expanded_rows": item.expanded_rows,
                    "excluded_single_fr2": item.excluded_single_fr2,
                    "candidate_count": item.candidate_count,
                    "roots": {k: hex(v) for k, v in item.roots.items()},
                    "kinds": {"endc": counts["endc"], "nrca": counts["nrca"],
                              "lte": counts["lte"]},
                    "lte_count": len(related_lte) if lte_profiles is not None else int(lte_count),
                    "gui_counts": counts})
    return out


def serialize_profile_summary(states,per_profile):
    out=[]
    for s in states:
        combos=per_profile[s.image.profile]; en,nr,lt=export.classify(combos,1)
        out.append({"profile":s.image.profile,"image":s.image.to_dict(),"candidate_array":s.candidate_info,
                    "feature_resolution":s.feature_detail,
                    "decoded_rows":len(combos),"kinds":{"endc":len(en),"nrca":len(nr),"lte":len(lt)},
                    "gui_counts": gui_family_counts(combos)})
    return out


def max_class_used(combos) -> int:
    """Highest NR/LTE *DL* class index present in the decoded namespace.

    UL fields are deliberately excluded: a UL byte is either a weighted class
    or an absent-marker such as 0x1c / 0x11, and markers are not class indices.
    Feeding one to the cap-prune letter renderer would refuse a perfectly good
    extraction for no reason.
    """
    m = -1
    for cb in combos:
        for c in cb.lte:
            m = max(m, c.dl_class)
        for c in cb.nr:
            m = max(m, c.dl_class)
    return m


def render_guard(union, rep: Reporter):
    """Refuse cap-prune rather than mis-render an extended class namespace.

    The shared renderer maps a class index to a single letter.  Tensor firmware
    carries a longer NR class table (A..Q then R2..R12), which no single letter
    can express.  If such a class actually appears in the decoded namespace the
    right answer is a precise refusal, not a wrong letter.
    """
    hi = max_class_used(union)
    if hi >= len(export.CLASS_LETTERS):
        raise UniversalError(
            "decoded namespace uses DL class index %d but the shared cap-prune renderer "
            "only names %d classes (A..%s); extraction succeeded and the structure is in "
            "report.json, but text export is refused rather than mis-rendered"
            % (hi, len(export.CLASS_LETTERS), export.CLASS_LETTERS[-1]))
    rep.info("render_guard", "cap-prune class namespace is representable",
             max_dl_class=hi, renderer_classes=len(export.CLASS_LETTERS))


def exclude_mimo_subsets(combos):
    """Keep the MIMO Pareto frontier within identical radio configurations.

    Compare physical carriers in source order. Unknown/absent values only
    compare with the same unknown/absent pattern; bandwidth, SCS, bands and
    classes must match. Incomparable vectors are retained, and so is a row
    with a BCS that the stronger one does not have.
    """
    groups = defaultdict(list)
    for combo in combos:
        values = tuple(v for c in combo.lte for v in c.dl_mimo)
        values += tuple(v for c in combo.nr for cc in c.ccs for v in (cc.dl_mimo, cc.ul_mimo))
        key = (tuple((c.band, c.dl_class, c.ul_class, len(c.dl_mimo)) for c in combo.lte),
               tuple((c.band, c.dl_class, c.ul_class,
                      tuple((cc.scs_khz, cc.dl_bw_mhz, cc.ul_bw_mhz) for cc in c.ccs)) for c in combo.nr),
               tuple(v is None for v in values))
        vector = tuple(v for v in values if v is not None)
        groups[key].append((vector, combo.lte_bcs or 0, combo.nr_bcs or 0, combo))
    keep = set()
    for group in groups.values():
        frontier = []
        for vector, lte_bcs, nr_bcs, combo in sorted(group, key=lambda item: sum(item[0]), reverse=True):
            if any(all(a >= b for a, b in zip(other, vector)) and not lte_bcs & ~other_lte and not nr_bcs & ~other_nr
                   for other, other_lte, other_nr in frontier):
                continue
            frontier.append((vector, lte_bcs, nr_bcs))
            keep.add(id(combo))
    return [c for c in combos if id(c) in keep]


def bcs_rule(loader: BaseLoader) -> str:
    """How this modem turns the stored NR BCS into the advertised one."""
    return mtk_bcs.rule_for(loader.rom, isinstance(loader, Nr15Loader))


def export_selected_formats(combos, lte_combos, device: str, out_dir: Path,
                            stem: str, formats, *, exclude_subsets=False, bcs_rule="unknown") -> dict:
    """Write only the GUI-selected renderings from validated normalized rows."""
    selected = frozenset(formats)
    supported = frozenset(("b0cd", "b826", "cap_prune", "mtk_nr", "mtk_lte", "bcs"))
    unknown = selected.difference(supported)
    if unknown:
        raise UniversalError("unknown GUI export format(s): " + ", ".join(sorted(unknown)))
    if not selected:
        raise UniversalError("no GUI export formats selected")

    before = {"capability": len(combos), "lte": len(lte_combos)}
    if exclude_subsets:
        combos = exclude_mimo_subsets(combos)
        lte_combos = exclude_mimo_subsets(lte_combos)
    out_dir.mkdir(parents=True, exist_ok=True)
    endc, nr_all, _lte_from_capability = export.classify(combos, 1)
    nrdc = [row for row in nr_all
            if any(c.band < 257 for c in row.nr)
            and any(c.band >= 257 for c in row.nr)]
    nrca = [row for row in nr_all if row not in nrdc]
    meta = {"device": device,
            "counts": {"endc": len(endc), "nrca": len(nrca), "nrdc": len(nrdc),
                       "lte": len(lte_combos)},
            "selected_formats": sorted(selected), "files": {},
            "exclude_mimo_subsets": exclude_subsets,
            "mimo_filter": {"before": before,
                            "after": {"capability": len(combos), "lte": len(lte_combos)}}}
    if "cap_prune" in selected and lte_combos:
        name = f"{stem}_lte_ca_exact_mimo_cap_prune.txt"
        path = out_dir / name
        path.write_text(export.render_lte_capprune(lte_combos, with_mimo=True), encoding="utf-8")
        meta["files"][name] = str(path)
    if "b826" in selected:
        results = [export.build_b826(endc, 3), export.build_b826(nrca, 4)]
        # Source 5 is the v21 RF_NRDC namespace.  Keep the old two-block file
        # byte-for-byte identical for ordinary FR1 images; append the block
        # only when validated mixed FR1/FR2 rows are actually present.
        if nrdc:
            results.append(export.build_b826(nrdc, 5))
        name = f"{stem}_0xB826_v21_combined.txt"
        path = out_dir / name
        path.write_text(export.combined_b826_text(results, device), encoding="utf-8")
        meta["files"][name] = str(path)
        for result in results:
            meta[result.tag] = {"source": result.source, "input_rows": result.input_rows,
                                "records": result.records, "bytes": len(result.blob),
                                "sha256": result.sha256, "unsupported": result.unsupported,
                                "decodes": result.verify()}
    if "b0cd" in selected:
        name = f"{stem}_0xB0CD_v41.txt"
        path = out_dir / name
        meta["RF_LTE_B0CD"] = write_b0cd_v41(lte_combos, path, device)
        meta["files"][name] = str(path)
    for fmt, rows, suffix, is_nr in (("mtk_nr", combos, "mtk_nr_trace", True),
                                    ("mtk_lte", lte_combos, "mtk_lte_ca_comb_info", False)):
        if fmt in selected:
            path = out_dir / f"{stem}_{suffix}.txt"
            meta[fmt] = write_trace(rows, path, device, nr=is_nr)
            meta["files"][path.name] = str(path)
    if "bcs" in selected:
        path = out_dir / f"{stem}_bcs.csv"
        meta["bcs"] = mtk_bcs.write_csv(combos, lte_combos, path, bcs_rule)
        meta["files"][path.name] = str(path)
    return meta


def run_secondary_extraction(loader: BaseLoader, args, rep: Reporter) -> dict:
    """Export one validated Tensor bank-8 profile.

    Bank 8 is a sibling namespace, not a profile number in the Bank-6
    CandidateNode table.  Keeping this path explicit prevents a GUI selection
    of ``bank 8 / profile 1`` from accidentally re-running Bank-6 profile 1.
    The LTE projection remains the complete Bank-5 union, since B0CD is a
    device-level LTE capability rather than an FR2-only table.
    """
    decoded = decode_tensor_secondary(loader, 8, rep)
    wanted = decoded
    if args.profile != "all":
        wanted = [x for x in decoded if x.profile == int(args.profile)]
    if not wanted:
        raise UniversalError(f"requested secondary profile {args.profile} is not live in bank 8")
    combos = dedup_exact(x for item in wanted for x in (_secondary_combos(item)))

    cap = loader.capability_bank()
    lte_bank, lte_profiles = loader.lte_tables(cap, rep)
    lte_union = dedup_exact(x for rows in lte_profiles.values() for x in rows)
    lte_for_selection = dedup_exact(
        x for item in wanted for x in tensor_related_lte(loader, item.profile, lte_profiles))
    selected_formats = getattr(args, "export_formats", ("b0cd", "b826", "cap_prune", "bcs"))
    if "cap_prune" in selected_formats:
        render_guard(lte_for_selection, rep)
    args.out.mkdir(parents=True, exist_ok=True)
    meta = export_selected_formats(combos, lte_for_selection, args.device, args.out,
                                   args.stem, selected_formats,
                                   exclude_subsets=getattr(args, "exclude_mimo_subsets", False),
                                   bcs_rule=bcs_rule(loader))
    supported_bands = annotate_band_participation(
        discover_supported_bands(loader, cap, lte_bank, rep), combos, lte_union)
    supported_path = write_supported_bands(supported_bands, args.out, args.stem)
    if supported_path is not None:
        meta["files"][supported_path.name] = str(supported_path)
    summaries = []
    for item in wanted:
        item_combos = _secondary_combos(item)
        counts = gui_family_counts(item_combos)
        related_lte = tensor_related_lte(loader, item.profile, lte_profiles)
        summaries.append({"bank_index": item.bank_index, "bank_va": hex(item.bank_va),
                          "profile": item.profile, "decoded_rows": len(item_combos),
                          "expanded_rows": item.expanded_rows,
                          "excluded_single_fr2": item.excluded_single_fr2,
                          "candidate_count": item.candidate_count,
                          "roots": {k: hex(v) for k, v in item.roots.items()},
                          "lte_count": len(related_lte),
                          "kinds": {"endc": counts["endc"], "nrca": counts["nrca"],
                                    "lte": counts["lte"]}, "gui_counts": counts})
    gui_counts = gui_family_counts(combos)
    return {"loader": loader.name, "evidence": loader.evidence, "rom_tables": loader.tables.as_dict(),
            "banks": [b.to_dict() for b in loader.banks],
            "capability_bank": hex(cap.bank_va), "capability_bank_index": cap.table_index,
            "secondary_profiles": summaries, "profiles": summaries,
            "gui_counts": gui_counts,
            "union": {"exact_rows": len(combos),
                      "kinds": {"endc": gui_counts["endc"],
                                "nrca": gui_counts["nrca"],
                                "lte": gui_counts["lte"]},
                      "complete": True, "unresolved_profiles": []},
            "lte_bank": hex(lte_bank.bank_va) if lte_bank else None,
            "lte_bank_index": lte_bank.table_index if lte_bank else None,
            "lte_profiles": {str(k): len(v) for k, v in lte_profiles.items()},
            "lte_union_exact_rows": len(lte_for_selection),
            "lte_union_all_profiles_exact_rows": len(lte_union),
            "supported_bands": supported_bands, "export": meta}


def run_extraction(loader: BaseLoader, args, rep: Reporter) -> dict:
    if isinstance(loader, Nr15Loader) and getattr(args, "bank_only", False):
        raise UniversalError("NR15 bank-only extraction is not implemented; select a capability profile")
    """One extraction path for every container; the loader supplies geometry."""
    if getattr(args, "bank_only", False):
        return run_bank_extraction(loader, args, rep)
    if getattr(args, "bank_index", None) == 8 and isinstance(loader, TensorCdfLoader):
        return run_secondary_extraction(loader, args, rep)
    cap, states, per_profile, union, lte_bank, lte_profiles, lte_union, unresolved = \
        extract_capability(loader, args.profile, rep)
    selected_formats = getattr(args, "export_formats", ("b0cd", "b826", "cap_prune", "bcs"))
    # The class-letter renderer is used only by LTE cap-prune. A B0CD-only or
    # B826-only export must not be rejected because an unrelated NR class has
    # no cap-prune spelling.
    if "cap_prune" in selected_formats:
        render_guard(lte_union, rep)
    args.out.mkdir(parents=True, exist_ok=True)
    meta = export_selected_formats(union, lte_union, args.device, args.out,
                                   args.stem, selected_formats,
                                   exclude_subsets=getattr(args, "exclude_mimo_subsets", False),
                                   bcs_rule=bcs_rule(loader))
    supported_bands = annotate_band_participation(
        discover_supported_bands(loader, cap, lte_bank, rep), union, lte_union)
    supported_path = write_supported_bands(supported_bands, args.out, args.stem)
    if supported_path is not None:
        meta["files"][supported_path.name] = str(supported_path)
    detail = {
        "loader": loader.name,
        "evidence": loader.evidence,
        "rom_tables": loader.tables.as_dict(),
        "banks": [b.to_dict() for b in loader.banks],
        "capability_bank": hex(cap.bank_va),
        "capability_bank_index": cap.table_index,
        "profiles": serialize_profile_summary(states, per_profile),
        "gui_counts": gui_family_counts(union),
        "union": {"exact_rows": len(union),
                  "kinds": dict(zip(("endc", "nrca", "lte"),
                                    map(len, export.classify(union, 1)))),
                  "complete": not unresolved,
                  "unresolved_profiles": unresolved},
        "lte_bank": hex(lte_bank.bank_va) if lte_bank else None,
        "lte_bank_index": lte_bank.table_index if lte_bank else None,
        "lte_profiles": {str(k): len(v) for k, v in lte_profiles.items()},
        "lte_union_exact_rows": len(lte_union),
        "supported_bands": supported_bands,
        "export": meta,
    }
    if isinstance(loader, Nr15Loader):
        detail["nr15"] = loader.decoder.projection_info()
    return detail


def run_bank_extraction(loader: BaseLoader, args, rep: Reporter) -> dict:
    """Export only the physically selected bank/profile for GUI rows."""
    cap = loader.capability_bank()
    bank = next((b for b in loader.banks if b.table_index == args.bank_index), None)
    if bank is None:
        raise UniversalError(f"bank {args.bank_index} does not exist")
    selected = [im.profile for im in bank.images
                if args.profile == "all" or im.profile == int(args.profile)]
    if not selected:
        raise UniversalError(f"profile {args.profile} is not live in bank {args.bank_index}")
    combos = []
    profiles = []
    if bank.table_index == cap.table_index:
        _, states, per_profile, combos, _, _, _, unresolved = extract_capability(loader, args.profile, rep)
        profiles = serialize_profile_summary(states, per_profile)
        if unresolved:
            raise UniversalError(f"unresolved profiles: {unresolved}")
    elif isinstance(loader, TensorCdfLoader) and bank.table_index == 8:
        decoded = [p for p in decode_tensor_secondary(loader, 8, rep) if p.profile in selected]
        if set(p.profile for p in decoded) != set(selected):
            raise UniversalError("selected secondary profiles did not pass structural validation")
        combos = dedup_exact(c for p in decoded for c in _secondary_combos(p))
    lte_profiles = loader.lte_rows(bank)
    lte_profiles = {p: rows for p, rows in lte_profiles.items() if p in selected}
    lte = dedup_exact(c for rows in lte_profiles.values() for c in rows)
    formats = set(args.export_formats)
    effective = formats & ({"b826", "mtk_nr", "bcs"} if combos else set())
    effective |= formats & ({"b0cd", "cap_prune", "mtk_lte", "bcs"} if lte else set())
    if "cap_prune" in effective:
        render_guard(lte, rep)
    meta = (export_selected_formats(combos, lte, args.device, args.out, args.stem, effective,
                                    exclude_subsets=getattr(args, "exclude_mimo_subsets", False),
                                   bcs_rule=bcs_rule(loader))
            if effective else {"files": {}, "selected_formats": []})
    meta["skipped_formats"] = sorted(formats - effective)
    counts = {**gui_family_counts(combos), "lte": len(lte)}
    return {"loader": loader.name, "evidence": loader.evidence,
            "banks": [b.to_dict() for b in loader.banks],
            "selected_bank_index": bank.table_index, "bank_only": True,
            "capability_bank_index": cap.table_index, "capability_bank": hex(cap.bank_va),
            "profiles": profiles, "gui_counts": counts,
            "lte_bank_index": bank.table_index if lte else None,
            "lte_profiles": {str(p): len(rows) for p, rows in lte_profiles.items()},
            "lte_union_exact_rows": len(lte),
            "union": {"kinds": counts, "complete": True, "exact_rows": len(combos),
                      "unresolved_profiles": []}, "export": meta}


def select_loader(args, rom: bytes, hdr_or_drdi: bytes, rep: Reporter, *, drdi_data=None):
    """Choose a container loader and record why, including every rejection."""
    attempts = []
    # "flat" images turned out to use the same mount table as the grid ones.
    want = "grid" if args.loader == "flat" else args.loader

    if drdi_data is not None or args.drdi_data or want == "tensor":
        if drdi_data is None and not args.drdi_data:
            raise UniversalError("tensor loader requires --drdi <md1drdi_hdr> --drdi-data <md1drdi_data>")
        data = drdi_data if drdi_data is not None else args.drdi_data.read_bytes()
        if not TensorCdfLoader.probe(hdr_or_drdi):
            raise UniversalError("--drdi is not a recognized split-CDF header "
                                 "(expected 0x30000 bytes, 641 slot offsets, 11 bounds, 640 SHA-384 digests)")
        attempts.append({"loader": "tensor", "accepted": True, "evidence": "split-CDF header geometry matched"})
        return TensorCdfLoader(rom, hdr_or_drdi, data, rep), attempts, data

    drdi = hdr_or_drdi
    if want == "nr15" or (want == "auto" and Nr15Loader.probe(rom, drdi)):
        try:
            loader = Nr15Loader(rom, drdi, rep)
            attempts.append({"loader": "nr15", "accepted": True,
                             "evidence": "CHECK_HEADER geometry, indexed BW enum, complete ROM profile roots"})
            return loader, attempts, None
        except UniversalError as e:
            attempts.append({"loader": "nr15", "accepted": False, "reason": str(e)})
            raise UniversalError("NR15-generation image refused: " + str(e)) from e
    loader = GridLoader(rom, drdi, rep)
    loader.capability_bank()
    attempts.append({"loader": "grid", "accepted": True,
                     "evidence": "md1rom mount table at %#x and candidate roots at %s"
                                 % (loader.descriptor_table_off, loader.evidence["candidates"]["rom_offset"])})
    return loader, attempts, None


def make_report_base(args, rom, drdi, rep):
    return {"tool": "mtk_universal.py", "version": VERSION, "inputs": {
        "rom": str(args.rom), "rom_bytes": len(rom), "rom_sha256": sha256_bytes(rom),
        "drdi": str(args.drdi) if args.drdi else None,
        "drdi_bytes": len(drdi), "drdi_sha256": sha256_bytes(drdi)},
        "requested_profile": args.profile, "requested_loader": args.loader}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--rom", type=Path)
    source.add_argument("--image", type=Path, help="packaged image or directory; automatically unwrap supported layers")
    ap.add_argument("--drdi", type=Path)
    ap.add_argument("--drdi-data", type=Path, help="Tensor split CDF data file (with --drdi pointing to header)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--profile", default="all", help="profile number or all")
    ap.add_argument("--loader", default="auto", choices=["auto", "nr15", "grid", "tensor", "flat"])
    ap.add_argument("--device", default="MediaTek modem")
    ap.add_argument("--stem", default="mtk")
    args = ap.parse_args(argv)
    if args.image and (args.drdi or args.drdi_data):
        ap.error("--image cannot be combined with --drdi or --drdi-data")
    if args.rom and not args.drdi:
        ap.error("--rom requires --drdi (plus --drdi-data for split CDF)")

    rep = Reporter()
    args.out.mkdir(parents=True, exist_ok=True)
    report = {"tool": "mtk_universal.py", "version": VERSION,
              "inputs": {"image": str(args.image)} if args.image else
                        {"rom": str(args.rom), "drdi": str(args.drdi)},
              "requested_profile": args.profile, "requested_loader": args.loader}
    status = 2
    try:
        unwrapped_data = None
        if args.image:
            from mtk_containers import unwrap_path, UnwrapError
            try:
                parts = unwrap_path(args.image)
            except UnwrapError as exc:
                report["unwrapping"] = exc.report
                raise
            rom, hdr_or_drdi, unwrapped_data = parts.rom, parts.drdi, parts.drdi_data
            report["unwrapping"] = parts.report
            selected = parts.report["selected"]
            report["inputs"].update({"rom": selected["md1rom"]["sources"][0],
                                     "drdi": selected["md1drdi_hdr" if unwrapped_data is not None else "md1drdi"]["sources"][0],
                                     "rom_bytes": len(rom), "rom_sha256": sha256_bytes(rom),
                                     "drdi_bytes": len(hdr_or_drdi), "drdi_sha256": sha256_bytes(hdr_or_drdi)})
        else:
            rom, hdr_or_drdi = args.rom.read_bytes(), args.drdi.read_bytes()
            report = make_report_base(args, rom, hdr_or_drdi, rep)
        loader, attempts, data = select_loader(args, rom, hdr_or_drdi, rep, drdi_data=unwrapped_data)
        report["loader_selection"] = attempts
        if data is not None:
            report["inputs"].update({
                "drdi_header_bytes": len(hdr_or_drdi),
                "drdi_header_sha256": sha256_bytes(hdr_or_drdi),
                "drdi_data": (report["unwrapping"]["selected"]["md1drdi_data"]["sources"][0]
                              if args.image else str(args.drdi_data)), "drdi_data_bytes": len(data),
                "drdi_data_sha256": sha256_bytes(data)})
        report.update(run_extraction(loader, args, rep))
        status = 0
    except Exception as e:
        report["fatal"] = {"type": type(e).__name__, "message": str(e)}
        rep.fail("fatal", str(e), exception=type(e).__name__)
        if os.environ.get("MTK_UNIVERSAL_TRACEBACK"):
            traceback.print_exc()
    report["validation"] = rep.as_dict()
    (args.out / "report.json").write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    if status == 0:
        print(json.dumps({"status": "ok", "loader": report.get("loader"),
                          "union": report.get("union"),
                          "lte_union_exact_rows": report.get("lte_union_exact_rows"),
                          "report": str(args.out / "report.json")}, indent=2))
    else:
        print(json.dumps({"status": "failed", "fatal": report.get("fatal"),
                          "report": str(args.out / "report.json")}, indent=2), file=sys.stderr)
    return status


if __name__=="__main__":
    raise SystemExit(main())
