"""Bandwidth combination sets (BCS). Proof: references/bcs.md in github.com/Fronsipswu/mtk-modem-skill.

Every NR/EN-DC candidate starts with {u16 lte_bcs, u16 nr_bcs} and every LTE CA row with {u16 bcs}.
Bit n of a mask is BCS n. LTE values are advertised as stored. What happens to the NR value depends on the modem:

  direct    NR15: advertised as stored
  flags     the modem runs the code matched by FLAG_CODE: BCS0-3 as stored, BCS4 forced on by one SBP flag
  unknown   the code was not recognised, so only the stored value is given
"""
import csv

# lhu nr_bcs ; lbu BCS4 flag ; beqzc ; andi 0xf ; ori 0x10 ; bc ; andi 0x1f. Identical on Pixel 11, Xiaomi 17T Pro and Oppo Find X9 Pro.
FLAG_CODE = bytes.fromhex("0e20889a4ff28480100004188480" "1f20")
COLUMNS = ("type", "combo", "lte_bcs", "nr_bcs_stored", "nr_bcs_if_bcs4_flag_on", "nr_bcs_if_bcs4_flag_off")


def rule_for(rom, nr15=False):
    return "direct" if nr15 else "flags" if rom.count(FLAG_CODE) == 1 else "unknown"


def label(mask):
    # With the space, spreadsheets keep it as text.
    return "" if mask is None else ", ".join(str(i) for i in range(32) if mask >> i & 1)


def advertised(stored, rule, bcs4_flag):
    """NR BCS in the UE capability. Not modelled: the BCS5 aggregate-bandwidth mode (NR-only, 4+ DL carriers, off by default)."""
    if stored is None or rule == "unknown":
        return None
    if rule == "direct":
        return stored
    return stored & 0xF | 0x10 if bcs4_flag else stored & 0x1F


def capture_word(mask):
    """bandwidth_comb_set as a modem log shows it: BCS0 is the top bit."""
    return "0x%08x" % int(f"{mask or 0:032b}"[::-1], 2)


def merged(a, b):
    return b if a is None else a if b is None else a | b


def _class(value):
    return chr(65 + value) if value < 17 else "R%d" % (value - 15)


def name(combo):
    """b3CA-n78AA: band, DL class, UL class. MIMO and bandwidth variants share one BCS."""
    return "-".join([f"b{c.band}{_class(c.dl_class)}{_class(c.ul_class) if c.has_ul else ''}" for c in combo.lte]
                    + [f"n{c.band}{_class(c.dl_class)}{_class(c.ul_class) if c.has_ul else ''}" for c in combo.nr])


def write_csv(combos, lte_combos, path, rule):
    rows = {}
    for combo in (*lte_combos, *combos):
        # One carrier on a side has no BCS to speak of.
        lte = combo.lte_bcs if sum(len(c.dl_mimo) for c in combo.lte) > 1 else None
        nr = combo.nr_bcs if combo.nr_physical_ccs > 1 else None
        if lte is None and nr is None:
            continue
        key = combo.kind, name(combo)
        old = rows.get(key, (None, None))
        rows[key] = merged(old[0], lte), merged(old[1], nr)
    with open(path, "w", newline="", encoding="utf-8") as h:
        out = csv.writer(h)
        out.writerow(COLUMNS)
        for (kind, text), (lte, nr) in rows.items():
            out.writerow((kind, text, label(lte), label(nr), label(advertised(nr, rule, True)), label(advertised(nr, rule, False))))
    return {"file": str(path), "records": len(rows), "nr_rule": rule}
