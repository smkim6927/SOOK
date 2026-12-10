"""Matched 2x2 factorial of SOOK-JTD v2: time constraint (T) x evidence revision (R).

From one base case (release v2 structure, neutral phrasebook, no corrections, no cutoff) four variants
share every record and differ in at most two places:

  R  a correction C1 of a read event's date. R=0 records the date the event already has (nothing
     changes); R=1 records a new date that changes at least one output when it is used.
  T  the query. T=0 uses all records; T=1 uses records logged on or before a cutoff K. K hides one
     late-logged read event (its date becomes unknown, which changes at least one output), and C1 is
     logged before K (it applies) in half the families and after K (it must be ignored) in the other.

  C00 = (T0, R0), C01 = (T0, R1), C10 = (T1, R0), C11 = (T1, R1)

A draw is kept only if C01 and C10 each differ from C00 on some output, and C11 differs from C10
exactly when C1 is logged before K. Every variant's gold is the resolver's, re-derived by the
independent checker (generator.finish). Outputs that differ between siblings are the fields that must
be revised; the others must be preserved.

Splits: train, dev, test (in-distribution structure as v2 train) and test_ood_{depth,ops,roles,time,arity}
(the v2 held-out structures). Families `jtdf-<split>-<i>`, cases `<family>-C<T><R>`.
"""
import copy
from dataclasses import replace
from random import Random

from benchmarks.joint_dependency import logic
from benchmarks.joint_dependency.generator import bounds, finish, make_case
from benchmarks.joint_dependency.resolver import day, iso, key, outputs, resolve

CELLS = ("C00", "C01", "C10", "C11")
SPLITS = {"train": None, "dev": None, "test": None, "test_ood_depth": "depth", "test_ood_ops": "ops",
          "test_ood_roles": "roles", "test_ood_time": "time", "test_ood_arity": "arity"}
LEVELS = {None: ("L3", "L4", "L5"), "roles": ("L3", "L4", "L5"), "time": ("L3", "L4", "L5"),
          "depth": ("L5",), "ops": ("L5",), "arity": ("L4", "L5")}
TRIES = 40


def reads(data):
    """Dated events some rule reads (anchors, transitional-clause events, lenity events)."""
    ids = {r["anchor"] for r in data["rules"]} | {r["lenity"]["event"] for r in data["rules"] if r["lenity"]}
    ids |= {e for r in data["rules"] for v in r["versions"] if v["clause"] and v["clause"]["type"] == "transitional"
            for e in v["clause"]["events"]}
    return [e for e in data["events"] if e["id"] in ids and e["date"] is not None]


def changed(a, b):
    return sorted((k for k in a if a[k] != b.get(k)), key=key)


def assemble(data, event, value, recorded, known_at):
    out = copy.deepcopy(data)
    out["corrections"] = [{"id": "C1", "recorded": iso(recorded), "target": event, "field": "date", "value": value}]
    cut = day(known_at)
    out["question"] = {**out["question"], "known_at": known_at,
                       "corrections": ["C1"] if cut is None or recorded <= cut else []}
    return out


def quadruple(base, rng, after):
    """{cell: input} for one base input, or None if no corrected event, late event and cutoff meet the checks."""
    pool = reads(base)
    for _ in range(TRIES):
        if len(pool) < 2:
            return None
        e, f = rng.sample(pool, 2)
        old = day(e["date"])
        lo, hi = bounds(base, e["id"], old)
        if hi - lo < 3:
            continue
        new = rng.choice([d for d in range(lo + 1, hi) if d != old])
        others = [day(x["recorded"]) for x in base["events"] if x["id"] != f["id"]]
        others += [day(v["promulgated"]) for r in base["rules"] for v in r["versions"]]
        last = max(others)
        cut = last + rng.randint(2, 20)
        data = copy.deepcopy(base)
        late = next(x for x in data["events"] if x["id"] == f["id"])
        late["recorded"] = iso(max(day(f["date"]), cut + rng.randint(5, 40)))
        t_c = cut + rng.randint(1, 30) if after else rng.randint(last + 1, cut)
        k = iso(cut)
        cells = {"C00": assemble(data, e["id"], e["date"], t_c, None),
                 "C01": assemble(data, e["id"], iso(new), t_c, None),
                 "C10": assemble(data, e["id"], e["date"], t_c, k),
                 "C11": assemble(data, e["id"], iso(new), t_c, k)}
        out = {c: outputs(resolve(d, d["question"]["known_at"])) for c, d in cells.items()}
        if not changed(out["C00"], out["C01"]) or not changed(out["C00"], out["C10"]):
            continue
        if bool(changed(out["C10"], out["C11"])) == after:  # applies before K, ignored after K
            continue
        meta = {"event": e["id"], "from": e["date"], "to": iso(new), "late": f["id"], "cutoff": k,
                "correction_recorded": iso(t_c), "after_cutoff": after}
        return cells, meta
    return None


def family(split, i, seed=911):
    """The four cases of one family (C00, C01, C10, C11)."""
    heldout = SPLITS[split]
    levels = LEVELS[heldout]
    level = levels[i % len(levels)]
    after = (i // len(levels)) % 2 == 1
    ops = ("any",) if heldout == "ops" else logic.ALL_OPS if heldout == "arity" else logic.IID_OPS
    op = ops[(i // (2 * len(levels))) % len(ops)]
    fam = f"jtdf-{split}-{i:05d}"
    for attempt in range(200):
        key_ = f"jtdf/{seed}/{split}/{i}/{attempt}"

        def draw(lv, rng, h, op=op):
            cfg = logic.draw(lv, rng, h, op if lv in ("L4", "L5", "L6") else None)
            return replace(cfg, corrections=0, as_known=False)

        compound = ("fires" if (i // len(levels)) % 4 < 2 else "near_miss") if level == "L4" else \
            ("fires", "near_miss")[(i // (2 * len(levels))) % 2] if level == "L5" else None
        try:
            base = make_case(f"{fam}-base", split, level, key_, heldout=heldout, target=level != "L4" or compound == "fires",
                             compound=compound, book=logic.BOOK,
                             draw=draw)
        except RuntimeError:
            continue
        found = quadruple(base["input"], Random(key_ + "/q"), after)
        if found is None:
            continue
        cells, meta = found
        golds = {c: outputs(resolve(d, d["question"]["known_at"])) for c, d in cells.items()}
        cases = []
        for cell, data in cells.items():
            t, r = int(cell[1]), int(cell[2])
            sib_r = f"C{t}{1 - r}"  # the sibling across R (same query)
            sib_t = f"C{1 - t}{r}"  # the sibling across T (same records)
            factors = {**base["factors"], "corrections": 1, "as_known": bool(t),
                       "factorial": {"T": t, "R": r, **meta,
                                     "revise_R": changed(golds[f"C{t}0"], golds[f"C{t}1"]),
                                     "revise_T": changed(golds[f"C0{r}"], golds[f"C1{r}"])}}
            case = {"case_id": f"{fam}-{cell}", "family_id": fam, "split": split, "level": base["level"],
                    "variant": cell, "contrast": f"{fam}-{sib_r}", "edit": None, "factors": factors,
                    "heldout": base["heldout"], "input": data, "siblings": {"R": f"{fam}-{sib_r}", "T": f"{fam}-{sib_t}"}}
            cases.append(finish(case, logic.BOOK))
        return cases
    raise RuntimeError(f"{fam}: no base case met the factorial checks")


def generate_split(split, n, seed=911):
    for i in range(n):
        yield from family(split, i, seed)
