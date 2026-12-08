"""SOOK-JTD release v2: domain-independent logic families on the v1 generator.

v1 (generator.generate_split / generate_sweep, phrasebooks seen/unseen) is unchanged draw for
draw; v2 only adds what Config's v2 fields switch on:

- operators on the compound transitional clause: all, any (needs 2 events), at_least j of m
  (needs 3; 2 <= j <= m - 1), none (negation); the clause holds when its predicates
  "listed event dated before the version start" satisfy the operator;
- the neutral phrasebook: abstract event, attribute and rule names, ISO dates, plain numbers;
- every L4-L6 case has a compound clause (m listed events, arity k = m + the rule's other inputs);
  per level, fires / near_miss, the operator and the level's target (feature changes the answer or
  not) cycle by index, so status x operator is balanced and no operator predicts a status (in L4
  the target is "a clause fired", so there the status follows the target);
- distractor events (read by no rule) are drawn on their own (1-5), not as what is left of a
  fixed event count, so their distribution does not change with arity;
- factors record the compound operator, threshold, predicate values, distractors, epoch and the
  set of operators in the case.

Splits (family ids `jtd2-<split>-<i>`, seed keys `jtd2/<seed>/<split>/<i>`; every split has its
own counterfactual twins in the same split):

  train, dev, test_iid, calibration   ops {all, any, none}, m 1-2 (k <= 4), depth <= 2, seen roles,
                                      epoch 2019
  test_ood_ops     unseen operator composition: the compound clause takes "any" and a rule it
                   depends on takes "none" (in-distribution cases never have an operator other
                   than "all" outside the compound clause, nor two different non-"all" operators)
  test_ood_depth   dependency depth 3 (in-distribution <= 2)
  test_ood_roles   held-out kind:anchor pairs (generator.HELDOUT_PAIRS), all levels
  test_ood_time    dates from 2031 (in-distribution from 2019, within 5 years plus offsets)
  test_ood_arity   k 5-6 (so m 3-5) with at_least available (in-distribution k <= 4, m <= 2)

Sweeps: sweep-op (each operator at fixed structure, fires / near_miss alternating; at_least at
m = 3, the others at m = 2) and sweep-order (k 2-5, operator all, 4 distractors at every k, so
arity is not traded against distractors as in v1's sweep-order with a fixed event count).
"""
from dataclasses import replace
from random import Random

from benchmarks.joint_dependency.generator import LEVELS, Config, counterfactual, make_case

IID_OPS = ("all", "any", "none")
ALL_OPS = ("all", "any", "at_least", "none")
SPLITS = ("train", "dev", "test_iid", "calibration", "test_ood_ops", "test_ood_depth", "test_ood_roles",
          "test_ood_time", "test_ood_arity")
HELDOUT = {"test_ood_ops": "ops", "test_ood_depth": "depth", "test_ood_roles": "roles", "test_ood_time": "time",
           "test_ood_arity": "arity"}
SPLIT_LEVELS = {"ops": ("L5", "L6"), "depth": ("L5", "L6"), "arity": ("L4", "L5", "L6")}
SWEEP_BASE = Config(version=2, rules=2, versions=3, depth=0, exceptions=1, distractors=4)
SWEEP_OPS = {"all": 2, "any": 2, "none": 2, "at_least": 3}  # operator: listed events m
BOOK = "neutral"


def draw(level, rng, heldout=None, op=None):
    """Configuration of one v2 case of a level; heldout: None or a HELDOUT value; `op` fixes the
    compound clause's operator (any needs 2 listed events, at_least 3)."""
    common = {"version": 2, "pairing": "heldout" if heldout == "roles" else "seen",
              "epoch": 2031 if heldout == "time" else 2019, "distractors": rng.randint(1, 5)}
    versions = rng.randint(2, 5)
    missing = rng.choice((0.0, 0.0, 0.0, 0.15, 0.25))
    if level in ("L1", "L2"):
        return Config(rules=1, versions=versions, order=1, exceptions=0, as_known=level == "L2",
                      retro=0.6 if level == "L2" else 0.25, **common)
    if level == "L3":
        return Config(rules=rng.randint(2, 3), versions=versions, order=1, exceptions=0, missing=missing, **common)
    penalty = rng.random() < (0.5 if level == "L4" else 0.3)
    depth = 3 if heldout == "depth" else 0 if level == "L4" else rng.randint(1, 2)
    focal_inputs = 1 + (depth > 0) + (penalty and depth == 0)
    # in distribution k = focal inputs + listed events <= 4; test_ood_arity k = 5-6 (so also m >= 3)
    listed = (rng.randint(5, 6) - focal_inputs if heldout == "arity" else 2 if heldout == "ops" or op == "any"
              else rng.randint(1, 2))
    ops = (op,) if op else ALL_OPS if heldout == "arity" else ("any",) if heldout == "ops" else IID_OPS
    dep_op = "none" if heldout == "ops" else ""
    least = depth + penalty + 1
    rules = rng.randint(4, 5) if heldout == "depth" else rng.randint(1, 2) if level == "L4" else rng.randint(3, 5)
    return Config(rules=rules, versions=versions if depth == 0 else max(versions, 3), depth=depth, order=focal_inputs + listed,
                  exceptions=least + (1 if dep_op else rng.randint(0, 1)),
                  corrections=rng.randint(1, 2) if level == "L6" else 0, missing=missing, penalty=penalty,
                  lenity=penalty, ops=ops, dep_op=dep_op, **common)


def generate_split(split, n, seed=911, twins=True):
    """`n` original cases of a v2 split and, with `twins`, one counterfactual twin each."""
    heldout = HELDOUT.get(split)
    levels = SPLIT_LEVELS.get(heldout, LEVELS)
    ops = ("any",) if heldout == "ops" else ALL_OPS if heldout == "arity" else IID_OPS
    width = len(levels)
    for i in range(n):
        level = levels[i % width]
        target = (i // width) % 2 == 0
        # per level: target alternates every case, the compound status every 2, the operator every 4,
        # so status x operator x target is balanced and the operator does not predict the status
        op = ops[(i // (4 * width)) % len(ops)]
        compound = None
        if level == "L4":  # L4's target is "a clause fired", so it fixes the status: fires iff target
            compound = "fires" if target else "near_miss"
        elif level in ("L5", "L6"):
            compound = ("fires", "near_miss")[(i // (2 * width)) % 2]
        key = f"jtd2/{seed}/{split}/{i}"
        case = make_case(f"jtd2-{split}-{i:05d}", split, level, key, heldout=heldout, target=target,
                         compound=compound, book=BOOK,
                         draw=lambda lv, rng, h, op=op: draw(lv, rng, h, op if lv in ("L4", "L5", "L6") else None))
        twin = counterfactual(case, Random(key + "/cf"), want_change=i % 4 < 2) if twins else None
        yield case
        if twin is not None:
            yield twin


def generate_sweep(factor, n, seed=911):
    """sweep-op: `n` cases per operator; sweep-order: `n` per k = 2-5 (operator all, 4 distractors)."""
    values = SWEEP_OPS if factor == "op" else (2, 3, 4, 5)
    for value in values:
        cfg = (replace(SWEEP_BASE, order=1 + SWEEP_OPS[value], ops=(value,)) if factor == "op"
               else replace(SWEEP_BASE, order=value, ops=("all",)))
        for i in range(n):
            cid = f"jtd2-sweep-{factor}-{value}-{i:04d}"
            yield make_case(cid, f"sweep-{factor}", "sweep", f"jtd2/{seed}/sweep/{factor}/{value}/{i}", config=cfg,
                            compound=("fires", "near_miss")[i % 2], book=BOOK)
