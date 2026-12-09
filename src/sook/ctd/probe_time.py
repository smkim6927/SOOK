"""Do frozen text embeddings state dates linearly? (gate G2; descriptive, no claim of reasoning)

  python -m sook.ctd.probe_time --config experiments/ctd/configs/base.json \
      [--fit train --tests test_iid test_ood_time] [--limit 0] [--out experiments/ctd/probe-time]

Lines: the record lines the CTD model embeds (data.item_texts of the case text): event lines with a
known date (target: the event date, not the logging date on the same line) and version lines (target:
the effective date). Gold dates are probe labels only. Probes are fitted on the lines of --fit and
scored on each of --tests; test_ood_time has dates outside the training years (extrapolation).

  date        ridge regression of the day (days since 2000-01-01) from one line: R^2, MAE in days
  order       two dated lines of one case: is the first earlier? logistic on e_i - e_j
  reference   an event line and a version line of one case: is the event dated before the version's
              effective date? logistic on e_event - e_version; and ridge regression of the signed
              difference in days from [e_event, e_version] (R^2)
Controls, each through the same probes:
  hash        the hash encoder (words and character trigrams): what surface tokens give
  shuffled    the encoder, with the training targets permuted: chance level (mean of 5 permutations)
  parsed      the parsed day itself as the only feature: the ceiling of a linear read-out
Ridge strength is chosen on a 30% family hold-out of the fitting lines. Out of the fitted day range R^2
can be far below 0 from an offset alone; the Spearman correlation shows whether the order survives. Writes probe-time.json and
probe-time.md to --out.
"""
import argparse
from collections import namedtuple
from datetime import date
import hashlib
import json
from pathlib import Path
import random

import torch

from sook.ctd.config import Config
from sook.ctd.data import EPOCH, item_texts
from sook.ctd.encoder import EmbeddingCache, HashEncoder, build_encoder
from sook.ctd.probe import fit_probe

LAMBDAS = (1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4)
SHUFFLES = 5   # the shuffled control is averaged over this many permutations (one is noisy)


def day(text):
    return date.fromisoformat(text).toordinal() - EPOCH


Lines = namedtuple("Lines", "texts days families order reference")


def lines(cases, lang, pairs=20, seed=911):
    """The dated lines of `cases` and pairs of them; a pair is (line i, line j, label, i's day - j's day)."""
    rng = random.Random(seed)
    texts, days, families, order, reference = [], [], [], [], []
    for case in cases:
        line = item_texts(case["nl"][lang])
        data = case["input"]
        events = [(e["id"], day(e["date"])) for e in data["events"] if e["date"] and e["id"] in line]
        versions = [(v["id"], day(v["effective_from"])) for r in data["rules"] for v in r["versions"] if v["id"] in line]
        index = {}
        for rid, d in events + versions:
            index[rid] = len(texts)
            texts.append(line[rid])
            days.append(d)
            families.append(case.get("family_id") or case["case_id"])
        dated = events + versions
        both = [(a, b) for a in range(len(dated)) for b in range(a + 1, len(dated)) if dated[a][1] != dated[b][1]]
        for a, b in rng.sample(both, min(pairs, len(both))):
            (i, di), (j, dj) = (dated[a], dated[b]) if rng.random() < 0.5 else (dated[b], dated[a])
            order.append((index[i], index[j], int(di < dj), di - dj))
        cross = [(e, v) for e in events for v in versions if e[1] != v[1]]
        for (e, de), (v, dv) in rng.sample(cross, min(pairs, len(cross))):
            reference.append((index[e], index[v], int(de < dv), de - dv))
    return Lines(texts, torch.tensor(days, dtype=torch.float32), families, order, reference)


def _standard(train, *rest):
    mean, std = train.mean(0), train.std(0).clamp_min(1e-6)
    return [(x - mean) / std for x in (train, *rest)]


def _solve(x, y, lam):
    x1 = torch.cat([x, torch.ones(len(x), 1)], 1).double()
    reg = lam * torch.eye(x1.shape[1], dtype=torch.float64)
    reg[-1, -1] = 0.0
    return torch.linalg.solve(x1.T @ x1 + reg, x1.T @ y.double())


def _predict(x, w):
    return (torch.cat([x, torch.ones(len(x), 1)], 1).double() @ w).float()


def ridge(x_fit, y_fit, families, tests):
    """{"lambda", test: {"r2", "mae", "n"}}: ridge regression; lambda chosen on a 30% family hold-out."""
    hold = torch.tensor([int(hashlib.sha256(f.encode()).hexdigest(), 16) % 10 >= 7 for f in families])
    y_mean, y_std = y_fit.mean(), y_fit.std().clamp_min(1e-6)
    a, b = _standard(x_fit[~hold], x_fit[hold])
    target = (y_fit[~hold] - y_mean) / y_std
    best = min(LAMBDAS, key=lambda lam: float(((_predict(b, _solve(a, target, lam)) * y_std + y_mean
                                                - y_fit[hold]) ** 2).mean()))
    xs = _standard(x_fit, *(x for x, _ in tests.values()))
    w = _solve(xs[0], (y_fit - y_mean) / y_std, best)
    out = {"lambda": best}
    for (name, (_, y)), x in zip(tests.items(), xs[1:], strict=True):
        pred = _predict(x, w) * y_std + y_mean
        r2 = 1 - float(((pred - y) ** 2).sum() / ((y - y.mean()) ** 2).sum().clamp_min(1e-9))
        out[name] = {"r2": r2, "spearman": _spearman(pred, y), "mae": float((pred - y).abs().mean()), "n": len(y)}
    return out


def _spearman(a, b):
    """Rank correlation (ties broken by position): order kept even when the scale is off."""
    ra, rb = a.argsort().argsort().float(), b.argsort().argsort().float()
    ra, rb = ra - ra.mean(), rb - rb.mean()
    return float((ra * rb).sum() / ((ra.norm() * rb.norm()).clamp_min(1e-9)))


def _mean(trees):
    """Leaf-wise mean of equally shaped result dicts."""
    if isinstance(trees[0], dict):
        return {k: _mean([t[k] for t in trees]) for k in trees[0]}
    return sum(trees) / len(trees)


def logistic(x_fit, y_fit, tests):
    """{test: {"accuracy", "majority", "n"}}: a linear probe fitted on x_fit (sook.ctd.probe.fit_probe)."""
    out = {}
    for name, (x, y) in tests.items():
        mask = torch.cat([torch.ones(len(x_fit), dtype=torch.bool), torch.zeros(len(x), dtype=torch.bool)])
        acc, majority, _ = fit_probe(torch.cat([x_fit, x]), torch.cat([y_fit, y]).long(), mask)
        out[name] = {"accuracy": acc, "majority": majority, "n": len(y)}
    return out


def _pair(vectors, pairs, join):
    x = join(vectors[[p[0] for p in pairs]], vectors[[p[1] for p in pairs]])
    return x, torch.tensor([p[2] for p in pairs]), torch.tensor([float(p[3]) for p in pairs])


def probes(vectors, sets, shuffle=False, seed=911):
    """The probes for one feature source: vectors[name] [n, d] row-aligned with sets[name].texts;
    sets["fit"] fits, every other name is scored. shuffle permutes the fitting targets."""
    g = torch.Generator().manual_seed(seed)
    perm = (lambda y: y[torch.randperm(len(y), generator=g)]) if shuffle else (lambda y: y)
    tests = [n for n in sets if n != "fit"]
    fit = sets["fit"]
    diff, cat = (lambda a, b: a - b), (lambda a, b: torch.cat([a, b], 1))
    out = {"date": ridge(vectors["fit"], perm(fit.days), fit.families,
                         {n: (vectors[n], sets[n].days) for n in tests})}
    for which in ("order", "reference"):
        x, y, _ = _pair(vectors["fit"], getattr(fit, which), diff)
        out[which] = logistic(x, perm(y), {n: _pair(vectors[n], getattr(sets[n], which), diff)[:2] for n in tests})
    x, _, d = _pair(vectors["fit"], fit.reference, cat)
    tested = {n: _pair(vectors[n], sets[n].reference, cat) for n in tests}
    out["reference_days"] = ridge(x, perm(d), [fit.families[p[0]] for p in fit.reference],
                                  {n: (t[0], t[2]) for n, t in tested.items()})
    return out


def run(config, fit_split, tests, limit, out, encode=None):
    """Write probe-time.json and probe-time.md to `out`; `encode` replaces the configured encoder (tests)."""
    def read(split):
        path = Path(config.data) / f"{split}.jsonl"
        cases = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        return cases[:limit] if limit else cases
    sets = {"fit": lines(read(fit_split), config.lang), **{n: lines(read(n), config.lang) for n in tests}}
    caches = []
    if encode is None:
        caches.append(EmbeddingCache(build_encoder(config), config.cache))
        encode = caches[-1].encode
    caches.append(EmbeddingCache(HashEncoder(config.encoder_dim), config.cache))
    hashed = caches[-1].encode
    sources = {"encoder": ({n: encode(s.texts) for n, s in sets.items()}, False),
               "hash": ({n: hashed(s.texts) for n, s in sets.items()}, False)}
    sources["shuffled"] = (sources["encoder"][0], True)
    sources["parsed"] = ({n: s.days.unsqueeze(1) for n, s in sets.items()}, False)
    for cache in caches:
        cache.save()
    result = {"config": {"encoder": config.encoder, "encoder_revision": config.encoder_revision, "data": config.data,
                         "fit": fit_split, "tests": list(tests), "limit": limit, "lang": config.lang},
              "lines": {n: len(s.texts) for n, s in sets.items()},
              "days": {n: [float(s.days.min()), float(s.days.max())] for n, s in sets.items()},
              "probes": {name: _mean([probes(vectors, sets, shuffle=True, seed=k) for k in range(SHUFFLES)]) if shuffle
                         else probes(vectors, sets) for name, (vectors, shuffle) in sources.items()}}
    out.mkdir(parents=True, exist_ok=True)
    (out / "probe-time.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (out / "probe-time.md").write_text(markdown(result), encoding="utf-8")
    return result


def markdown(result):
    c, tests = result["config"], result["config"]["tests"]
    rows = [f"# Date probes: {c['encoder']} ({c['encoder_revision']})\n",
            f"Fitted on {c['fit']} ({result['lines']['fit']} lines); day ranges (days since 2000-01-01): "
            + ", ".join(f"{n} {lo:.0f}..{hi:.0f}" for n, (lo, hi) in result["days"].items()) + ".\n",
            "| source | split | date R² | date Spearman | date MAE (days) | order acc. | reference acc. | "
            "reference days R² |", "|---|---|---|---|---|---|---|---|"]
    for source, p in result["probes"].items():
        for n in tests:
            rows.append(f"| {source} | {n} | {p['date'][n]['r2']:.3f} | {p['date'][n]['spearman']:.3f} | "
                        f"{p['date'][n]['mae']:.0f} | "
                        f"{p['order'][n]['accuracy']:.3f} (maj. {p['order'][n]['majority']:.3f}) | "
                        f"{p['reference'][n]['accuracy']:.3f} (maj. {p['reference'][n]['majority']:.3f}) | "
                        f"{p['reference_days'][n]['r2']:.3f} |")
    rows.append("\nencoder: the configured embedder; hash: surface tokens; shuffled: the encoder with permuted "
                "fitting targets (chance); parsed: the parsed day as the only feature (ceiling of a linear read-out). "
                "Probe accuracy says what is linearly decodable, not that a model uses it.\n")
    return "\n".join(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--set", nargs="*", default=[], help="key=value overrides (JSON values)")
    parser.add_argument("--fit", default="train")
    parser.add_argument("--tests", nargs="+", default=["test_iid", "test_ood_time"])
    parser.add_argument("--limit", type=int, default=0, help="cases per split (0: all)")
    parser.add_argument("--out", type=Path, default=Path("experiments/ctd/probe-time"))
    args = parser.parse_args(argv)
    overrides = {}
    for item in args.set:
        k, v = item.split("=", 1)
        try:
            overrides[k] = json.loads(v)
        except json.JSONDecodeError:
            overrides[k] = v
    result = run(Config.load(args.config, **overrides), args.fit, args.tests, args.limit, args.out)
    print(markdown(result))


if __name__ == "__main__":
    main()
