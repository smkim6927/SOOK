"""The paper's tables from finished evaluation folders, as markdown and LaTeX (CPU; docs/53, docs/54).

  python scripts/paper_tables.py [--runs experiments/runs] [--tables main probes ...] [--ci] [--out DIR]

Values are recomputed from each run's predictions.jsonl (scripts/paired_bootstrap.py), so runs scored before a
metric existed need no new generation. Per test set:
  all 4    families with all four cells right (%)
  leaked   leakable outputs that took the late records' value (%); lower is better
  apply    apply cost, E_C11 - E_C10 over before families (points); lower is better (over-suppression shows here)
Tables (a cell no run has yet is "-", a row with no cell is left out):
  prompt   why training: API models and the untrained 8B model under prompting, on the API runs' families
  main     trained methods per base model, three test sets per table (mean over seeds; "(s=2)" when fewer)
  probes   moved cutoff, shifted dates, the date a cutoff names (role), long files
  scope    the scope step: list, rule, embedding scorer, oracle
  curve    training families per kind
  dllm     LLaDA under JustGRPO (docs/53; not reported by default)
--ci adds 95% intervals (families and seeds resampled) and marks a trained method against SFT (cad+): ▲ better,
▼ worse, when the paired difference stays significant after Holm's correction over all such tests in the table.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from scripts import paired_bootstrap as B  # noqa: E402
from sook.lm import real as R  # noqa: E402
from sook.lm.cfr import outputs_of  # noqa: E402

SEEDS = (777, 911, 4041)
TAGS = ("eval-real-v3", "eval-real-v3-rest", "eval-real-v2", "eval-real", "eval-real-probes", "")  # "": api-lm/<run>
NAMES = {"ms-test": "Statute-Multi", "mt-test": "Tenure-Multi", "rj-test": "Joint", "rc-test": "Cited",
         "rs-test": "Statute", "ra-test": "Appeal (rev.)", "rt-test": "Tenure", "rk-test": "KoLEG", "rf-test": "Facts"}
MAIN = ((("ms-test", None), ("mt-test", None), ("rj-test", None)),
        (("rc-test", None), ("rs-test", None), ("ra-test", "reversed")),
        (("rt-test", None), ("rk-test", None), ("rf-test", None)))
METRIC = {"all4": "all4", "leaked": "leaked", "apply": "apply_cost", "joint": "joint", "leak": "leak_effect"}
LOWER = ("leaked", "apply", "leak")
COLUMNS = (("all 4", "all4"), ("leaked", "leaked"), ("apply", "apply"))
TRAINED = (("SFT (CAD)", "cad+"), ("SFT, more pairs", "cad++"), ("DPO", "dpo"), ("GRPO", "grpo"),
           ("TEMPO-style GRPO", "grpo-tempo"), ("TCFT-style", "tcft-mix"), ("Ours: scope as list", "view-cut-bal"),
           ("Ours: scope as rule", "view-rule"))
MODELS = (("Qwen3-8B", "lm-Qwen3-8B"), ("Llama-3.1-8B", "lm-Llama-3.1-8B-Instruct"))
API = (("gpt-oss-120b", "openai_gpt-oss-120b-real-v3"), ("Claude Sonnet 5", "anthropic_claude-sonnet-5-real-v3"))
PROMPTS = (("answer", ""), ("recall", "-recall"), ("cutoff note", "-cutoff-meta"), ("S2A", "-s2a"),
           ("audit", "-audit"), ("scope-then-answer (list)", "-view"), ("scope-then-answer (rule)", "-view-rule"))


def seeds(run):
    return [f"{run}-s{s}" for s in SEEDS]


def holm(ps):
    """Holm-adjusted p-values, in the order given."""
    out, running = [None] * len(ps), 0.0
    for rank, i in enumerate(sorted(range(len(ps)), key=lambda i: ps[i])):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = running
    return out


class Runs:
    """Finds run folders under the runs directory and scores them from their predictions."""

    def __init__(self, root, ci=False, draws=1000):
        self.root, self.ci, self.draws, self.cache = Path(root), ci, draws, {}

    def find(self, dirs, names, split):
        """Run folders (one per seed found) for `names` under the first of `dirs` x TAGS that has the split."""
        for d in dirs:
            for tag in TAGS:
                found = [self.root / d / tag / n for n in names if (self.root / d / tag / n / split / "metrics.json").exists()]
                if found:
                    return found
        return []

    def rows(self, folder, split, group=None):
        key = (folder, split, group)
        if key not in self.cache:
            self.cache[key] = B.family_rows(folder, split, B.default_data(split), group)
        return self.cache[key]

    def value(self, folders, split, what, group=None, keep=None):
        """Mean over seed folders: all4, leaked, apply, joint, leak (effect); scope or rule (exact) from metrics."""
        if not folders:
            return None
        if what in ("scope", "rule"):
            vals = [(json.loads((f / split / "metrics.json").read_text()).get("scope") or {})
                    .get("exact" if what == "scope" else "rule_exact") for f in folders]
            vals = [v for v in vals if v is not None]
            return sum(vals) / len(vals) if vals else None
        return B.point([self.rows(f, split, group) for f in folders], keep)[METRIC[what]]

    def test(self, folders, split, what, group=None, versus=None, keep=None):
        """(95% interval of the value, paired difference from `versus`, its p) with families and seeds resampled."""
        if not self.ci or not folders or what not in METRIC:
            return None, None, None
        rows = lambda fs: [self.rows(f, split, group) for f in fs]  # noqa: E731
        m = B.compare(rows(folders), rows(versus) if versus else None, draws=self.draws, keep=keep)["metrics"][METRIC[what]]
        return m["a_ci"], m.get("diff"), m.get("p")


def pct(v, signed=False):
    return "-" if v is None else (f"{100 * v:+.1f}" if signed else f"{100 * v:.1f}")


class Table:
    def __init__(self, name, caption, groups):
        """groups: [(group title, [subcolumn titles])]; rows are added as (label, [cell text])."""
        self.name, self.caption, self.groups, self.rows = name, caption, groups, []

    def add(self, label, cells, rule=False):
        if any(c != "-" for c in cells):
            self.rows.append((label, cells, rule))

    def markdown(self):
        heads = [f"{g} {s}".strip() for g, subs in self.groups for s in subs]
        out = [f"### {self.name}: {self.caption}", "", "| | " + " | ".join(heads) + " |",
               "|---|" + "---:|" * len(heads)]
        out += [f"| {label} | " + " | ".join(cells) + " |" for label, cells, _ in self.rows]
        return "\n".join(out)

    def latex(self):
        n = sum(len(s) for _, s in self.groups)
        top = " & ".join(f"\\multicolumn{{{len(s)}}}{{c}}{{{g}}}" if len(s) > 1 else g for g, s in self.groups)
        rules, at = [], 2
        for _, s in self.groups:
            if len(s) > 1:
                rules.append(f"\\cmidrule(lr){{{at}-{at + len(s) - 1}}}")
            at += len(s)
        sub = " & ".join(x for _, s in self.groups for x in s)
        body = []
        for label, cells, rule in self.rows:
            if rule:
                body.append("\\midrule")
            cells = [c.replace("▲", "$^{\\blacktriangle}$").replace("▼", "$^{\\blacktriangledown}$") for c in cells]
            body.append(label.replace("_", "\\_") + " & " + " & ".join(cells) + " \\\\")
        return "\n".join([f"% {self.name}: {self.caption}", "\\begin{tabular}{l" + "r" * n + "}", "\\toprule",
                          " & " + top + " \\\\", " ".join(rules), " & " + sub + " \\\\", "\\midrule", *body,
                          "\\bottomrule", "\\end{tabular}"])


def metric_table(runs, name, caption, columns, rows, metrics=COLUMNS, keep_from=None):
    """Rows [(label, dirs, names, versus names or None, rule above)] x test sets x metrics. Values and tests first,
    then Holm over the table's tests and the marks. keep_from: (dirs, names) whose families each test set's rows are
    restricted to (the API runs in the prompt table)."""
    t = Table(name, caption, [(NAMES.get(s, s), [m for m, _ in metrics]) for s, _ in columns])
    cells, tests = [], []
    for label, dirs, names, versus, rule in rows:
        line = []
        for split, group in columns:
            ref_keep = runs.find(*keep_from, split) if keep_from else None
            keep = set(runs.rows(ref_keep[0], split, group)) if ref_keep else None
            found = runs.find(dirs, names, split)
            ref = runs.find(dirs, versus, split) if versus else None
            for _, what in metrics:
                v = runs.value(found, split, what, group, keep)
                ci, diff, p = runs.test(found, split, what, group, ref, keep) if v is not None else (None, None, None)
                text = pct(v, signed=what in ("apply", "leak"))
                if ci and ci[0] is not None:
                    text += f" [{100 * ci[0]:.1f}, {100 * ci[1]:.1f}]"
                if len(names) > 1 and found and len(found) < len(names):
                    text += f" (s={len(found)})"
                if p is not None and diff is not None:
                    tests.append((len(cells), len(line), p, diff < 0 if what in LOWER else diff > 0))
                line.append(text)
        cells.append((label, line, rule))
    for (r, c, _, better), q in zip(tests, holm([p for _, _, p, _ in tests]), strict=True):
        if q < 0.05:
            cells[r][1][c] += "▲" if better else "▼"
    for label, line, rule in cells:
        t.add(label, line, rule)
    return t


def main_tables(runs):
    out = []
    for model, d in MODELS:
        rows = [("Base model", [d, f"{d}-real-v3", f"{d}-real-v2"], ["base"], None, False),
                ("Base, scope-then-answer prompt", [d, f"{d}-real-v3", f"{d}-real-v2"], ["base-view"], None, False),
                ("Base, rule prompt", [d, f"{d}-real-v3"], ["base-view-rule"], None, False),
                ("Base, oracle scope", [d, f"{d}-real-v3"], ["base-view-oracle"], None, False)]  # the program alone
        rows += [(label, [f"{d}-real-v3"], seeds(run), None if run == "cad+" else seeds("cad+"), i == 0)
                 for i, (label, run) in enumerate(TRAINED)]
        for n, columns in enumerate(MAIN):
            out.append(metric_table(runs, f"main-{n + 1}-{model}", f"{model}, trained on SOOK-Real; mean over seeds",
                                    columns, rows))
    return out


def prompt_table(runs):
    rows = []
    for model, name in API:
        rows += [(f"{model}: {p}", ["api-lm"], [name + suffix], None, i == 0) for i, (p, suffix) in enumerate(PROMPTS)]
    rows += [(f"Qwen3-8B: {p}", ["lm-Qwen3-8B", "lm-Qwen3-8B-real-v3"], ["base" + suffix], None, i == 0)
             for i, (p, suffix) in enumerate(PROMPTS)]
    return [metric_table(runs, "prompt", "Untrained models under prompting, on the families the API runs scored",
                         (("ms-test", None), ("rj-test", None), ("rc-test", None)), rows,
                         keep_from=(["api-lm"], [API[0][1], API[1][1]]))]


def twins(folder, split):
    """Share of role twin pairs (one file, the cutoff naming either date) with both leak-cell answers right, each
    scored as the main scorer does (every gold output; extra keys do not count)."""
    path = folder / split / "predictions.jsonl"
    if not path.exists():
        return None
    pred = {r["id"]: outputs_of(r.get("prediction")) for r in B.read(path)}
    pairs = {}
    for i, c in R.load_inputs(split, ROOT / "data/processed/real").items():
        if c["variant"] == "C11" and i in pred:
            pairs.setdefault(c["meta"]["twin"], []).append(all(pred[i].get(f) == v for f, v in R.golds(c).items()))
    done = [all(v) for v in pairs.values() if len(v) == 2]
    return sum(done) / len(done) if done else None


def probe_tables(runs, model_dir="lm-Qwen3-8B-real-v3"):
    methods = (("SFT (CAD)", "cad+"), ("Ours: list", "view-cut-bal"), ("Ours: rule", "view-rule"))
    moved = Table("probes-moved", "All four cells right (%) on the test set and under each probe; seed 777",
                  [("", ["test", "stay", "cross", "shift in", "shift out"])])
    for kind in ("rs", "rt", "ms", "mt"):
        for i, (label, run) in enumerate(methods):
            names = [f"{run}-s777"]
            splits = [f"{kind}-test"] + [f"{kind}-{p}" for p in ("stay", "cross", "shiftin", "shiftout")]
            moved.add(f"{NAMES[f'{kind}-test']}: {label}",
                      [pct(runs.value(runs.find([model_dir], names, s), s, "all4")) for s in splits], i == 0)
    role = Table("probes-role-long", "Role twins (the cutoff names promulgation or effect) and long files",
                 [("Role", ["all 4", "twins", "leaked (effect)", "apply (promulg.)"]),
                  ("Long, all 4", ["4 art.", "10 art.", "20 art."]), ("Long", ["leaked"])])
    base = [("Base model", ["base"]), ("Base, list prompt", ["base-view"]), ("Base, rule prompt", ["base-view-rule"])]
    rows = [(label, model_dir, names) for label, names in base + [(lab, [f"{run}-s777"]) for lab, run in methods]]
    rows.append(("Ours: rule, + role families in training", f"{model_dir}-with-rr", ["view-rule-s777"]))  # docs/53 §9
    for i, (label, d, names) in enumerate(rows):
        rr, rl = runs.find([d], names, "rr-test"), runs.find([d], names, "rl-test")
        cells = [pct(runs.value(rr, "rr-test", "all4")), pct(twins(rr[0], "rr-test")) if rr else "-",
                 pct(runs.value(rr, "rr-test", "leaked", "basis_effective")),
                 pct(runs.value(rr, "rr-test", "apply", "basis_promulgated"), True)]
        cells += [pct(runs.value(rl, "rl-test", "all4", f"long_{n}")) for n in (4, 10, 20)]
        cells.append(pct(runs.value(rl, "rl-test", "leaked")))
        role.add(label, cells, i == len(base))
    return [moved, role]


def scope_table(runs, model_dir="lm-Qwen3-8B-real-v3"):
    splits = ("rj-test", "rk-test", "ms-test", "rc-test")
    t = Table("scope", "The scope step: exact excluded set, all four cells right and leaked (%)",
              [(NAMES[s], ["scope", "all 4", "leaked"]) for s in splits])
    scorers = sorted(p.name for p in (runs.root / model_dir / "eval-real-v3").glob("view-cut-bal-s777-view-file-*"))
    rows = [("LM lists the late records", ["view-cut-bal-s777"]), ("LM states the rule", ["view-rule-s777"])]
    rows += [(f"Embedding scorer ({n.split('view-file-')[1]})", [n]) for n in scorers]
    rows += [("Oracle scope", ["view-cut-bal-s777-view-oracle"])]
    for label, names in rows:
        cells = []
        for s in splits:
            f = runs.find([model_dir], names, s)
            cells += [pct(runs.value(f, s, w)) for w in ("scope", "all4", "leaked")]
        t.add(label, cells)
    return [t]


def curve_table(runs):
    splits = ("ms-test", "rj-test", "rk-test")
    t = Table("curve", "Training families per kind (seed 777): all four cells right and leaked (%)",
              [(NAMES[s], ["all 4", "leaked"]) for s in splits] + [("Role", ["twins"])])
    for i, (n, d) in enumerate((("50", "lm-Qwen3-8B-real-v3-f50"), ("200", "lm-Qwen3-8B-real-v3-f200"),
                                ("800", "lm-Qwen3-8B-real-v3-f800"), ("all", "lm-Qwen3-8B-real-v3"))):
        for j, (label, run) in enumerate((("SFT", "cad+"), ("list", "view-cut-bal"), ("rule", "view-rule"))):
            names, cells = [f"{run}-s777"], []
            for s in splits:
                f = runs.find([d], names, s)
                cells += [pct(runs.value(f, s, "all4")), pct(runs.value(f, s, "leaked"))]
            rr = runs.find([d], names, "rr-test")
            cells.append(pct(twins(rr[0], "rr-test")) if rr else "-")
            t.add(f"{n}: {label}", cells, j == 0 and i > 0)
    return [t]


def dllm_table(runs):
    t = Table("dllm", "LLaDA-8B-Instruct, untrained and under JustGRPO (docs/53; not reported by default)",
              [(NAMES[s], ["all 4", "leaked"]) for s in ("rt-test", "mt-test")])
    d = runs.root / "dllm-LLaDA-8B-Instruct" / "eval"
    rows = [(f"Untrained: {m}", f"base-{m}") for m in ("answer", "view", "view-rule", "view-oracle")]
    rows += [("JustGRPO, answer directly", "justgrpo-ans-s777"), ("JustGRPO, scope as rule", "justgrpo-view-s777")]
    for label, name in rows:
        cells = []
        for s in ("rt-test", "mt-test"):
            f = [d / name] if (d / name / s / "metrics.json").exists() else []
            cells += [pct(runs.value(f, s, "all4")), pct(runs.value(f, s, "leaked"))]
        t.add(label, cells)
    return [t]


BUILDERS = {"prompt": prompt_table, "main": main_tables, "probes": probe_tables, "scope": scope_table,
            "curve": curve_table, "dllm": dllm_table}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--runs", type=Path, default=ROOT / "experiments/runs")
    p.add_argument("--tables", nargs="*", default=list(BUILDERS), choices=list(BUILDERS))
    p.add_argument("--ci", action="store_true", help="bootstrap intervals and ▲/▼ marks (slower)")
    p.add_argument("--draws", type=int, default=1000)
    p.add_argument("--out", type=Path, help="folder for the LaTeX files (default: <runs>/paper-tables)")
    args = p.parse_args(argv)
    runs = Runs(args.runs, args.ci, args.draws)
    out = args.out or args.runs / "paper-tables"
    tables = [t for name in args.tables for t in BUILDERS[name](runs)]
    out.mkdir(parents=True, exist_ok=True)
    for t in tables:
        print(t.markdown() + ("\n(no run yet)" if not t.rows else "") + "\n")
        if t.rows:
            (out / f"{t.name}.tex").write_text(t.latex() + "\n", encoding="utf-8")
    return tables


if __name__ == "__main__":
    main()
