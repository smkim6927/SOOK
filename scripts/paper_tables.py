"""The paper's tables from finished evaluation folders, as markdown and LaTeX (CPU; docs/53).

  python scripts/paper_tables.py [--runs experiments/runs] [--tables main probes ...] [--ci] [--out DIR]

Tables (a cell no run has yet is "-", a row with no cell is left out):
  prompt   why training: untrained API models and the untrained 8B model under prompting methods
  main     trained methods per base model: joint and leak effect per test set (mean over seeds)
  probes   moved cutoff, shifted dates, the date a cutoff names (role), long files
  scope    the scope step: list, rule, embedding scorer, oracle
  curve    training families per kind against joint and leak
  dllm     LLaDA under JustGRPO (docs/53; not reported by default)
--ci adds the 95% family-bootstrap interval of each method's value (seeds averaged) and marks with † a trained
method whose paired difference from SFT (cad+) on that test set excludes 0. LaTeX files go to --out.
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
MULTI = (("ms-test", None), ("mt-test", None), ("rj-test", None))
SINGLE = (("rc-test", None), ("rs-test", None), ("ra-test", "reversed"), ("rt-test", None), ("rk-test", None),
          ("rf-test", None))
TRAINED = (("SFT (CAD)", "cad+"), ("SFT, more pairs", "cad++"), ("DPO", "dpo"), ("GRPO", "grpo"),
           ("TEMPO-style GRPO", "grpo-tempo"), ("TCFT-style", "tcft-mix"), ("Ours: scope as list", "view-cut-bal"),
           ("Ours: scope as rule", "view-rule"))
MODELS = (("Qwen3-8B", "lm-Qwen3-8B"), ("Llama-3.1-8B", "lm-Llama-3.1-8B-Instruct"))
API = (("gpt-oss-120b", "openai_gpt-oss-120b-real-v3"), ("Claude Sonnet 5", "anthropic_claude-sonnet-5-real-v3"))
PROMPTS = (("answer", ""), ("recall", "-recall"), ("cutoff note", "-cutoff-meta"), ("S2A", "-s2a"),
           ("audit", "-audit"), ("scope-then-answer (list)", "-view"), ("scope-then-answer (rule)", "-view-rule"))


def seeds(run):
    return [f"{run}-s{s}" for s in SEEDS]


class Runs:
    """Finds run folders under the runs directory and reads their metrics."""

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

    def metrics(self, folder, split):
        key = (folder, split)
        if key not in self.cache:
            self.cache[key] = json.loads((folder / split / "metrics.json").read_text())
        return self.cache[key]

    def value(self, folders, split, what, group=None):
        """Mean over seed folders of one value: joint, leak (leak effect), apply, scope (exact), rule (rule exact)."""
        vals = []
        for f in folders:
            m = self.metrics(f, split)
            fac = (m.get("groups") or {}).get(group) if group else m.get("factorial")
            if what == "joint":
                v = m.get("joint") if not group else (None if not fac else 1 - sum(fac[f"E_{c}"]["rate"] for c in R.CELLS) / 4)
            elif what in ("leak", "apply"):
                v = ((fac or {}).get("leak_effect" if what == "leak" else "apply_cost") or {}).get("rate")
            else:
                v = (m.get("scope") or {}).get("exact" if what == "scope" else "rule_exact")
            if v is not None:
                vals.append(v)
        return sum(vals) / len(vals) if vals else None

    def interval(self, folders, split, what, group=None, versus=None):
        """(95% interval of the seed mean, whether the paired difference from `versus` excludes 0) for joint/leak."""
        if not self.ci or what not in ("joint", "leak") or not folders:
            return None, False
        rows = lambda fs: [B.family_rows(f, split, B.default_data(split), group) for f in fs]  # noqa: E731
        try:
            res = B.compare(rows(folders), rows(versus) if versus else None, draws=self.draws)
        except (FileNotFoundError, SystemExit):
            return None, False
        m = res["metrics"]["joint" if what == "joint" else "leak_effect"]
        ci = m.get("diff_ci") if versus else None
        return m["a_ci"], bool(ci and ci[0] is not None and (ci[0] > 0 or ci[1] < 0))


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
        rules = []
        at = 2
        for _, s in self.groups:
            if len(s) > 1:
                rules.append(f"\\cmidrule(lr){{{at}-{at + len(s) - 1}}}")
            at += len(s)
        sub = " & ".join(x for _, s in self.groups for x in s)
        body = []
        for label, cells, rule in self.rows:
            if rule:
                body.append("\\midrule")
            body.append(label.replace("_", "\\_") + " & " + " & ".join(c.replace("†", "$^\\dagger$") for c in cells) + " \\\\")
        return "\n".join([f"% {self.name}: {self.caption}", "\\begin{tabular}{l" + "r" * n + "}", "\\toprule",
                          " & " + top + " \\\\", " ".join(rules), " & " + sub + " \\\\", "\\midrule", *body,
                          "\\bottomrule", "\\end{tabular}"])


def cell(runs, folders, split, what, group=None, versus=None):
    v = runs.value(folders, split, what, group) if folders else None
    ci, sig = runs.interval(folders, split, what, group, versus) if v is not None else (None, False)
    text = pct(v, signed=what in ("leak", "apply"))
    if ci and ci[0] is not None:
        text += f" [{100 * ci[0]:.1f}, {100 * ci[1]:.1f}]"
    return text + ("†" if sig else "")


def jl_table(runs, name, caption, columns, rows):
    """Joint and leak effect per test set; rows: [(label, dirs, names, versus names or None, rule above)]."""
    t = Table(name, caption, [(NAMES.get(s, s) + (f" ({g})" if g and s != "ra-test" else ""), ["joint", "leak"])
                              for s, g in columns])
    for label, dirs, names, versus, rule in rows:
        cells = []
        for split, group in columns:
            found = runs.find(dirs, names, split)
            ref = runs.find(dirs, versus, split) if versus else None
            cells += [cell(runs, found, split, "joint", group, ref), cell(runs, found, split, "leak", group, ref)]
        t.add(label, cells, rule)
    return t


def main_tables(runs):
    out = []
    for model, d in MODELS:
        rows = [("Base model", [d, f"{d}-real-v3", f"{d}-real-v2"], ["base"], None, False),
                ("Base, scope-then-answer prompt", [d, f"{d}-real-v3", f"{d}-real-v2"], ["base-view"], None, False)]
        rows += [(label, [f"{d}-real-v3"], seeds(run), None if run == "cad+" else seeds("cad+"), i == 0)
                 for i, (label, run) in enumerate(TRAINED)]
        out.append(jl_table(runs, f"main-multi-{model}", f"{model}, trained on SOOK-Real; files with several "
                            "outputs. Joint and leak effect in %, mean over seeds", MULTI, rows))
        out.append(jl_table(runs, f"main-single-{model}", f"{model}, trained on SOOK-Real; single-output files",
                            SINGLE, rows))
    return out


def prompt_table(runs):
    rows = []
    for model, name in API:
        rows += [(f"{model}: {p}", ["api-lm"], [name + suffix], None, i == 0) for i, (p, suffix) in enumerate(PROMPTS)]
    rows += [(f"Qwen3-8B: {p}", ["lm-Qwen3-8B", "lm-Qwen3-8B-real-v3"], ["base" + suffix], None, i == 0)
             for i, (p, suffix) in enumerate(PROMPTS)]
    return [jl_table(runs, "prompt", "Untrained models under prompting; API models on 150 families per set",
                     (("ms-test", None), ("rj-test", None), ("rc-test", None)), rows)]


def twins(folder, split):
    """Share of role twin pairs (one file, the cutoff naming either date) with both leak-cell answers right."""
    path = folder / split / "predictions.jsonl"
    if not path.exists():
        return None
    pred = {r["id"]: outputs_of(r.get("prediction")) for r in B.read(path)}
    pairs = {}
    for i, c in R.load_inputs(split, ROOT / "data/processed/real").items():
        if c["variant"] == "C11" and i in pred:
            pairs.setdefault(c["meta"]["twin"], []).append(pred[i] == R.golds(c))
    done = [all(v) for v in pairs.values() if len(v) == 2]
    return sum(done) / len(done) if done else None


def probe_tables(runs, model_dir="lm-Qwen3-8B-real-v3"):
    methods = (("SFT (CAD)", "cad+"), ("Ours: list", "view-cut-bal"), ("Ours: rule", "view-rule"))
    moved = Table("probes-moved", "Joint (%) on the test set and under each probe; seed 777",
                  [("", ["test", "stay", "cross", "shift in", "shift out"])])
    for kind in ("rs", "rt", "ms", "mt"):
        for i, (label, run) in enumerate(methods):
            names = [f"{run}-s777"]
            cells = [cell(runs, runs.find([model_dir], names, f"{kind}-test"), f"{kind}-test", "joint")]
            cells += [cell(runs, runs.find([model_dir], names, f"{kind}-{p}"), f"{kind}-{p}", "joint")
                      for p in ("stay", "cross", "shiftin", "shiftout")]
            moved.add(f"{NAMES[f'{kind}-test']}: {label}", cells, i == 0)
    role = Table("probes-role-long", "Role twins (the cutoff names promulgation or effect) and long files",
                 [("Role", ["joint", "twins", "leak (effect)", "apply (promulg.)"]),
                  ("Long, joint", ["4 art.", "10 art.", "20 art."]), ("Long", ["leak"])])
    base = [("Base model", ["base"]), ("Base, list prompt", ["base-view"]), ("Base, rule prompt", ["base-view-rule"])]
    for i, (label, names) in enumerate(base + [(lab, [f"{run}-s777"]) for lab, run in methods]):
        rr, rl = runs.find([model_dir], names, "rr-test"), runs.find([model_dir], names, "rl-test")
        tw = twins(rr[0], "rr-test") if rr else None
        cells = [cell(runs, rr, "rr-test", "joint"), pct(tw), cell(runs, rr, "rr-test", "leak", "basis_effective"),
                 cell(runs, rr, "rr-test", "apply", "basis_promulgated")]
        cells += [cell(runs, rl, "rl-test", "joint", f"long_{n}") for n in (4, 10, 20)] + [cell(runs, rl, "rl-test", "leak")]
        role.add(label, cells, i == len(base))
    return [moved, role]


def scope_table(runs, model_dir="lm-Qwen3-8B-real-v3"):
    t = Table("scope", "The scope step: exact excluded set, joint and leak effect (%)",
              [(NAMES[s], ["scope", "joint", "leak"]) for s in ("rj-test", "rk-test", "ms-test", "rc-test")])
    scorers = sorted(p.name for p in (runs.root / model_dir / "eval-real-v3").glob("view-cut-bal-s777-view-file-*"))
    rows = [("LM lists the late records", ["view-cut-bal-s777"]), ("LM states the rule", ["view-rule-s777"])]
    rows += [(f"Embedding scorer ({n.split('view-file-')[1]})", [n]) for n in scorers]
    rows += [("Oracle scope", ["view-cut-bal-s777-view-oracle"])]
    for label, names in rows:
        cells = []
        for s in ("rj-test", "rk-test", "ms-test", "rc-test"):
            f = runs.find([model_dir], names, s)
            cells += [pct(runs.value(f, s, "scope")) if f else "-", cell(runs, f, s, "joint"), cell(runs, f, s, "leak")]
        t.add(label, cells)
    return [t]


def curve_table(runs):
    t = Table("curve", "Training families per kind (seed 777): joint and leak effect (%)",
              [(NAMES[s], ["joint", "leak"]) for s in ("ms-test", "rj-test", "rk-test")] + [("Role", ["twins"])])
    for i, (n, d) in enumerate((("50", "lm-Qwen3-8B-real-v3-f50"), ("200", "lm-Qwen3-8B-real-v3-f200"),
                                ("800", "lm-Qwen3-8B-real-v3-f800"), ("all", "lm-Qwen3-8B-real-v3"))):
        for j, (label, run) in enumerate((("SFT", "cad+"), ("list", "view-cut-bal"), ("rule", "view-rule"))):
            names = [f"{run}-s777"]
            cells = []
            for s in ("ms-test", "rj-test", "rk-test"):
                f = runs.find([d], names, s)
                cells += [cell(runs, f, s, "joint"), cell(runs, f, s, "leak")]
            rr = runs.find([d], names, "rr-test")
            cells.append(pct(twins(rr[0], "rr-test")) if rr else "-")
            t.add(f"{n}: {label}", cells, j == 0 and i > 0)
    return [t]


def dllm_table(runs):
    t = Table("dllm", "LLaDA-8B-Instruct, untrained and under JustGRPO (docs/53; not reported by default)",
              [(NAMES[s], ["joint", "leak"]) for s in ("rt-test", "mt-test")])
    d = "dllm-LLaDA-8B-Instruct"
    rows = [(f"Untrained: {m}", [f"base-{m}"]) for m in ("answer", "view", "view-rule", "view-oracle")]
    rows += [("JustGRPO, answer directly", ["justgrpo-ans-s777"]), ("JustGRPO, scope as rule", ["justgrpo-view-s777"])]
    for label, names in rows:
        cells = []
        for s in ("rt-test", "mt-test"):
            f = [runs.root / d / "eval" / n for n in names if (runs.root / d / "eval" / n / s / "metrics.json").exists()]
            cells += [cell(runs, f, s, "joint"), cell(runs, f, s, "leak")]
        t.add(label, cells)
    return [t]


BUILDERS = {"prompt": prompt_table, "main": main_tables, "probes": probe_tables, "scope": scope_table,
            "curve": curve_table, "dllm": dllm_table}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--runs", type=Path, default=ROOT / "experiments/runs")
    p.add_argument("--tables", nargs="*", default=list(BUILDERS), choices=list(BUILDERS))
    p.add_argument("--ci", action="store_true", help="bootstrap intervals and † marks (slower)")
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
