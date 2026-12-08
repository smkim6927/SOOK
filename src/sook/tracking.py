"""Shared terminal progress and opt-in W&B tracking for experiment entry points."""
from contextlib import contextmanager
import os
from pathlib import Path


@contextmanager
def tracking(name, output, config, **options):
    """A W&B run (None when tracking is off); `options` go to wandb.init (group, job_type, id, ...)."""
    mode = os.environ.get("WANDB_MODE")
    if mode is None:
        mode = "online" if os.getenv("WANDB_PROJECT") or os.getenv("WANDB_API_KEY") else "disabled"
    if mode == "disabled":
        yield None
        return
    try:
        import wandb
    except ImportError as exc:
        raise RuntimeError("Install tracking with: python -m pip install -e '.[tracking]'") from exc
    directory = Path(os.environ.get("WANDB_DIR", output))
    directory.mkdir(parents=True, exist_ok=True)
    with wandb.init(project=os.environ.get("WANDB_PROJECT", "SOOK"), mode=mode,
                    dir=str(directory), name=name, config=config, **options) as run:
        yield run


@contextmanager
def progress(total, description, unit):
    # The original CPU starter also runs directly from a checkout without dependencies.
    try:
        from tqdm import tqdm
    except ImportError:
        import sys
        print("Install tqdm for terminal progress: python -m pip install tqdm", file=sys.stderr)
        yield None
        return
    with tqdm(total=total, desc=description, unit=unit, dynamic_ncols=True) as bar:
        yield bar


def advance(bar, count=1, **values):
    if bar is not None:
        if values:
            bar.set_postfix(values, refresh=False)
        bar.update(count)


def reporting_interval(default=10):
    interval = int(os.environ.get("SOOK_LOG_EVERY", default))
    if interval < 1:
        raise ValueError("SOOK_LOG_EVERY must be positive")
    return interval


def log_scores(run, prefix, scores, **counters):
    if run is None:
        return
    values = dict(counters)
    for key, score in scores.items():
        if isinstance(score, dict):
            values[key + "_hits"] = score["hits"]
            values[key + "_n"] = score["n"]
            if score["n"]:
                values[key] = score["rate"]
        else:
            values[key] = score
    run.log({f"{prefix}/{key}": value for key, value in values.items()})
