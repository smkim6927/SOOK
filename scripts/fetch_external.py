"""Materialize immutable upstream checkouts and verified local dataset files."""
import argparse
import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
LOCK = json.loads((ROOT / "configs/sources.lock.json").read_text())
REPOS = ROOT / "external/repos"
RAW = ROOT / "data/raw"


def git(directory, *args):
    return subprocess.check_output(
        ["git", "-C", str(directory), *args], text=True,
        env={**os.environ, "GIT_LFS_SKIP_SMUDGE": "1", "GIT_TERMINAL_PROMPT": "0"},
    ).strip()


def checkout(name):
    spec = LOCK["repos"][name]
    dest = REPOS / name
    if dest.exists():
        if git(dest, "rev-parse", "HEAD") != spec["revision"]:
            raise ValueError(f"{dest} has a different commit. Move it aside to fetch the lock.")
    else:
        REPOS.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=REPOS) as tmp:
            stage = Path(tmp) / name
            stage.mkdir()
            git(stage, "init", "--quiet")
            git(stage, "remote", "add", "origin", spec["url"])
            git(stage, "fetch", "--quiet", "--depth=1", "origin", spec["revision"])
            git(stage, "checkout", "--quiet", "--detach", "FETCH_HEAD")
            stage.rename(dest)
    print(f"repo {name:16} {spec['revision'][:12]}", flush=True)


def verified(path, item):
    if not path.is_file() or path.stat().st_size != item["bytes"]:
        return False
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest() == item["sha256"]


def materialize(name, spec, item):
    dest = RAW / name / item["name"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    if verified(dest, item):
        return
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False, prefix=".download-") as tmp:
        stage = Path(tmp.name)
    try:
        if "repo" in spec:
            shutil.copyfile(REPOS / spec["repo"] / item["source"], stage)
        else:
            url = (f"https://huggingface.co/datasets/{spec['hf']}/resolve/"
                   f"{spec['revision']}/{item['source']}?download=true")
            for attempt in range(3):
                try:
                    request = Request(url, headers={"User-Agent": "SOOK-data-setup/1"})
                    with urlopen(request, timeout=90) as src, stage.open("wb") as out:
                        shutil.copyfileobj(src, out, length=1024 * 1024)
                    if not verified(stage, item):
                        raise OSError("incomplete download or SHA-256 mismatch")
                    break
                except (OSError, HTTPException) as exc:  # URLError is an OSError; a cut-off body is not
                    if attempt == 2:
                        raise OSError(f"Could not download {spec['hf']}/{item['source']}: {exc}") from exc
                    time.sleep(2 ** attempt)
        if not verified(stage, item):
            raise ValueError(f"Source does not match the lock for {dest.name}")
        os.replace(stage, dest)
    finally:
        stage.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=LOCK["datasets"],
                        default=list(LOCK["datasets"]), help="default: all six released datasets")
    parser.add_argument("--with-references", action="store_true",
                        help="also clone the evaluation, baseline and research code from the outline")
    args = parser.parse_args()
    needed = {LOCK["datasets"][n]["repo"] for n in args.datasets if "repo" in LOCK["datasets"][n]}
    if args.with_references:
        needed.update(LOCK["repos"])
    for name in sorted(needed):
        checkout(name)
    for name in args.datasets:
        spec = LOCK["datasets"][name]
        for item in spec["files"]:
            materialize(name, spec, item)
            print(f"verified {name}/{item['name']} ({item['bytes']:,} bytes)", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
