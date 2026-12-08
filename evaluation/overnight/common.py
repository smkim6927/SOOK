"""Private run files. An interrupted or incompatible run can never modify its input archive."""

import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

from benchmarks import qa
from evaluation import bench_qa

MODEL = "Qwen/Qwen3-8B"
REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
SEED = 911
COUNTS = {"atoke": 930, "memconflict": 450, "longmemeval": 120, "memoryagentbench": 400, "minteval": 499}
METHODS = ("full", "rag", "rag_dense", "mem_latest", "mem_append", "mem_bitemporal")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as tmp:
        tmp.write(value)
    os.replace(tmp.name, path)


def save(path, data):
    atomic(path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def append(path, rows):
    with path.open("a", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def key(row):
    return row["family"], row["query"]


def indexed(rows, key_fn=key):
    index = {}
    for row in rows:
        k = key_fn(row)
        if k in index:
            raise ValueError(f"Duplicate key: {k}")
        index[k] = row
    return index


def checkpoint(path, expected, key_fn=key):
    if not path.exists():
        return {}
    # Only our locked output journal is repairable. Every committed record ends in a newline.
    with path.open("rb+") as stream:
        while True:
            pos = stream.tell()
            line = stream.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                stream.truncate(pos)
                break
    found = indexed(lines(path), key_fn)
    if not found.keys() <= expected:
        raise ValueError(f"Unexpected IDs in {path}")
    return found


@contextlib.contextmanager
def locked(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def separate(archive, out):
    a, b = archive.resolve(), out.resolve()
    if a == b or a in b.parents or b in a.parents:
        raise ValueError("Archive and output directories must be disjoint")


def manifest(directory, config):
    if (directory / "manifest.json").is_file():
        previous = read(directory / "manifest.json")
        # Permit documentation-only commits on resume. Preserve the SHA of the run.
        if "code_hash" in config and config["code_hash"] == previous.get("code_hash"):
            config = {**config, "repository_sha": previous["repository_sha"]}
    value = json.loads(json.dumps({**config, "configuration_hash": digest(config)}))
    path = directory / "manifest.json"
    if path.exists() and read(path) != value:
        raise ValueError(f"Configuration changed at {path}; choose a new output")
    save(path, value)
    return value


def archive_cases(archive, dataset):
    root = archive / dataset
    old = read(root / "config.json")
    if (old["dataset"], old["model"], old["commit"], old["seed"]) != (dataset, MODEL, REVISION, SEED):
        raise ValueError("Archive dataset, model revision or seed mismatch")
    spec = read(qa.ROOT / "configs/sources.lock.json")
    data = spec["datasets"][dataset]
    hashes = {p["name"]: p["sha256"] for p in data["files"]}
    for path in qa.files(dataset):
        if file_hash(path) != hashes[path.name]:
            raise ValueError(f"Source digest mismatch for {path}")
    args = bench_qa.parse(["answer", "--dataset", dataset, "--output", "."])
    if old["sampling"] != bench_qa.DEFAULTS[dataset]:
        raise ValueError("Sampling differs from the archived protocol")
    cases = bench_qa.select_cases(dataset, args)
    questions = indexed(
        (
            {
                "family": c.case_id,
                "query": q.qid,
                "question": q.text,
                "kind": q.kind,
                "gold": list(q.answers),
                "date": q.date,
            }
            for c in cases
            for q in c.questions
        )
    )
    if len(questions) != COUNTS[dataset] or len(cases) != old["cases"] or len(questions) != old["questions"]:
        raise ValueError("Source sample differs from archive dimensions")
    paths = [
        *Path(__file__).parent.glob("*.py"),
        qa.ROOT / "benchmarks/qa.py",
        qa.ROOT / "evaluation/bench_qa.py",
        qa.ROOT / "benchmarks/adapters/native.py",
        qa.ROOT / "baselines/memory_qa.py",
        qa.ROOT / "src/sook/llm.py",
    ]
    code_hash = digest({str(p.relative_to(qa.ROOT)): file_hash(p) for p in paths})
    source = {
        "code_hash": code_hash,
        "dataset_revision": data.get("revision") or spec["repos"][data["repo"]]["revision"],
        "source_files": {p.name: hashes[p.name] for p in qa.files(dataset)},
        "archive_config_sha256": file_hash(root / "config.json"),
        "repository_sha": subprocess.check_output(["git", "-C", qa.ROOT, "rev-parse", "HEAD"], text=True).strip(),
        "seed": SEED,
        "model": MODEL,
        "model_revision": REVISION,
        "question_id_hash": digest(sorted(questions)),
    }
    return cases, questions, source, old


def archived_rows(root, dataset, method, questions):
    path = root / dataset / method / "predictions.jsonl"
    rows = indexed(lines(path))
    if rows.keys() != questions.keys():
        raise ValueError(f"Archived IDs differ from the sampled questions in {path}")
    for k, row in rows.items():
        if (
            row["dataset"] != dataset
            or row["method"] != method
            or any(row[f] != v for f, v in questions[k].items())
        ):
            raise ValueError(f"Archived question or label mismatch at {k}")
        if type(row.get("judge")) is not bool:
            raise ValueError(f"Missing original judgment at {k}")
    return rows
