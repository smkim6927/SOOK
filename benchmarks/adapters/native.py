"""A native QA index references the pinned source row instead of duplicating contexts."""
from dataclasses import dataclass
import json


@dataclass(frozen=True)
class NativeQA:
    key: str
    kind: str
    question: str
    answer: object
    # MemConflict queries may see only this prefix of the native session chain.
    context_count: int | None = None


def source_rows(path):
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as src:
            yield from (json.loads(line) for line in src if line.strip())
    elif path.suffix == ".json":
        import ijson
        with path.open("rb") as src:
            yield from ijson.items(src, "item", use_float=True)
    elif path.suffix == ".parquet":
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(path).iter_batches(batch_size=4):
            yield from batch.to_pylist()
    else:
        raise ValueError(f"Unsupported input {path}")
