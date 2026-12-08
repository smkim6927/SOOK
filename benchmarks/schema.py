"""JSONL contract. Dates are calendar days; validity uses [from, until).

Two time axes: valid time (`valid_from`, `valid_until`) and record time (`recorded_at`, when
the system could first know the record). `status` "draft" marks a record that is kept but not
in force. `anchor` names an event whose record dates this one's start (`valid_from` is the
resolved day); until a record of that event is known, the start is unknown as known then.
Event records use relation `EVENT`, the event as subject and its day as `valid_from`.
"""
from dataclasses import asdict, dataclass
from datetime import date
import json
from pathlib import Path


EVENT = "event"


@dataclass(frozen=True)
class MemoryRecord:
    memory_id: str
    subject: str
    relation: str
    value: str
    text: str
    valid_from: date
    valid_until: date | None
    recorded_at: date
    supersedes: str | None
    source_id: str
    condition: str | None = None
    status: str | None = None
    anchor: str | None = None

    def applies(self, when):
        return self.valid_from <= when and (self.valid_until is None or when < self.valid_until)


@dataclass(frozen=True)
class Query:
    query_id: str
    text: str
    subject: str
    relation: str
    valid_at: date
    known_at: date
    condition: str | None = None


@dataclass(frozen=True)
class Probe:
    query: Query
    kind: str
    gold_id: str | None
    suppressed_ids: tuple[str, ...]
    switch_group: str | None = None
    bitemporal_pair: str | None = None
    reactivation: bool = False
    valid_time_pair: str | None = None
    contrast: str | None = None  # the same probe in the matched other world of a family


@dataclass(frozen=True)
class Episode:
    episode_id: str
    family_id: str
    split: str
    source: str
    records: tuple[MemoryRecord, ...]
    probes: tuple[Probe, ...]

    def to_json(self):
        return json.dumps(asdict(self), default=date.isoformat, ensure_ascii=False)

    @classmethod
    def from_json(cls, line):
        data = json.loads(line)
        records = []
        for row in data.pop("records"):
            for key in ("valid_from", "valid_until", "recorded_at"):
                if row[key] is not None:
                    row[key] = date.fromisoformat(row[key])
            records.append(MemoryRecord(**row))
        probes = []
        for row in data.pop("probes"):
            query = row.pop("query")
            for key in ("valid_at", "known_at"):
                query[key] = date.fromisoformat(query[key])
            row["suppressed_ids"] = tuple(row["suppressed_ids"])
            probes.append(Probe(Query(**query), **row))
        return cls(**data, records=tuple(records), probes=tuple(probes))


def read_episodes(path):
    with Path(path).open(encoding="utf-8") as src:
        for number, line in enumerate(src, 1):
            if line.strip():
                try:
                    yield Episode.from_json(line)
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"{path}:{number}: invalid episode: {exc}") from exc


def write_episodes(path, episodes):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as out:
        for episode in episodes:
            out.write(episode.to_json() + "\n")
