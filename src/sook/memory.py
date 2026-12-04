"""The public read interface exposes only records observed by the query cutoff."""


class MemoryBank:
    def __init__(self):
        self.records = {}

    def observe(self, record):
        prev = self.records.get(record.memory_id)
        if prev is not None and prev != record:
            raise ValueError(f"conflicting reuse of memory ID {record.memory_id}")
        self.records[record.memory_id] = record

    def snapshot(self, known_at):
        return tuple(r for r in self.records.values() if r.recorded_at <= known_at)


class LatestOnlyBank(MemoryBank):
    """The destructive comparison keeps one last-arriving record per key/scope."""
    def __init__(self):
        super().__init__()
        self.latest = {}

    def observe(self, record):
        key = record.subject, record.relation, record.condition
        previous = self.latest.get(key)
        if previous is not None:
            self.records.pop(previous, None)
        super().observe(record)
        self.latest[key] = record.memory_id
