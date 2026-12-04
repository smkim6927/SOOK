"""Observable keys, scope and lexical relevance used by the starter selectors."""
from functools import lru_cache
import re


@lru_cache(maxsize=16384)
def terms(text):
    return frozenset(re.findall(r"\w+", text.casefold()))


def matches(record, query):
    return (record.subject, record.relation) == (query.subject, query.relation)


def in_scope(record, query):
    return record.condition is None or record.condition == query.condition


def relevance(record, query):
    query_terms = terms(query.text)
    record_terms = terms(record.text)
    similarity = len(query_terms & record_terms) / max(1, len(query_terms | record_terms))
    return (int(record.subject == query.subject) + int(record.relation == query.relation) + similarity) / 3
