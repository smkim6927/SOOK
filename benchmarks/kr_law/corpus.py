"""Per-article version timelines from the legalize-kr Git history.

legalize-kr stores one Markdown file per statute file (kr/<법령명>/법률.md, 시행령.md, ...)
and one commit per promulgation.  Each snapshot is cumulative in promulgation order: it
contains every amendment promulgated so far, including amendments that are not yet in force.
Diffing consecutive snapshots therefore isolates the articles each amendment changed.

Effective dates come from the frontmatter 시행일자 and from the 부칙 block of the version
(the block whose 공포번호 and date match the frontmatter).  Article-specific exceptions in
the 부칙 are parsed with explicit patterns.  When an exception cannot be resolved, the
affected article version keeps an *interval* of possible effective dates [lo, hi] (hi=None
means unbounded) instead of a guessed date; `governing_version` abstains on dates that the
interval leaves undecided.
"""
from __future__ import annotations

import calendar
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date, timedelta
import hashlib
import re
import subprocess

# --------------------------------------------------------------------------- git access


def _git(repo, *args, data=None):
    proc = subprocess.run(["git", "-C", str(repo), *args], input=data, capture_output=True, check=True)
    return proc.stdout


@dataclass(frozen=True)
class Commit:
    sha: str
    commit_date: str
    subject: str
    path: str
    blob: str


def file_histories(repo, pathspecs):
    """Return {path: [Commit, ...]} oldest first for every file under the pathspecs."""
    out = _git(repo, "-c", "core.quotepath=off", "log", "--raw", "--no-abbrev", "--no-renames",
               "--date=short", "--format=C|%H|%ad|%s", "--", *pathspecs).decode("utf-8")
    histories = defaultdict(list)
    current = None
    for line in out.splitlines():
        if line.startswith("C|"):
            current = line.split("|", 3)
        elif line.startswith(":"):
            meta, path = line.split("\t", 1)
            fields = meta.split()
            if not path.endswith(".md") or fields[4] == "D":
                continue
            histories[path].append(Commit(current[1], current[2], current[3], path, fields[3]))
    return {path: commits[::-1] for path, commits in histories.items()}


def prefetch_blobs(repo, oids):
    """Fetch missing blobs of a partial clone in one request; a no-op for full clones."""
    try:
        promisor = _git(repo, "config", "--get", "remote.origin.promisor").decode().strip()
    except subprocess.CalledProcessError:
        return 0
    if promisor != "true":
        return 0
    listing = _git(repo, "cat-file", "--batch-all-objects", "--batch-check=%(objectname) %(objecttype)")
    present = {line.split()[0] for line in listing.decode().splitlines() if line.endswith(" blob")}
    missing = sorted(set(oids) - present)
    if missing:
        _git(repo, "-c", "fetch.negotiationAlgorithm=noop", "fetch", "origin", "--no-tags",
             "--no-write-fetch-head", "--recurse-submodules=no", "--filter=blob:none", "--stdin",
             data=("\n".join(missing) + "\n").encode())
    return len(missing)


def read_blobs(repo, oids):
    oids = list(dict.fromkeys(oids))
    out = _git(repo, "cat-file", "--batch", data=("\n".join(oids) + "\n").encode())
    blobs, pos = {}, 0
    for oid in oids:
        end = out.index(b"\n", pos)
        header = out[pos:end].split()
        if header[1] == b"missing":
            raise KeyError(f"blob {oid} is missing")
        size = int(header[2])
        blobs[oid] = out[end + 1:end + 1 + size].decode("utf-8")
        pos = end + 1 + size + 1
    return blobs


# --------------------------------------------------------------------------- frontmatter


def _scalar(value):
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == "'":
        return value[1:-1].replace("''", "'")
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return value[1:-1]
    return value


def parse_frontmatter(text):
    """Parse the flat YAML frontmatter written by legalize-kr (scalars and scalar lists)."""
    if not text.startswith("---\n"):
        raise ValueError("missing frontmatter")
    end = text.index("\n---\n", 4)
    meta, key = {}, None
    for line in text[4:end].split("\n"):
        if line.startswith("- ") and key is not None and isinstance(meta.get(key), list):
            meta[key].append(_scalar(line[2:]))
        elif line and not line[0].isspace() and ":" in line:
            key, value = line.split(":", 1)
            meta[key] = [] if value.strip() == "" else _scalar(value)
        # nested structures (첨부파일 entries) are not needed and are skipped
    return meta, text[end + 5:]


def parse_day(value):
    return date.fromisoformat(value) if value else None


# --------------------------------------------------------------------------- articles

ARTICLE_HEAD = re.compile(r"^#{5}\s*제(\d+)조(?:의(\d+))?\s*(?:\((.*)\))?\s*$", re.M)
STRUCTURE_HEAD = re.compile(r"^#{1,4}\s.*$", re.M)
ANGLE_NOTE = re.compile(r"<\s*(?:(?:일부)?(?:개정|신설|삭제|전문개정|본조신설|제목개정|타법개정)\s*)?[\d.ㆍ,\s]+>")
SQUARE_NOTE = re.compile(r"\[(?:본조신설|전문개정|제목개정|본조제목개정|종전|시행일|적용)[^\]]*\]"
                         r"|\[[^\]\n]*(?:에서|으로|로)\s*이동[^\]\n]*\]")
IMG_TAG = re.compile(r"</?img[^>]*>")
CIRCLED = "①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳㉑㉒㉓㉔㉕㉖㉗㉘㉙㉚㉛㉜㉝㉞㉟㊱㊲㊳㊴㊵㊶㊷㊸㊹㊺㊻㊼㊽㊾㊿"
HANG_LINE = re.compile(r"^\s*(?:\*\*)?([" + CIRCLED + r"])(?:\*\*)?(?:\s|$)")
HO_LINE = re.compile(r"^\s*(\d+)(?:의(\d+))?\\?\.\s")


@dataclass
class Article:
    number: str          # e.g. 제9조의2
    title: str
    raw: str             # Markdown body of the article (without its heading)


def article_number(main, branch=None):
    return f"제{int(main)}조" + (f"의{int(branch)}" if branch else "")


def article_sort_key(number):
    m = re.fullmatch(r"제(\d+)조(?:의(\d+))?", number)
    return (int(m.group(1)), int(m.group(2) or 0))


def split_body(body):
    """Split a statute body into {number: Article} and the 부칙 text."""
    cut = body.find("\n## 부칙")
    main, buchik = (body, "") if cut < 0 else (body[:cut], body[cut + len("\n## 부칙"):])
    heads = list(ARTICLE_HEAD.finditer(main))
    articles = {}
    for i, head in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(main)
        raw = STRUCTURE_HEAD.sub("", main[head.end():end])
        number = article_number(head.group(1), head.group(2))
        if number == "제0조":
            continue
        # A duplicated heading would be a source error; keep the first occurrence.
        articles.setdefault(number, Article(number, (head.group(3) or "").strip(), raw))
    return articles, buchik


def display_text(raw):
    """Readable article text: Markdown emphasis and escapes removed, annotations kept."""
    text = raw.replace("**", "").replace("\\.", ".")
    lines = [line.rstrip() for line in text.split("\n")]
    text = "\n".join(lines).strip()
    return re.sub(r"\n{3,}", "\n\n", text)


def strip_notes(text):
    return SQUARE_NOTE.sub("", ANGLE_NOTE.sub("", IMG_TAG.sub("", text)))


def normalize(text):
    """Canonical form used to decide whether an article changed (annotations ignored)."""
    return re.sub(r"\s+", " ", strip_notes(display_text(text))).strip()


def article_signature(article):
    if article is None:
        return None
    return normalize(strip_notes(article.title)) + "|" + normalize(article.raw)


def is_deleted(article):
    return re.fullmatch(r"삭제\.?", normalize(article.raw)) is not None


def split_units(raw):
    """Split an article into {(항, 호): normalized text}; 항 0 is text before any ①."""
    units, hang, ho = defaultdict(list), 0, None
    for line in raw.split("\n"):
        m = HANG_LINE.match(line)
        if m:
            hang, ho = CIRCLED.index(m.group(1)) + 1, None
        else:
            m = HO_LINE.match(line)
            if m:
                ho = m.group(1) + (f"의{m.group(2)}" if m.group(2) else "")
        units[(hang, ho)].append(line)
    return {key: normalize("\n".join(lines)) for key, lines in units.items()}


def changed_units(old, new):
    a = split_units(old.raw) if old else {}
    b = split_units(new.raw) if new else {}
    return {key for key in set(a) | set(b) if a.get(key, "") != b.get(key, "")}


# --------------------------------------------------------------------------- dates


def add_months(day, months):
    """Calendar month addition; a missing day (e.g. 2월 30일) is clamped to the month end."""
    y, m = divmod(day.month - 1 + months, 12)
    year, month = day.year + y, m + 1
    return date(year, month, min(day.day, calendar.monthrange(year, month)[1]))


def elapsed_day(promulgated, n, unit):
    """First day after "공포 후 N{일|개월|년}이 경과한 날".

    The period excludes the promulgation day (초일 불산입, 민법 제157조, 행정기본법 제7조),
    so it starts the next day; a month/year period ends the day before the corresponding
    day (민법 제160조, end of month when that day does not exist), and holidays do not
    move the end (행정기본법 제7조제3호).  The provision takes effect the day after.
    E.g. 2024-01-02 + 6개월 -> 2024-07-03.
    """
    start = promulgated + timedelta(days=1)
    if unit == "일":
        return start + timedelta(days=n)
    months = n * 12 if unit == "년" else n
    target_month = add_months(date(start.year, start.month, 1), months)
    last = calendar.monthrange(target_month.year, target_month.month)[1]
    if start.day > last:            # corresponding day missing: period ends on the month end
        return date(target_month.year, target_month.month, last) + timedelta(days=1)
    return date(target_month.year, target_month.month, start.day)


DATE_EXPR = re.compile(
    r"(?P<prom>공포(?:한\s*날|일))"
    r"|공포\s*(?:후|한\s*날부터|일부터)\s*(?:(?P<yy>\d+)\s*년\s*)?(?P<n>\d+)\s*(?P<unit>개월|월|년|일)(?:이|을|가)?\s*(?:경과한|지난)\s*날"
    r"|(?P<dangi>단기\s*)?(?P<y>\d{4})\s*년\s*(?P<m>\d{1,2})\s*월\s*(?P<d>\d{1,2})\s*일"
    r"|(?P<y2>\d{4})\.\s*(?P<m2>\d{1,2})\.\s*(?P<d2>\d{1,2})\.?")


def parse_date_expr(expr, promulgated):
    """Resolve a date expression of a 부칙 clause; None if it is not one of the known forms."""
    m = DATE_EXPR.fullmatch(expr.strip())
    if not m:
        return None
    if m.group("prom"):
        return promulgated
    if m.group("n"):
        unit = "개월" if m.group("unit") == "월" else m.group("unit")
        if m.group("yy"):
            if unit != "개월":
                return None
            return elapsed_day(promulgated, 12 * int(m.group("yy")) + int(m.group("n")), "개월")
        return elapsed_day(promulgated, int(m.group("n")), unit)
    if m.group("y"):
        year = int(m.group("y")) - (2333 if m.group("dangi") else 0)
        return date(year, int(m.group("m")), int(m.group("d")))
    return date(int(m.group("y2")), int(m.group("m2")), int(m.group("d2")))


# --------------------------------------------------------------------------- 부칙 blocks

BLOCK_HEAD = re.compile(r"^부칙\s*(?:\((?P<name>.*)\))?\s*<(?P<pre>[^<>]*?)제\s*(?P<num>\d+)\s*호\s*,\s*"
                        r"(?P<y>\d{4})\.\s*(?P<m>\d{1,2})\.\s*(?P<d>\d{1,2})\.?\s*>\s*$", re.M)


@dataclass
class Block:
    name: str
    number: int
    day: date
    text: str


def buchik_blocks(text):
    heads = list(BLOCK_HEAD.finditer(text))
    blocks = []
    for i, head in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        try:
            day = date(int(head.group("y")), int(head.group("m")), int(head.group("d")))
        except ValueError:
            continue
        blocks.append(Block((head.group("name") or "").strip(), int(head.group("num")), day,
                            text[head.end():end]))
    return blocks


def find_block(blocks, number, day):
    matches = [b for b in blocks if b.number == number and b.day == day]
    return matches[-1] if matches else None


def _compact(name):
    return re.sub(r"[\sㆍ·]", "", name)


SUBJECT = r"(?:이\s*법률?|이\s*영|이\s*규칙|이\s*령|본\s*법|본\s*령|본\s*규칙)"
MAIN_CLAUSE = re.compile(SUBJECT + r"\s*[은는]\s*(?P<expr>[^.]*?)\s*(?:부터|로부터)\s*(?:이를\s*)?"
                         r"시행(?P<tail>한다|하되|하고|하며)\s*[.,]?")
PROVISION_START = re.compile(r"^(?:제1조\s*\(\s*시행일[^)]*\)|[①1]\s*\(\s*시행일[^)]*\)|①)?\s*")
NEW_PROVISION = re.compile(r"^(?:제\d+조(?:의\d+)?\s*\(|[" + CIRCLED + r"]\s*\(|\d+\s*\(|부칙\s)")
LIST_ITEM = re.compile(r"^(\d+)\.\s*(.*)$", re.S)
PENDING_PROVISO = re.compile(r"시행(?:일이|일이\s*)?\s*도래하지\s*(?:아니한|않은)")
OMITTED = re.compile(r"생략")
CLAUSE_END = re.compile(r"(?:부터|로부터)\s*(?:각각\s*)?시행(?:한다|하고|하며|하되)\s*[.,]?|(?:부터|로부터)\s*$")
EXPR_AT_END = re.compile(
    r"(?P<expr>공포(?:한\s*날|일)|공포\s*(?:후|한\s*날부터|일부터)\s*(?:\d+\s*년\s*)?\d+\s*(?:개월|월|년|일)(?:이|을|가)?\s*(?:경과한|지난)\s*날"
    r"|(?:단기\s*)?\d{4}\s*년\s*\d{1,2}\s*월\s*\d{1,2}\s*일|\d{4}\.\s*\d{1,2}\.\s*\d{1,2}\.?"
    r"|(?:해당\s*)?(?:각\s*)?호(?:에서|의)\s*(?:정하는|정한|구분에\s*따른)\s*날|각\s*호의\s*구분에\s*따른\s*날)\s*$")
LIST_EXPR = re.compile(r"호(?:에서|의)\s*(?:정하는|정한|구분에\s*따른)\s*날")


@dataclass
class Target:
    kind: str                    # article | unit | buchik | attachment
    article: str | None = None
    hang: int | None = None      # 항 number (0 = article without 항)
    ho: str | None = None        # 호 key such as "3" or "3의2"
    part: str | None = None      # None (whole unit), "intro" (각 호 외의 부분) or "fine"


@dataclass
class Clause:
    raw: str
    targets: list | None         # None: could not parse the target list
    day: date | None             # None: could not parse the date
    pending: bool = False        # "시행일이 도래하지 아니한 ... 개정한 부분은 각각 해당 ... 시행일부터"


@dataclass
class EffectiveSpec:
    block_found: bool = False
    own_block: bool = True
    provision: str = ""
    main_expr: str | None = None
    main_day: date | None = None
    clauses: list = field(default_factory=list)
    omitted: bool = False
    amend_ref: tuple | None = None   # (부칙 조, 부칙 항) that amends this statute (타법 blocks)


TOKEN_SPLIT = re.compile(r"\s*(?:,|ㆍ|·)\s*|\s+및\s+|(?<=[조항호목표])(?:와|과)\s+")


def _sub_part(rest):
    """Parse what follows 제N조 inside one target token."""
    m = re.fullmatch(r"(?:제(\d+)항)?(?:제(\d+)호(?:의(\d+))?)?\s*(.*)", rest.strip())
    hang = int(m.group(1)) if m.group(1) else None
    ho = (m.group(2) + (f"의{m.group(3)}" if m.group(3) else "")) if m.group(2) else None
    tail = m.group(4).strip()
    if not tail:
        part = None
    elif re.fullmatch(r"각\s*호\s*외의\s*부분", tail):
        part = "intro"
    else:
        part = "fine"
    return hang, ho, part


def parse_targets(text):
    """Parse a target list such as "제5조, 제7조제2항ㆍ제3항 및 제9조부터 제11조까지".

    Returns a list of Target, or None when any token is not understood.
    """
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s*(?:은|는)$", "", text).strip()
    text = re.sub(r"(?:의|에 관한)?\s*(?:개정\s*규정|개정사항|규정)\s*$", "", text).strip()
    if not text:
        return None
    # ranges "X부터 Y까지" / "X 내지 Y" become single tokens "X~Y"
    text = re.sub(r"(제[^,ㆍ·~]*?)\s*부터\s*(제[^,ㆍ·~]*?)\s*까지", r"\1~\2", text)
    text = re.sub(r"(제\S+)\s*내지\s*(제\S+)", r"\1~\2", text)
    targets, last_article, last_hang = [], None, None
    for token in [t for t in TOKEN_SPLIT.split(text) if t]:
        token = token.strip()
        if re.match(r"^(?:별표|별지|서식)", token):
            targets.append(Target("attachment"))
            continue
        m = re.fullmatch(r"부칙\s*제(\d+)조(?:제(\d+)항)?(?:\s*\S+)?", token)
        if m:
            targets.append(Target("buchik", article=m.group(1), hang=int(m.group(2)) if m.group(2) else None))
            continue
        m = re.fullmatch(r"부칙\s*제(\d+)항", token)
        if m:
            targets.append(Target("buchik", article=None, hang=int(m.group(1))))
            continue
        if "~" in token:
            a, b = token.split("~", 1)
            ma = re.fullmatch(r"부칙\s*제(\d+)조", a.strip())
            mb = re.fullmatch(r"제(\d+)조", b.strip())
            if ma and mb:
                targets.append(Target("buchik", article=f"{ma.group(1)}~{mb.group(1)}"))
                continue
            ma = re.fullmatch(r"제(\d+)조(?:의(\d+))?", a.strip())
            mb = re.fullmatch(r"제(\d+)조(?:의(\d+))?", b.strip())
            if ma and mb:
                targets.append(Target("range", article=f"{article_number(ma.group(1), ma.group(2))}~"
                                      f"{article_number(mb.group(1), mb.group(2))}"))
                last_article, last_hang = None, None
                continue
            ma = re.fullmatch(r"(?:제(\d+)조(?:의(\d+))?)?제(\d+)항", a.strip())
            mb = re.fullmatch(r"제(\d+)항", b.strip())
            if ma and mb:
                art = article_number(ma.group(1), ma.group(2)) if ma.group(1) else last_article
                if art is None:
                    return None
                for h in range(int(ma.group(3)), int(mb.group(1)) + 1):
                    targets.append(Target("unit", article=art, hang=h))
                last_article, last_hang = art, int(mb.group(1))
                continue
            return None
        m = re.fullmatch(r"제(\d+)조(?:의(\d+))?(.*)", token)
        if m:
            art = article_number(m.group(1), m.group(2))
            hang, ho, part = _sub_part(m.group(3))
            if hang is None and ho is None and part is None:
                targets.append(Target("article", article=art))
            else:
                targets.append(Target("unit", article=art, hang=hang, ho=ho, part=part))
            last_article, last_hang = art, hang
            continue
        m = re.fullmatch(r"(?:같은\s*조\s*)?(제\d+항.*)", token)
        if m and last_article:
            hang, ho, part = _sub_part(m.group(1))
            targets.append(Target("unit", article=last_article, hang=hang, ho=ho, part=part))
            last_hang = hang
            continue
        if re.fullmatch(r"[가-하]목", token) and last_article:
            targets.append(Target("unit", article=last_article, hang=last_hang, part="fine"))
            continue
        m = re.fullmatch(r"(?:같은\s*항\s*)?(제\d+호.*)", token)
        if m and last_article:
            _, ho, part = _sub_part(m.group(1))
            targets.append(Target("unit", article=last_article, hang=last_hang, ho=ho, part=part))
            continue
        return None
    return targets


def _provision_text(block_text):
    """Return the 시행일 provision: the first paragraph with a main clause plus its items."""
    paras = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", block_text)]
    paras = [p for p in paras if p]
    for i, para in enumerate(paras):
        if MAIN_CLAUSE.search(para) or ("시행" in para and re.search(SUBJECT, para)):
            parts = [para]
            for nxt in paras[i + 1:]:
                if NEW_PROVISION.match(nxt):
                    break
                if LIST_ITEM.match(nxt) or re.match(r"^[" + CIRCLED + r"]\s", nxt):
                    parts.append(nxt)
                    continue
                break
            return parts
    return []


def _amend_ref(block_text, title):
    """Locate the 부칙 provision (조, 항) that amends `title` inside a 타법 block.

    Returns None when the block contains no such provision (e.g. an omnibus decree whose
    amending articles are in its main body) and "multiple" when it is not unique.
    """
    want = re.compile(r"(?:^|[^가-힣])" + re.escape(_compact(title)) + r"(?:중)?(?:일부를)?다음과같이개정한다")
    current_article, found = None, None
    for para in [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", block_text)]:
        m = re.match(r"^제(\d+)조(?:의\d+)?\s*\(", para)
        if m:
            current_article = m.group(1)
        if want.search(_compact(para)):
            m = re.match(r"^(?:제\d+조(?:의\d+)?\s*\([^)]*\)\s*)?([" + CIRCLED + r"])", para)
            hang = CIRCLED.index(m.group(1)) + 1 if m else None
            if found is not None:
                return "multiple"
            found = (current_article, hang)
    return found


def parse_effective(block, promulgated, title):
    """Parse the 시행일 provision of a 부칙 block."""
    spec = EffectiveSpec()
    if block is None:
        return spec
    spec.block_found = True
    spec.own_block = block.name == "" or _compact(block.name) == _compact(title)
    if not spec.own_block:
        spec.amend_ref = _amend_ref(block.text, title)
    parts = _provision_text(block.text)
    if not parts:
        return spec
    first = PROVISION_START.sub("", parts[0], count=1)
    spec.provision = " ".join([first] + parts[1:])
    spec.omitted = bool(OMITTED.search(spec.provision))
    m = MAIN_CLAUSE.search(first)
    if not m:
        # Without a recognised main clause the frontmatter date is used; any sign of an
        # exception makes the version undecidable.
        if re.search(r"다만|단,|시행하되|각\s*호|생략", spec.provision):
            spec.clauses.append(Clause(spec.provision, None, None))
        return spec
    spec.main_expr = m.group("expr").strip()
    spec.main_day = parse_date_expr(spec.main_expr, promulgated)
    rest = first[m.end():].strip()
    if m.group("tail") == "하되":
        # "시행하되, ...부터 적용한다" is an application rule, not an effective-date exception
        if "시행" not in rest:
            rest = ""
    rest = re.sub(r"<\s*단서\s*생략\s*>", "", rest).strip()
    rest = re.sub(r"^(?:다만|단)\s*,?\s*", "", rest)
    items = parts[1:]
    _parse_clauses(rest, items, promulgated, spec)
    return spec


def _parse_clauses(rest, items, promulgated, spec):
    texts = []
    if rest:
        texts.append(rest)
    list_items = []
    for item in items:
        item = re.sub(r"^[" + CIRCLED + r"]\s*", "", item)
        m = LIST_ITEM.match(item)
        if m:
            list_items.append(m.group(2))
        else:
            texts.append(re.sub(r"^(?:다만|단)\s*,?\s*", "", item))
    list_day, list_targets_only = None, False
    for text in texts:
        pos = 0
        for end in CLAUSE_END.finditer(text):
            clause = text[pos:end.start()].strip(" ,")
            pos = end.end()
            if not clause:
                continue
            if PENDING_PROVISO.search(clause):
                spec.clauses.append(Clause(clause, [], None, pending=True))
                continue
            m = EXPR_AT_END.search(clause)
            if not m:
                spec.clauses.append(Clause(clause, parse_targets(re.split(r"(?:은|는)\s", clause)[0]), None))
                continue
            expr = m.group("expr")
            head = clause[:m.start()].strip()
            if re.fullmatch(r"(?:다음\s*)?각\s*호(?:의)?\s*(?:개정\s*규정|규정|사항)?\s*(?:은|는)?", head):
                if LIST_EXPR.search(expr):
                    list_day = "per-item"
                else:
                    list_day, list_targets_only = parse_date_expr(expr, promulgated), True
                    if list_day is None:
                        spec.clauses.append(Clause(clause, None, None))
                continue
            spec.clauses.append(Clause(clause, parse_targets(head), parse_date_expr(expr, promulgated)))
        leftover = text[pos:].strip(" .,")
        # trailing "...부터 적용한다" sentences are application rules, not effective dates
        leftover = re.sub(r"[^.]*적용한다\.?", "", leftover).strip(" .,")
        if leftover:
            spec.clauses.append(Clause(leftover, None, None))
    for item in list_items:
        if list_day == "per-item":
            m = re.match(r"^(.*?)\s*:\s*(.+?)\.?$", item)
            if not m:
                spec.clauses.append(Clause(item, None, None))
                continue
            spec.clauses.append(Clause(item, parse_targets(m.group(1)),
                                       parse_date_expr(re.sub(r"(?:부터)?$", "", m.group(2).strip()), promulgated)))
        elif list_targets_only and list_day is not None:
            spec.clauses.append(Clause(item, parse_targets(item.rstrip(". ")), list_day))
        else:
            spec.clauses.append(Clause(item, None, None))


# --------------------------------------------------------------------------- timelines


@dataclass
class FileVersion:
    version_id: str
    family: str
    kind: str
    path: str
    commit: str
    commit_date: str
    subject: str
    change_type: str
    title: str
    mst: str
    law_id: str
    law_type: str
    promulgated: date
    promulgation_no: str
    frontmatter_effective: date | None
    status: str
    ministries: list
    effective: date | None = None           # default (main clause) date used for this version
    main_clause: str | None = None
    main_day: date | None = None
    self_check: str = ""                    # match | mismatch | unparsed | no_block
    own_block: bool = True
    exceptions: list = field(default_factory=list)
    ambiguous_effective: bool = False
    ambiguity: list = field(default_factory=list)
    changed_articles: list = field(default_factory=list)
    out_of_order: bool = False              # promulgated while an earlier version was pending
    repeal: bool = False


@dataclass
class ArticleVersion:
    version_id: str
    article_key: str
    family: str
    kind: str
    number: str
    title: str
    status: str                 # in_force | deleted | absent
    text: str
    text_hash: str
    file_version: str
    commit: str
    promulgated: date
    change_type: str
    lo: date                    # earliest possible effective date
    hi: date | None             # latest possible effective date (None: unbounded)
    basis: str                  # how the date was decided
    effective_until: date | None = None

    @property
    def effective_from(self):
        return self.lo if self.lo == self.hi else None

    @property
    def ambiguous_effective(self):
        return self.lo != self.hi


def change_type(subject):
    m = re.search(r"\(([^()]*)\)\s*$", subject)
    return m.group(1) if m else ""


def _assign(spec, fv, article_no, old, new, pending, trust_omitted):
    """Decide the effective interval (lo, hi, basis) of one changed article."""
    default = fv.effective
    prom = fv.promulgated
    if not spec.block_found:
        return prom, None, "no_buchik_block"
    if spec.omitted and not (trust_omitted and fv.self_check == "match"):
        return prom, None, "proviso_omitted"
    if spec.main_day is None and spec.clauses:
        return prom, None, "main_clause_unparsed"
    if fv.self_check == "mismatch":
        return min(prom, default), None, "main_clause_mismatch"
    dates, units = [], []
    basis = "main_clause" if fv.self_check == "match" else "frontmatter"
    for clause in spec.clauses:
        if clause.pending:
            if pending.get(article_no):
                return default, max_or_none(pending[article_no]), "pending_amendment_proviso"
            continue
        if spec.own_block:
            if clause.targets is None:
                return prom, None, "exception_unparsed"
            hits = [t for t in clause.targets if _covers_article(t, article_no)]
            if hits and clause.day is None:
                return prom, None, "exception_date_unparsed"
            for t in hits:
                if t.kind in ("article", "range"):
                    dates.append(clause.day)
                else:
                    units.append((t, clause.day))
        else:
            relevant = _relevant_buchik(clause.targets, spec.amend_ref)
            if relevant is None:
                return prom, None, "foreign_exception_unresolved"
            if relevant:
                if clause.day is None:
                    return prom, None, "exception_date_unparsed"
                dates.append(clause.day)
    if dates or units:
        candidates = set(dates) | {d for _, d in units}
        if dates and not units and len(set(dates)) == 1:
            return dates[0], dates[0], "exception"
        if units and not dates:
            changed = changed_units(old, new)
            covered, covered_days, fine = set(), set(), False
            for unit in changed:
                for t, day in units:
                    if _covers_unit(t, unit):
                        covered.add(unit)
                        covered_days.add(day)
                        fine |= t.part == "fine"
            if not covered:
                return default, default, "exception_target_unchanged"
            if covered == changed and len(covered_days) == 1 and not fine:
                day = covered_days.pop()
                return day, day, "exception_subarticle"
        everything = candidates | {default}
        return min(everything), max(everything), "mixed_dates"
    return default, default, basis


def max_or_none(days):
    return None if any(d is None for d in days) else max(days)


def _covers_article(target, article_no):
    if target.kind in ("article", "unit"):
        return target.article == article_no
    if target.kind == "range":
        a, b = target.article.split("~")
        return article_sort_key(a) <= article_sort_key(article_no) <= article_sort_key(b)
    return False


def _covers_unit(target, unit):
    hang, ho = unit
    want_hang = target.hang if target.hang is not None else 0
    if hang != want_hang:
        return False
    if target.ho is not None:
        return ho == target.ho
    if target.part == "intro":
        return ho is None
    return True


def _relevant_buchik(targets, amend_ref):
    """Whether a clause of a 타법 block concerns this statute: True/False, or None if undecidable.

    제N조 targets name articles of the amending law; they are irrelevant when the block itself
    contains the provision amending this statute.  부칙 targets are relevant when they cover it.
    """
    if targets is None:
        return None
    targets = [t for t in targets if t.kind != "attachment"]
    if not targets:
        return False
    if amend_ref is None or amend_ref == "multiple":
        return None
    art, hang = amend_ref
    for t in targets:
        if t.kind != "buchik":
            continue
        if t.article is None:                       # old style "부칙 제N항"
            if art is None and hang == t.hang:
                return True
        elif "~" in t.article:
            lo, hi = map(int, t.article.split("~"))
            if art is not None and lo <= int(art) <= hi:
                return True
        elif t.article == art and (t.hang is None or t.hang == hang):
            return True
    return False


def build_file_timeline(family, kind, commits, blobs, trust_omitted=False):
    """Build FileVersion and ArticleVersion records for one statute file (oldest commit first)."""
    file_versions, article_versions = [], []
    timelines = defaultdict(list)            # article number -> [ArticleVersion]
    previous = {}                            # article number -> Article of the previous snapshot
    prev_title = None
    for commit in commits:
        meta, body = parse_frontmatter(blobs[commit.blob])
        prom = parse_day(meta.get("공포일자"))
        title = meta.get("제목", "")
        fv = FileVersion(
            version_id=f"{family}/{kind}@{meta.get('법령MST') or commit.sha[:12]}", family=family, kind=kind,
            path=commit.path, commit=commit.sha, commit_date=commit.commit_date, subject=commit.subject,
            change_type=change_type(commit.subject), title=title, mst=meta.get("법령MST", ""),
            law_id=meta.get("법령ID", ""), law_type=meta.get("법령구분", ""), promulgated=prom,
            promulgation_no=meta.get("공포번호", ""), frontmatter_effective=parse_day(meta.get("시행일자")),
            status=meta.get("상태", ""), ministries=meta.get("소관부처") or [])
        articles, buchik = split_body(body)
        fv.repeal = fv.change_type in ("타법폐지", "폐지") or (not articles and "폐지" in body)
        number = int(fv.promulgation_no) if fv.promulgation_no.isdigit() else None
        block = find_block(buchik_blocks(buchik), number, prom) if number is not None else None
        spec = parse_effective(block, prom, title or prev_title or "")
        fv.own_block = spec.own_block
        fv.main_clause = spec.main_expr
        fv.main_day = spec.main_day
        if not spec.block_found:
            fv.self_check = "no_block"
        elif spec.main_day is None:
            fv.self_check = "unparsed"
        else:
            fv.self_check = "match" if spec.main_day == fv.frontmatter_effective else "mismatch"
        fv.effective = spec.main_day if fv.self_check == "match" else fv.frontmatter_effective
        fv.exceptions = [{"text": c.raw, "date": c.day.isoformat() if c.day else None,
                          "targets_parsed": c.targets is not None, "pending_proviso": c.pending}
                         for c in spec.clauses]
        # article versions promulgated earlier whose effect may still be pending at this default date
        pending = defaultdict(list)
        for number_, versions in timelines.items():
            for av in versions:
                if fv.effective and (av.lo > fv.effective or (av.hi is not None and av.hi > fv.effective)):
                    pending[number_].append(av.hi)
        fv.out_of_order = any(v.effective and fv.effective and v.effective > fv.effective for v in file_versions)
        if fv.repeal:
            current = {}
        else:
            current = articles
        changed = []
        for no in sorted(set(previous) | set(current), key=article_sort_key):
            old, new = previous.get(no), current.get(no)
            if article_signature(old) == article_signature(new):
                continue
            if new is None and old is None:
                continue
            changed.append(no)
            lo, hi, basis = _assign(spec, fv, no, old, new, pending, trust_omitted)
            if lo != hi:
                fv.ambiguous_effective = True
                if basis not in fv.ambiguity:
                    fv.ambiguity.append(basis)
            if new is None:
                status, text, art_title = "absent", "", old.title
            else:
                status = "deleted" if is_deleted(new) else "in_force"
                text, art_title = display_text(new.raw), new.title
            av = ArticleVersion(
                version_id=f"{family}/{kind}:{no}@{fv.mst or commit.sha[:12]}",
                article_key=f"{family}/{kind}:{no}", family=family, kind=kind, number=no, title=art_title,
                status=status, text=text, text_hash=hashlib.sha256((article_signature(new) or "").encode()).hexdigest(),
                file_version=fv.version_id, commit=commit.sha, promulgated=prom, change_type=fv.change_type,
                lo=lo, hi=hi, basis=basis)
            timelines[no].append(av)
            article_versions.append(av)
        fv.changed_articles = changed
        file_versions.append(fv)
        previous = current
        prev_title = title or prev_title
    for versions in timelines.values():
        for a, b in zip(versions, versions[1:]):
            a.effective_until = b.effective_from
    return file_versions, article_versions


def governing_version(versions, day, observed=None):
    """Return (status, version) of the article version in force on `day`.

    `versions` are one article's versions in promulgation order.  With `observed`, only
    versions promulgated on or before that date are considered (what a reader at `observed`
    would know).  Because snapshots are cumulative, the in-force text is defined only when the
    versions already in force form a prefix of the promulgation order; otherwise (an earlier
    amendment still pending, or an undecided effective date) the answer is "ambiguous".
    status is one of in_force, deleted, absent, not_yet, ambiguous.
    """
    known = [v for v in versions if observed is None or v.promulgated <= observed]
    states = []
    for v in known:
        if v.hi is not None and v.hi <= day:
            states.append(True)
        elif v.lo > day:
            states.append(False)
        else:
            return "ambiguous", None
    k = 0
    while k < len(states) and states[k]:
        k += 1
    if any(states[k:]):
        return "ambiguous", None
    if k == 0:
        return "not_yet", None
    return known[k - 1].status, known[k - 1]


# --------------------------------------------------------------------------- corpus


@dataclass
class Corpus:
    file_versions: list
    article_versions: list
    timelines: dict              # article_key -> [ArticleVersion] in promulgation order
    history_complete: dict       # "family/kind" -> bool (first version is an enactment)
    titles: dict                 # family -> display title of the 법률 (latest)

    def files(self):
        return sorted({(v.family, v.kind) for v in self.file_versions})


def build_corpus(repo, families, trust_omitted=False, histories=None):
    """Build the corpus for statute directories `families` (e.g. ["행정기본법"])."""
    if histories is None:
        histories = file_histories(repo, [f"kr/{f}/" for f in families])
    oids = [c.blob for commits in histories.values() for c in commits]
    prefetch_blobs(repo, oids)
    blobs = read_blobs(repo, oids)
    file_versions, article_versions = [], []
    history_complete = {}
    for path in sorted(histories):
        family, name = path.split("/")[1], path.split("/")[2][:-3]
        if family not in families:
            continue
        fvs, avs = build_file_timeline(family, name, histories[path], blobs, trust_omitted)
        history_complete[f"{family}/{name}"] = bool(fvs) and fvs[0].change_type in ("제정", "폐지제정")
        file_versions += fvs
        article_versions += avs
    timelines = defaultdict(list)
    for av in article_versions:
        timelines[av.article_key].append(av)
    titles = {}
    for fv in file_versions:
        if fv.kind == "법률" or fv.family not in titles:
            titles[fv.family] = fv.title
    return Corpus(file_versions, article_versions, dict(timelines), history_complete, titles)


def corpus_stats(corpus):
    fvs, avs = corpus.file_versions, corpus.article_versions
    self_check = Counter(v.self_check for v in fvs)
    return {
        "files": len(corpus.files()),
        "file_versions": len(fvs),
        "change_types": dict(Counter(v.change_type for v in fvs)),
        "articles": len(corpus.timelines),
        "article_versions": len(avs),
        "article_version_status": dict(Counter(v.status for v in avs)),
        "article_version_basis": dict(Counter(v.basis for v in avs)),
        "ambiguous_article_versions": sum(v.ambiguous_effective for v in avs),
        "ambiguous_file_versions": sum(v.ambiguous_effective for v in fvs),
        "ambiguity_reasons_file_versions": dict(Counter(r for v in fvs for r in v.ambiguity)),
        "out_of_order_file_versions": sum(v.out_of_order for v in fvs),
        "foreign_amendments": sum(not v.own_block for v in fvs),
        "self_check": dict(self_check),
        "self_check_match_rate": round(self_check["match"] / max(1, sum(self_check.values())), 4),
        "commit_date_equals_promulgation": sum(v.commit_date == v.promulgated.isoformat() for v in fvs),
        "history_incomplete_files": sorted(k for k, ok in corpus.history_complete.items() if not ok),
    }
