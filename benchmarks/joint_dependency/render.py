"""Views of a SOOK-JTD case: the structured JSON view (`case["input"]`) and templated Korean and
English text in two phrasebooks that share no line template, date form, unit form or name of a
rule, fact or process event. `seen` is used for every split; `unseen` re-renders the test splits
to measure wording transfer. Release v2 adds `neutral`, a domain-independent phrasebook (abstract
event, attribute and rule names, ISO dates, plain numbers) with the clause operators any /
at least / none; the seen and unseen phrasebooks cannot express those operators. `parse` is a
strict reader of one language and phrasebook: every
line must match a template whose typed slots decode exactly (dates and numbers must re-render to
the same text). `readback` stops generation unless the text gives back the whole structured view.
"""
from datetime import date
import re

LANGS = ("ko", "en")
BOOKS = ("seen", "unseen")  # release v1; v2 uses "neutral"
LETTERS = "QKDTAMHRBNGSLEPCJFOI"  # a fixed scramble of A-T: letter order does not follow process order
NEUTRAL_EVENTS = {"ko": "사건 {}", "en": "event {}"}
MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September",
          "October", "November", "December")

EVENT_NAMES = {
    "ko": {"filed": "신청", "approved": "승인", "signed": "협약 체결", "executed": "집행", "violation": "위반행위",
           "settled": "정산", "adjudicated": "제재 처분", "inspected": "현장점검", "notified": "통지", "hearing": "청문",
           "amended": "변경 신청", "paid": "지급", "audited": "감사", "reported": "실적 보고", "objected": "이의 신청",
           "reviewed": "심사", "visited": "방문 상담", "registered": "사업자 등록", "renewed": "갱신", "suspended": "일시 중지"},
    "en": {"filed": "filing", "approved": "approval", "signed": "agreement signing", "executed": "disbursement",
           "violation": "violation", "settled": "settlement", "adjudicated": "sanction decision",
           "inspected": "site inspection", "notified": "notice", "hearing": "hearing", "amended": "amendment request",
           "paid": "payment", "audited": "audit", "reported": "performance report", "objected": "objection",
           "reviewed": "review", "visited": "consultation visit", "registered": "business registration",
           "renewed": "renewal", "suspended": "suspension"},
}
UNSEEN_EVENTS = {  # the process events are renamed in the unseen phrasebook
    "ko": {"filed": "접수", "approved": "선정", "signed": "약정", "executed": "교부", "violation": "부정 사용",
           "settled": "정산 완료", "adjudicated": "처분 결정"},
    "en": {"filed": "submission", "approved": "selection", "signed": "contract", "executed": "payout",
           "violation": "misuse", "settled": "closing", "adjudicated": "ruling"},
}
RULE_NAMES = {  # gate rules are named by their fact
    ("ko", "neutral"): {"score": "속성 P 조건", "staff": "속성 Q 조건", "years": "속성 S 조건", "rate": "배율",
                        "cap": "상한", "penalty": "공제율"},
    ("en", "neutral"): {"score": "condition on attribute P", "staff": "condition on attribute Q",
                        "years": "condition on attribute S", "rate": "multiplier", "cap": "upper bound",
                        "penalty": "deduction rate"},
    ("ko", "seen"): {"score": "평가점수 기준", "staff": "상시근로자 기준", "years": "업력 기준", "rate": "보조율",
                     "cap": "지원 한도", "penalty": "환수 비율"},
    ("ko", "unseen"): {"score": "심사 점수 하한", "staff": "고용 인원 하한", "years": "업력 하한", "rate": "지원 비율",
                       "cap": "지원 상한", "penalty": "환수율"},
    ("en", "seen"): {"score": "score threshold", "staff": "staff threshold", "years": "years-in-business threshold",
                     "rate": "subsidy rate", "cap": "support cap", "penalty": "clawback rate"},
    ("en", "unseen"): {"score": "minimum score", "staff": "minimum headcount", "years": "minimum business age",
                       "rate": "aid intensity", "cap": "aid ceiling", "penalty": "recovery rate"},
}
FACT_NAMES = {
    ("ko", "neutral"): {"score": "속성 P", "staff": "속성 Q", "years": "속성 S", "base": "기준량"},
    ("en", "neutral"): {"score": "attribute P", "staff": "attribute Q", "years": "attribute S", "base": "base quantity"},
    ("ko", "seen"): {"score": "평가점수", "staff": "상시근로자 수", "years": "업력", "base": "신청액"},
    ("ko", "unseen"): {"score": "심사 점수", "staff": "고용 인원", "years": "사업 연수", "base": "요청 금액"},
    ("en", "seen"): {"score": "evaluation score", "staff": "full-time staff", "years": "years in business",
                     "base": "requested amount"},
    ("en", "unseen"): {"score": "assessment score", "staff": "headcount", "years": "business age",
                       "base": "amount requested"},
}
UNITS = {  # money is stored in units of 10,000 KRW (shown as stored in ko/seen and the neutral books)
    ("ko", "neutral"): {"points": "{}", "staff": "{}", "years": "{}", "percent": "{}%", "money": "{:,} 단위"},
    ("en", "neutral"): {"points": "{}", "staff": "{}", "years": "{}", "percent": "{}%", "money": "{:,} units"},
    ("ko", "seen"): {"points": "{}점", "staff": "{}명", "years": "{}년", "percent": "{}%", "money": "{:,}만 원"},
    ("ko", "unseen"): {"points": "{}점", "staff": "{}인", "years": "{}년차", "percent": "{}퍼센트", "money": "{:,}원"},
    ("en", "seen"): {"points": "{} points", "staff": "{} staff", "years": "{} years", "percent": "{}%",
                     "money": "KRW {:,}"},
    ("en", "unseen"): {"points": "{} pts", "staff": "{} employees", "years": "{} yrs", "percent": "{} percent",
                       "money": "{:,} won"},
}
UNIT_OF = {"score": "points", "staff": "staff", "years": "years", "base": "money", "rate": "percent",
           "cap": "money", "penalty": "percent"}
FACT_ORDER = ("score", "staff", "years", "base")
TEMPLATES = {
    ("ko", "neutral"): {
        "h_facts": "## 속성", "h_events": "## 사건", "h_rules": "## 규칙", "h_corrections": "## 정정",
        "h_question": "## 질의",
        "fact": "{fact} = {value}",
        "event": "{id}: {name}, {date} 발생, {recorded} 기록",
        "event_missing": "{id}: {name}, 발생일 미상, {recorded} 기록",
        "rule": "{id}: {title}; {anchor_name}({anchor}) 시점에 시행 중인 버전을 선택한다",
        "lenity": "  {id}: 우선 규칙 — {name}({event}) 시점에 시행 중인 버전의 값이 더 작으면 그 버전을 선택한다",
        "version": "  {id}: {start} 시행, {promulgated} 공포, 값 {value}",
        "transitional": "    {id}: {events}의 일자가 모두 이 버전의 시행일보다 앞서면 직전 버전으로 되돌린다",
        "tr_any": "    {id}: {events} 중 하나라도 일자가 이 버전의 시행일보다 앞서면 직전 버전으로 되돌린다",
        "tr_at_least": "    {id}: {events} 중 {min}개 이상의 일자가 이 버전의 시행일보다 앞서면 직전 버전으로 되돌린다",
        "tr_none": "    {id}: {events} 중 어느 것도 일자가 이 버전의 시행일보다 앞서지 않으면 직전 버전으로 되돌린다",
        "exemption": "    {id}: {rule_id}의 조건이 성립하면 직전 버전으로 되돌린다",
        "fix_date": "{id}({recorded} 기록): {target}의 일자 := {day}",
        "fix_start": "{id}({recorded} 기록): {target}의 시행일 := {day}",
        "fix_value": "{id}({recorded} 기록): {target}의 값 := {value}",
        "ask_cut": "{known_at}까지 기록된 것만 사용한다.",
        "ask_all": "모든 기록을 사용한다.",
        "targets": "보고 — 규칙: {rules}; 결과: {decisions}; 정정: {corrections}",
        "item": "{name}({id})", "sep": ", ", "none": "없음",
    },
    ("en", "neutral"): {
        "h_facts": "## Attributes", "h_events": "## Events", "h_rules": "## Rules", "h_corrections": "## Corrections",
        "h_question": "## Query",
        "fact": "{fact} = {value}",
        "event": "{id}: {name} on {date}; logged {recorded}",
        "event_missing": "{id}: {name} on an unknown date; logged {recorded}",
        "rule": "{id}: {title}; select the version in force at {anchor_name} ({anchor})",
        "lenity": "  {id}: override — if the version in force at {name} ({event}) has a lower value, select it",
        "version": "  {id}: effective {start}, issued {promulgated}, value {value}",
        "transitional": "    {id}: fall back to the previous version if all of {events} are dated before this "
                        "version's effective date",
        "tr_any": "    {id}: fall back to the previous version if any of {events} is dated before this "
                  "version's effective date",
        "tr_at_least": "    {id}: fall back to the previous version if at least {min} of {events} are dated before "
                       "this version's effective date",
        "tr_none": "    {id}: fall back to the previous version if none of {events} is dated before this "
                   "version's effective date",
        "exemption": "    {id}: fall back to the previous version if the condition of {rule_id} holds",
        "fix_date": "{id} (logged {recorded}): date of {target} := {day}",
        "fix_start": "{id} (logged {recorded}): effective date of {target} := {day}",
        "fix_value": "{id} (logged {recorded}): value of {target} := {value}",
        "ask_cut": "Use only records logged on or before {known_at}.",
        "ask_all": "Use all records.",
        "targets": "Report — rules: {rules}; outcomes: {decisions}; corrections: {corrections}",
        "item": "{name} ({id})", "sep": ", ", "none": "none",
    },
    ("ko", "seen"): {
        "h_facts": "# 사실", "h_events": "# 사건", "h_rules": "# 규정", "h_corrections": "# 정정", "h_question": "# 질문",
        "fact": "{fact}: {value}",
        "event": "[{id}] {name}: {date} (기록일 {recorded})",
        "event_missing": "[{id}] {name}: 일자 미상 (기록일 {recorded})",
        "rule": "[{id}] {title}: {anchor_name}({anchor}) 당시 시행 중인 버전을 적용한다.",
        "lenity": "  [{id}] 경한 규정 우선: {name}({event}) 당시 시행 중인 버전이 더 가벼우면 그 버전을 적용한다.",
        "version": "  [{id}] {promulgated} 공포, {start} 시행, {value}",
        "transitional": "    [{id}] 경과조치: {events}의 일자가 모두 이 버전의 시행일보다 앞서면 직전 버전을 적용한다.",
        "exemption": "    [{id}] 특례: {rule_id}의 요건을 충족하면 이 버전 대신 직전 버전을 적용한다.",
        "fix_date": "[{id}] {recorded} 정정: {target}의 일자를 {day}(으)로 바로잡는다.",
        "fix_start": "[{id}] {recorded} 정정: {target}의 시행일을 {day}(으)로 바로잡는다.",
        "fix_value": "[{id}] {recorded} 정정: {target}의 값을 {value}(으)로 바로잡는다.",
        "ask_cut": "{known_at}까지 기록된 정보만 사용하여 답하라.",
        "ask_all": "모든 기록을 사용하여 답하라.",
        "targets": "답할 항목 — 규칙: {rules}; 결정: {decisions}; 정정: {corrections}",
        "item": "{name}({id})", "sep": ", ", "none": "없음",
    },
    ("ko", "unseen"): {
        "h_facts": "[확인 사항]", "h_events": "[사건 기록]", "h_rules": "[적용 규정]", "h_corrections": "[정정 기록]",
        "h_question": "[요청]",
        "fact": "확인된 {fact} — {value}",
        "event": "{id} · {name} — {date} 발생, {recorded} 등록",
        "event_missing": "{id} · {name} — 발생일 불명, {recorded} 등록",
        "rule": "{id} · {title} (기준 사건: {anchor_name}, {anchor})",
        "lenity": "  · {id} 신법 우선 — {event}({name}) 시점의 규정이 더 가벼우면 그 규정에 따른다.",
        "version": "  - {id}: 시행 {start} / 공포 {promulgated} / {value}",
        "transitional": "    · {id} 부칙 — {events} 일자가 전부 이 개정의 시행일 전인 사건은 종전 규정에 따른다.",
        "exemption": "    · {id} 적용 제외 — {rule_id} 요건을 갖춘 사건은 종전 규정에 따른다.",
        "fix_date": "{id} 정정({recorded} 등록) — {target} 발생일 → {day}",
        "fix_start": "{id} 정정({recorded} 등록) — {target} 시행일 → {day}",
        "fix_value": "{id} 정정({recorded} 등록) — {target} 값 → {value}",
        "ask_cut": "기준 시점 {known_at} 현재 등록된 기록만 사용할 것.",
        "ask_all": "등록된 모든 기록을 사용할 것.",
        "targets": "응답 대상 · 규칙 {rules} · 결정 {decisions} · 정정 {corrections}",
        "item": "{id}({name})", "sep": "·", "none": "없음",
    },
    ("en", "seen"): {
        "h_facts": "# Facts", "h_events": "# Events", "h_rules": "# Rules", "h_corrections": "# Corrections",
        "h_question": "# Question",
        "fact": "{fact}: {value}",
        "event": "[{id}] {name}: {date} (recorded {recorded})",
        "event_missing": "[{id}] {name}: date unknown (recorded {recorded})",
        "rule": "[{id}] {title}: apply the version in force on the date of the {anchor_name} ({anchor}).",
        "lenity": "  [{id}] Lenity: if the version in force on the date of the {name} ({event}) is lighter, "
                  "apply that version.",
        "version": "  [{id}] promulgated {promulgated}, effective {start}, {value}",
        "transitional": "    [{id}] Transitional: if the dates of {events} all precede this version's effective date, "
                        "apply the previous version.",
        "exemption": "    [{id}] Exemption: if the requirement of {rule_id} is met, apply the previous version "
                     "instead of this one.",
        "fix_date": "[{id}] Correction recorded {recorded}: the date of {target} is {day}.",
        "fix_start": "[{id}] Correction recorded {recorded}: the effective date of {target} is {day}.",
        "fix_value": "[{id}] Correction recorded {recorded}: the value of {target} is {value}.",
        "ask_cut": "Answer using only information recorded on or before {known_at}.",
        "ask_all": "Answer using all records.",
        "targets": "Answer for: rules {rules}; decisions {decisions}; corrections {corrections}",
        "item": "the {name} ({id})", "sep": ", ", "none": "none",
    },
    ("en", "unseen"): {
        "h_facts": "== Facts ==", "h_events": "== Event log ==", "h_rules": "== Regulations ==",
        "h_corrections": "== Amendments ==", "h_question": "== Task ==",
        "fact": "Known {fact} = {value}",
        "event": "{id} | {name} | occurred {date} | logged {recorded}",
        "event_missing": "{id} | {name} | occurred on an unknown day | logged {recorded}",
        "rule": "{id} | {title} | keyed to {anchor_name} ({anchor})",
        "lenity": "  * {id} more favourable law: what is in force at {name} ({event}) applies if lighter",
        "version": "  - {id}: in force from {start}; published {promulgated}; {value}",
        "transitional": "    * {id} grandfathering: cases whose {events} all fall before this version starts "
                        "keep the prior version",
        "exemption": "    * {id} carve-out: cases meeting {rule_id} keep the prior version",
        "fix_date": "{id} amendment logged {recorded}: {target} date -> {day}",
        "fix_start": "{id} amendment logged {recorded}: {target} start -> {day}",
        "fix_value": "{id} amendment logged {recorded}: {target} value -> {value}",
        "ask_cut": "Use only records logged by {known_at}.",
        "ask_all": "Use every record.",
        "targets": "Respond for | rules {rules} | decisions {decisions} | corrections {corrections}",
        "item": "{name} [{id}]", "sep": " + ", "none": "none",
    },
}
LINES = ("h_facts", "h_events", "h_rules", "h_corrections", "h_question", "fact", "event", "event_missing", "rule",
         "lenity", "version", "transitional", "tr_any", "tr_at_least", "tr_none", "exemption", "fix_date",
         "fix_start", "fix_value", "ask_cut", "ask_all", "targets")  # a phrasebook may lack the tr_* lines
ISO = r"\d{4}-\d{2}-\d{2}"
ID = r"[A-Z]\d+(?:\.v\d+)?"
DATE_RE = {("ko", "seen"): r"\d{4}년 \d{1,2}월 \d{1,2}일", ("ko", "unseen"): r"\d{4}\. \d{1,2}\. \d{1,2}\.",
           ("en", "seen"): r"\d{1,2} [A-Z][a-z]+ \d{4}", ("en", "unseen"): r"[A-Z][a-z]+ \d{1,2}, \d{4}",
           ("ko", "neutral"): ISO, ("en", "neutral"): ISO}

INSTRUCTIONS = {
    "en": """You are given a subsidy case file: facts, dated events, rules with dated versions and clauses, and corrections. Every record carries the day it was recorded (for a rule version, its promulgation day).
1. If the question gives a cutoff, use only records recorded on or before it; otherwise use all records. A correction replaces the field it corrects.
2. The version of a rule in force on a day is the usable version with the latest effective date on or before that day.
3. Start from the version in force on the date of the rule's anchor event. If that version has a clause that applies, use the previous version instead and check that version's clause in turn. A transitional clause applies when every listed event is dated before the version's effective date; an exemption applies when the requirement of the named rule is met.
4. Lenity: afterwards, if the version in force on the date of the named event has a lower rate, use that version.
5. A threshold rule's requirement is met when the fact is at least the threshold of its applied version.
6. A date that is unknown (not given, or recorded after the cutoff) makes every comparison with it unknown; do not infer dates from the order of events. An output that depends on an unknown comparison is "insufficient". An "all events precede" test is already false when one known date does not precede, and one unmet requirement already rejects.
7. D1 (grant): "reject" with amount 0 if a threshold requirement is not met; otherwise amount = requested amount x rate / 100 (rate 100 without a rate rule), lowered to the cap if a cap rule gives less ("grant_capped"), else "grant". D2 (sanction, only with a clawback rule): "none" with 0 if D1 is reject; "revoke" with the D1 amount if the clawback rate is 100 or more; else "clawback" with D1 amount x rate / 100. Amounts are whole units of 10,000 KRW, rounded down; use null with "insufficient".
8. Propagation: for each listed correction, the rule ids whose applied version and the decision ids whose result differ between what was known the day before the correction was recorded and what was known on that day.
9. Evidence: the ids of the events whose dates you read, the clauses that changed a rule's version, and the corrections that changed a date you read or any rule version.
Answer with one JSON object: {"anchors": {"R1": "YYYY-MM-DD" or "insufficient"}, "versions": {"R1": "R1.v2" or "insufficient"}, "decisions": {"D1": {"label": "...", "amount": 1200}}, "propagation": {"C1": ["R2", "D1"]}, "evidence": ["E1", "X1"], "confidence": 0.8}. "anchors" holds the date of each rule's anchor event; "confidence" is your probability that every version and decision is correct.""",
    "ko": """보조금 사건 기록이 주어진다: 사실, 날짜가 있는 사건, 날짜가 있는 버전과 조항을 가진 규정, 정정 기록. 모든 기록에는 기록된 날(규정 버전은 공포일)이 있다.
1. 질문에 기준일이 있으면 그날까지 기록된 것만 사용하고, 없으면 모든 기록을 사용한다. 정정은 정정한 항목을 대체한다.
2. 어떤 날에 시행 중인 버전은 사용할 수 있는 버전 중 시행일이 그날 이전(당일 포함)이면서 가장 늦은 버전이다.
3. 규정의 기준 사건 날짜에 시행 중인 버전에서 시작한다. 그 버전의 조항이 적용되면 직전 버전을 대신 쓰고, 그 버전의 조항을 다시 확인한다. 경과조치는 나열된 사건의 날짜가 모두 그 버전의 시행일보다 앞설 때, 특례는 지정된 규정의 요건이 충족될 때 적용된다.
4. 경한 규정 우선: 그다음, 지정된 사건 날짜에 시행 중인 버전의 비율이 더 낮으면 그 버전을 쓴다.
5. 기준 규정의 요건은 사실 값이 적용 버전의 기준 이상일 때 충족된다.
6. 알 수 없는 날짜(기재되지 않았거나 기준일 뒤에 기록됨)와의 비교는 알 수 없다. 사건 순서로 날짜를 추정하지 않는다. 알 수 없는 비교에 좌우되는 출력은 "insufficient"이다. 알려진 날짜 하나가 앞서지 않으면 "모두 앞섬"은 이미 거짓이고, 충족되지 않은 요건 하나로 이미 거절이다.
7. D1(지원): 기준 요건 하나라도 미충족이면 "reject"와 금액 0. 아니면 금액 = 신청액 x 비율 / 100(비율 규정이 없으면 100), 한도 규정이 더 낮으면 한도로 낮추고 "grant_capped", 아니면 "grant". D2(제재, 환수 규정이 있을 때만): D1이 reject이면 "none"과 0, 환수 비율이 100 이상이면 "revoke"와 D1 금액, 아니면 "clawback"과 D1 금액 x 비율 / 100. 금액은 만 원 단위 정수(내림)이고 "insufficient"이면 null이다.
8. 전파: 나열된 각 정정에 대해, 정정이 기록되기 전날까지 알던 것과 그날까지 알던 것 사이에서 적용 버전이 달라진 규정 ID와 결과가 달라진 결정 ID.
9. 근거: 날짜를 읽은 사건 ID, 규정 버전을 바꾼 조항 ID, 읽은 날짜나 규정 버전을 바꾼 정정 ID.
JSON 하나로 답한다: {"anchors": {"R1": "YYYY-MM-DD" 또는 "insufficient"}, "versions": {"R1": "R1.v2" 또는 "insufficient"}, "decisions": {"D1": {"label": "...", "amount": 1200}}, "propagation": {"C1": ["R2", "D1"]}, "evidence": ["E1", "X1"], "confidence": 0.8}. "anchors"는 각 규정의 기준 사건 날짜, "confidence"는 모든 버전과 결정이 맞을 확률이다.""",
}


INSTRUCTIONS_NEUTRAL = {
    "en": """You are given a case file: attributes, dated events, rules with dated versions and clauses, and corrections. Every record carries the day it was logged (for a rule version, the day it was issued).
1. If the query gives a cutoff, use only records logged on or before it; otherwise use all records. A correction replaces the field it corrects.
2. The version of a rule in force on a day is the usable version with the latest effective date on or before that day.
3. Start from the version in force at the rule's anchor event. If that version has a clause that applies, fall back to the previous version and check that version's clause in turn. A date clause applies when the listed events dated before the version's effective date satisfy its operator: all of them, any of them, at least the given number of them, or none of them. A condition clause applies when the condition of the named rule holds.
4. Override: afterwards, if the version in force at the named event has a lower value, use that version.
5. A condition rule holds when the attribute is at least the value of its applied version.
6. A date that is unknown (not given, or logged after the cutoff) makes every comparison with it unknown; do not infer dates from other events. A clause is decided only if every way of filling in the unknown comparisons gives the same answer; otherwise every output that depends on it is "insufficient". One failed condition already rejects.
7. D1: "reject" with value 0 if a condition rule does not hold; otherwise value = base quantity x multiplier / 100 (multiplier 100 without a multiplier rule), lowered to the upper bound if one gives less ("grant_capped"), else "grant". D2 (only with a deduction rule): "none" with 0 if D1 is reject; "revoke" with the D1 value if the deduction rate is 100 or more; else "clawback" with D1 value x rate / 100. Values are whole numbers, rounded down; use null with "insufficient".
8. Propagation: for each listed correction, the rule ids whose applied version and the outcome ids whose result differ between what was known the day before the correction was logged and what was known on that day.
9. Evidence: the ids of the events whose dates you read, the clauses that changed a rule's version, and the corrections that changed a date you read or any rule version.
Answer with one JSON object: {"anchors": {"R1": "YYYY-MM-DD" or "insufficient"}, "versions": {"R1": "R1.v2" or "insufficient"}, "decisions": {"D1": {"label": "...", "amount": 1200}}, "propagation": {"C1": ["R2", "D1"]}, "evidence": ["E1", "X1"], "confidence": 0.8}. "anchors" holds the date of each rule's anchor event; "confidence" is your probability that every version and outcome is correct.""",
    "ko": """사건 기록이 주어진다: 속성, 날짜가 있는 사건, 날짜가 있는 버전과 조항을 가진 규칙, 정정 기록. 모든 기록에는 기록된 날(규칙 버전은 공포일)이 있다.
1. 질의에 기준일이 있으면 그날까지 기록된 것만 쓰고, 없으면 모든 기록을 쓴다. 정정은 정정한 항목을 대체한다.
2. 어떤 날에 시행 중인 버전은 쓸 수 있는 버전 중 시행일이 그날 이전(당일 포함)이면서 가장 늦은 버전이다.
3. 규칙의 기준 사건 시점에 시행 중인 버전에서 시작한다. 그 버전의 조항이 적용되면 직전 버전으로 되돌리고 그 버전의 조항을 다시 확인한다. 날짜 조항은 나열된 사건 중 시행일보다 앞선 것들이 연산자(모두, 하나라도, 주어진 개수 이상, 어느 것도 아님)를 만족할 때, 조건 조항은 지정된 규칙의 조건이 성립할 때 적용된다.
4. 우선 규칙: 그다음, 지정된 사건 시점에 시행 중인 버전의 값이 더 작으면 그 버전을 쓴다.
5. 조건 규칙은 속성 값이 적용 버전의 값 이상일 때 성립한다.
6. 알 수 없는 날짜(기재되지 않았거나 기준일 뒤에 기록됨)와의 비교는 알 수 없다. 다른 사건으로 날짜를 추정하지 않는다. 조항은 알 수 없는 비교를 어떻게 채워도 답이 같을 때만 정해지고, 아니면 그에 좌우되는 출력은 "insufficient"이다. 성립하지 않는 조건 하나로 이미 거절이다.
7. D1: 조건 규칙 하나라도 성립하지 않으면 "reject"와 값 0. 아니면 값 = 기준량 x 배율 / 100(배율 규칙이 없으면 100), 상한이 더 작으면 상한으로 낮추고 "grant_capped", 아니면 "grant". D2(공제율 규칙이 있을 때만): D1이 reject이면 "none"과 0, 공제율이 100 이상이면 "revoke"와 D1 값, 아니면 "clawback"과 D1 값 x 공제율 / 100. 값은 정수(내림)이고 "insufficient"이면 null이다.
8. 전파: 나열된 각 정정에 대해, 정정이 기록되기 전날까지 알던 것과 그날까지 알던 것 사이에서 적용 버전이 달라진 규칙 ID와 결과가 달라진 결과 ID.
9. 근거: 날짜를 읽은 사건 ID, 규칙 버전을 바꾼 조항 ID, 읽은 날짜나 규칙 버전을 바꾼 정정 ID.
JSON 하나로 답한다: {"anchors": {"R1": "YYYY-MM-DD" 또는 "insufficient"}, "versions": {"R1": "R1.v2" 또는 "insufficient"}, "decisions": {"D1": {"label": "...", "amount": 1200}}, "propagation": {"C1": ["R2", "D1"]}, "evidence": ["E1", "X1"], "confidence": 0.8}. "anchors"는 각 규칙의 기준 사건 날짜, "confidence"는 모든 버전과 결과가 맞을 확률이다.""",
}


def instructions(lang, book):
    """The answer instructions for a phrasebook (v1 books share INSTRUCTIONS)."""
    return INSTRUCTIONS_NEUTRAL[lang] if book == "neutral" else INSTRUCTIONS[lang]


def show_date(text, lang, book):
    d = date.fromisoformat(text)
    if book == "neutral":
        return d.isoformat()
    return {("ko", "seen"): f"{d.year}년 {d.month}월 {d.day}일", ("ko", "unseen"): f"{d.year}. {d.month}. {d.day}.",
            ("en", "seen"): f"{d.day} {MONTHS[d.month - 1]} {d.year}",
            ("en", "unseen"): f"{MONTHS[d.month - 1]} {d.day}, {d.year}"}[lang, book]


def read_date(text, lang, book):
    if book == "neutral":
        value = date.fromisoformat(text).isoformat()
        if value != text:
            raise ValueError(f"not an ISO date: {text!r}")
        return value
    numbers = [int(n) for n in re.findall(r"\d+", text)]
    month = next((MONTHS.index(w) + 1 for w in re.findall(r"[A-Z][a-z]+", text) if w in MONTHS), None)
    year, mo, dy = numbers if lang == "ko" else (numbers[1], month, numbers[0]) if book == "seen" else (
        numbers[1], month, numbers[0])
    value = date(year, mo, dy).isoformat()
    if show_date(value, lang, book) != text:
        raise ValueError(f"not a {lang}/{book} date: {text!r}")
    return value


def _scale(unit, lang, book):
    return 1 if unit != "money" or (lang, book) == ("ko", "seen") or book == "neutral" else 10_000


def show_value(number, unit, lang, book):
    scale = _scale(unit, lang, book)
    return UNITS[lang, book][unit].format(number * scale)


def read_value(text, unit, lang, book):
    form = UNITS[lang, book][unit]
    slot = "{:,}" if "{:,}" in form else "{}"
    head, tail = form.split(slot)
    m = re.fullmatch(re.escape(head) + r"(\d[\d,]*)" + re.escape(tail), text)
    if not m:
        raise ValueError(f"not a {unit} in {lang}/{book}: {text!r}")
    scale = _scale(unit, lang, book)
    number, rest = divmod(int(m[1].replace(",", "")), scale)
    if rest or show_value(number, unit, lang, book) != text:
        raise ValueError(f"not a canonical {unit}: {text!r}")
    return number


def names(lang, book):
    if book == "neutral":
        return {t: NEUTRAL_EVENTS[lang].format(LETTERS[i]) for i, t in enumerate(EVENT_NAMES["en"])}
    table = dict(EVENT_NAMES[lang])
    if book == "unseen":
        table.update(UNSEEN_EVENTS[lang])
    return table


def unit(rule):
    return UNIT_OF[rule["fact"] if rule["kind"] == "gate" else rule["kind"]]


def title(rule, lang, book):
    return RULE_NAMES[lang, book][rule["fact"] if rule["kind"] == "gate" else rule["kind"]]


def render(data, lang, book):
    t, d, event_name = TEMPLATES[lang, book], lambda x: show_date(x, lang, book), names(lang, book)
    kind_of = {e["id"]: e["type"] for e in data["events"]}
    listed = lambda ids: ", ".join(ids) if ids else t["none"]  # noqa: E731
    lines = [t["h_facts"]]
    for f in FACT_ORDER:
        if f in data["facts"]:
            lines.append(t["fact"].format(fact=FACT_NAMES[lang, book][f],
                                          value=show_value(data["facts"][f], UNIT_OF[f], lang, book)))
    lines.append(t["h_events"])
    for e in data["events"]:
        lines.append(t["event_missing" if e["date"] is None else "event"].format(
            id=e["id"], name=event_name[e["type"]], date=e["date"] and d(e["date"]), recorded=d(e["recorded"])))
    lines.append(t["h_rules"])
    for r in data["rules"]:
        lines.append(t["rule"].format(id=r["id"], title=title(r, lang, book), anchor=r["anchor"],
                                      anchor_name=event_name[kind_of[r["anchor"]]]))
        if r["lenity"]:
            lines.append(t["lenity"].format(id=r["lenity"]["id"], event=r["lenity"]["event"],
                                            name=event_name[kind_of[r["lenity"]["event"]]]))
        for v in r["versions"]:
            lines.append(t["version"].format(id=v["id"], promulgated=d(v["promulgated"]), start=d(v["effective_from"]),
                                             value=show_value(v["value"], unit(r), lang, book)))
            c = v["clause"]
            if c and c["type"] == "transitional":
                items = t["sep"].join(t["item"].format(name=event_name[kind_of[e]], id=e) for e in c["events"])
                op = c.get("op", "all")
                if op != "all" and "tr_" + op not in t:
                    raise ValueError(f"the {lang}/{book} phrasebook cannot express the operator {op!r}")
                lines.append(t["transitional" if op == "all" else "tr_" + op].format(id=c["id"], events=items,
                                                                                    min=c.get("min")))
            elif c:
                lines.append(t["exemption"].format(id=c["id"], rule_id=c["rule"]))
    rules = {r["id"]: r for r in data["rules"]}
    if data["corrections"]:
        lines.append(t["h_corrections"])
    for c in data["corrections"]:
        if c["field"] == "value":
            owner = rules[c["target"].split(".")[0]]
            lines.append(t["fix_value"].format(id=c["id"], recorded=d(c["recorded"]), target=c["target"],
                                               value=show_value(c["value"], unit(owner), lang, book)))
        else:
            lines.append(t["fix_date" if c["field"] == "date" else "fix_start"].format(
                id=c["id"], recorded=d(c["recorded"]), target=c["target"], day=d(c["value"])))
    q = data["question"]
    lines += [t["h_question"], t["ask_all"] if q["known_at"] is None else t["ask_cut"].format(known_at=d(q["known_at"])),
              t["targets"].format(rules=listed(q["rules"]), decisions=listed(q["decisions"]),
                                  corrections=listed(q["corrections"]))]
    return "\n".join(lines)


def _patterns(lang, book):
    event_names = sorted(names(lang, book).values(), key=len, reverse=True)
    slots = {"name": event_names, "anchor_name": event_names,
             "title": sorted(RULE_NAMES[lang, book].values(), key=len, reverse=True),
             "fact": sorted(FACT_NAMES[lang, book].values(), key=len, reverse=True)}
    typed = {**{k: "|".join(map(re.escape, v)) for k, v in slots.items()},
             **dict.fromkeys(("id", "anchor", "event", "target", "rule_id"), ID),
             **dict.fromkeys(("date", "recorded", "promulgated", "start", "known_at", "day"), DATE_RE[lang, book]),
             "value": ".+", "events": ".+", "rules": ".+?", "decisions": ".+?", "corrections": ".+", "min": r"\d+"}

    def compile_line(template):
        parts = re.split(r"\{(\w+)\}", template)
        return re.compile("".join(re.escape(p) if i % 2 == 0 else f"(?P<{p}>{typed[p]})" for i, p in enumerate(parts)))
    t = TEMPLATES[lang, book]
    return [(kind, compile_line(t[kind])) for kind in LINES if kind in t], compile_line(t["item"])


def parse(text, lang, book):
    """The structured view written in `text`; ValueError if any line or slot does not read."""
    t = TEMPLATES[lang, book]
    lines, item = _patterns(lang, book)
    event_type = {v: k for k, v in names(lang, book).items()}
    by_title = {v: k for k, v in RULE_NAMES[lang, book].items()}
    by_fact = {v: k for k, v in FACT_NAMES[lang, book].items()}
    day = lambda x: read_date(x, lang, book)  # noqa: E731
    ids = lambda x: [] if x == t["none"] else x.split(", ")  # noqa: E731
    data = {"facts": {}, "events": [], "rules": [], "corrections": [], "question": {}}
    events, rules, rule, version = {}, {}, None, None

    def named(event_id, name):
        if event_id not in events or events[event_id]["type"] != event_type[name]:
            raise ValueError(f"{event_id} is not the {name}")
        return event_id

    for line in text.split("\n"):
        kind, m = next(((k, m) for k, p in lines if (m := p.fullmatch(line))), (None, None))
        if kind is None:
            raise ValueError(f"unreadable line in {lang}/{book}: {line!r}")
        g = m.groupdict()
        if kind == "fact":
            fact = by_fact[g["fact"]]
            data["facts"][fact] = read_value(g["value"], UNIT_OF[fact], lang, book)
        elif kind in ("event", "event_missing"):
            events[g["id"]] = {"id": g["id"], "type": event_type[g["name"]],
                               "date": day(g["date"]) if kind == "event" else None, "recorded": day(g["recorded"])}
            data["events"].append(events[g["id"]])
        elif kind == "rule":
            name = by_title[g["title"]]
            gate = name in ("score", "staff", "years")
            rule = {"id": g["id"], "kind": "gate" if gate else name, "fact": name if gate else None,
                    "anchor": named(g["anchor"], g["anchor_name"]), "lenity": None, "versions": []}
            rules[rule["id"]] = rule
            data["rules"].append(rule)
        elif kind == "lenity":
            rule["lenity"] = {"id": g["id"], "event": named(g["event"], g["name"])}
        elif kind == "version":
            version = {"id": g["id"], "promulgated": day(g["promulgated"]), "effective_from": day(g["start"]),
                       "value": read_value(g["value"], unit(rule), lang, book), "clause": None}
            rule["versions"].append(version)
        elif kind == "transitional" or kind.startswith("tr_"):
            listed = []
            for part in g["events"].split(t["sep"]):
                piece = item.fullmatch(part)
                if not piece:
                    raise ValueError(f"unreadable event reference: {part!r}")
                listed.append(named(piece["id"], piece["name"]))
            version["clause"] = {"id": g["id"], "type": "transitional", "events": listed}
            if kind.startswith("tr_"):
                version["clause"]["op"] = kind[3:]
                if kind == "tr_at_least":
                    version["clause"]["min"] = int(g["min"])
        elif kind == "exemption":
            version["clause"] = {"id": g["id"], "type": "exemption", "rule": g["rule_id"]}
        elif kind.startswith("fix_"):
            field = {"fix_date": "date", "fix_start": "effective_from", "fix_value": "value"}[kind]
            value = (read_value(g["value"], unit(rules[g["target"].split(".")[0]]), lang, book) if field == "value"
                     else day(g["day"]))
            data["corrections"].append({"id": g["id"], "recorded": day(g["recorded"]), "target": g["target"],
                                        "field": field, "value": value})
        elif kind in ("ask_cut", "ask_all"):
            data["question"]["known_at"] = day(g["known_at"]) if kind == "ask_cut" else None
        elif kind == "targets":
            data["question"].update(rules=ids(g["rules"]), decisions=ids(g["decisions"]),
                                    corrections=ids(g["corrections"]))
    return data


def readback(data, book):
    """Both languages' text in `book`; ValueError unless each reads back to `data` exactly."""
    texts = {}
    for lang in LANGS:
        texts[lang] = render(data, lang, book)
        try:
            back = parse(texts[lang], lang, book)
        except (ValueError, KeyError, AttributeError, TypeError) as exc:
            raise ValueError(f"{lang}/{book} text does not read back: {exc}") from exc
        if back != data:
            raise ValueError(f"{lang}/{book} text does not read back to the structured view")
    return texts


def prompt(case, lang):
    """Instructions and the case text, as given to a model."""
    return instructions(lang, case["nl"]["book"]) + "\n\n" + case["nl"][lang]
