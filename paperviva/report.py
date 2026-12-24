"""The report (design spec 12; rulings T1 to T9 in docs/interfaces.md).

Three steps, all in code: outcomes() decides one outcome for each topic and question type,
build_report() picks the fixed sentences that apply, to_markdown() formats them.
"CAREFUL:" marks a place where the rules are unclear and the most careful reading was chosen.
"""
from __future__ import annotations

import re
from collections import defaultdict
from typing import Literal, Optional, Union

from pydantic import Field

from .interview import current_limit
from .model import Checklist, Graph, Item, PaperCheck, Point, QType, Reading, Record, Role, ScopeEntry, Strict, TopicRank
from .transcript import MET, Facts, Turn, facts, in_scope

# ---------- every fixed word of the report; review these against rule R3 ----------

TITLES = {                                   # after "Explain: " and so on, under "What the interview showed"
    "demonstrated": "demonstrated",
    "reasoning_given": "reasoning given (we could not confirm it from the manuscript)",
    "partly_demonstrated": "partly demonstrated",
    "partly_unchecked": "reasoning partly given (we could not confirm it from the manuscript)",
    # after the full-paper check (12.4)
    "reasoning_not_found": "reasoning given (we did not find any passage in the paper that conveys this answer)",
    "partly_not_found": "reasoning partly given (we did not find any passage in the paper that conveys this answer)",
    "reasoning_compared": 'reasoning given (see "Compared with the full paper")',
    "partly_compared": 'reasoning partly given (see "Compared with the full paper")',
    "differs": "answer differs from the manuscript",
    "disputed": "the author disputed the question",
    "not_shown": "not shown in this interview",
    "not_asked_touched": "not asked, but touched on in another answer",
    "not_answered_touched": "asked, but not answered; touched on in another answer",
    "also_mentioned": "touched on in an answer",         # asked, but this is not what the question itself brought out
    "disputed_first": "the author disputed the question at first",
}
TOUCHED = {"not_asked": "not_asked_touched", "not_answered": "not_answered_touched"}       # outcome, title
AFTER_FOLLOW_UP = ", after a follow-up"
ONE_DIFFERS = ", with an answer that differs from the manuscript"   # so that nobody stops reading at "demonstrated"

TEXT = {
    # top of the page
    "title": "Interview record: {author}",
    "header": "Manuscript: {manuscript}. Identity was not verified. The knowledge graph behind the questions was not reviewed by a person.",
    "header_reviewed": "Manuscript: {manuscript}. Identity was not verified. The knowledge graph behind the questions was reviewed by a person.",
    "awaiting": "Awaiting interview. There are no answers yet, so there is nothing to report.",
    "scope": "Declared scope:",
    "no_scope": "No scientific scope declared. This says nothing about the author.",
    "scope_left": "None left. The author corrected their scope during the interview.",
    # section headings
    "showed": "What the interview showed",
    "not_covered": "Not covered",
    "not_established": "What the system could not establish",
    "compared": "Compared with the full paper",
    "about_manuscript": "About the manuscript",
    # what the author said
    "answered": 'Asked: "{question}" Answered: {answers} ({turns}).',
    "offered": "Offered while answering another question: {answers} ({turns}).",
    "asked_only": 'Asked: "{question}" ({turns}).',
    "nothing": 'Asked: "{question}" We did not find this in the answer ({turns}).',
    "nothing_further": 'Asked: "{question}" Nothing further was shown ({turns}).',
    "did_not_know": 'Asked: "{question}" The author said that they did not know ({turns}).',
    "disputed": 'Asked: "{question}" The author disputed this question ({turns}).',
    "disputed_said": 'Asked: "{question}" The author disputed this question and said: {answers} ({turns}).',
    "differs": "On {items}, the author said: {answers} ({turns}). The manuscript says: {manuscript_quote}. "
               "This report does not say which is right.",
    "differs_unquoted": "On {items}, the author said: {answers} ({turns}). Our reading of the manuscript differs, "
                        "but we could not quote the passage. This report does not say which is right.",
    "full_answer": "The full answer was: {answers} ({turns}).",
    "restated": "On {items}, the answer used nearly the same words as the manuscript ({turns}).",
    "calculation": "Our own calculation from the paper's numbers points the same way: {figures}.",
    "calculation_plain": "Our own calculation from the paper's numbers points the same way.",
    "reported": "A result reported in the paper points the same way: {figures}.",
    "reported_plain": "A result reported in the paper points the same way.",
    "limit": "This matches a limit stated in the paper.",
    "statement": "A statement in the paper points the same way.",
    "no_reason": "We found no stated reason in the manuscript to compare this with.",
    "no_comparison": "We found nothing in the manuscript to compare this with.",
    "part_unchecked": "We could not confirm this part from the manuscript: {items}.",
    "not_given": "The answers did not give: {items}.",
    "earlier_focus": "The scope changed after this ({turns}), so it was about an earlier statement in the topic.",
    "nothing_to_show": "There is nothing to show here. This says nothing about the author.",
    # questions not answered
    "intro": "Not asked means that the interview did not reach it. It says nothing about the author.",
    "topic_not_asked": "{topic}: not asked.",
    "not_asked": "{topic}, {type}: not asked.",
    "declined": "{topic}, {type}: declined ({turns}).",
    "follow_up_declined": "{topic}, {type}: the follow-up was declined ({turns}).",
    "not_answered": "{topic}, {type}: asked, but not answered ({turns}).",
    "no_follow_up": "{topic}, {type}: no follow-up was asked.",
    "left": "{topic}: the author said this was not their part ({turns}).",
    "left_no_turn": "{topic}: the author took this out of their scope during the interview.",
    "not_in_scope": "{topic}, {type}: not in declared scope, after the author corrected their scope.",
    "no_question": "{topic}: we had no question for the declared role.",
    "one_statement": "Each topic was discussed through one main statement. Other statements in it were not discussed.",
    "one_at_a_time": "Each topic was discussed through one main statement at a time. Other statements in it were not discussed.",
    # what the system could not establish
    "unreadable_again": 'We could not interpret the answer to "{question}" ({turns}). We asked again, and {turns} did not count toward the question limit.',
    "unreadable": 'We could not interpret the answer to "{question}" ({turns}). This turn did not count toward the question limit.',
    "unread": 'We could not establish what the answer to "{question}" showed ({turns}).',
    "unclear": "{topic}, {type}: we could not tell whether the answers gave: {items} ({turns}).",
    "type_not_established": "{topic}, {type}: not established by the system.",
    "type_stopped": "{topic}, {type}: not established, because the system stopped working.",
    "topic_stopped": "{topic}: not established, because the system stopped working.",
    "cut_off": "{topic}, {type}: the last question was not answered, because the system stopped working ({turns}).",
    "extend": "The organiser should extend the closing date, so that the interview can continue.",
    # about the manuscript
    "reason_not_found": "We did not find a stated reason for {phrase}.",
    "reason_not_found_text": "We did not find a stated reason for this choice: {phrase}",
    "inconsistency": "The manuscript seems to disagree with itself: {phrase}",
    # the full-paper check: about the paper, never about the author
    "compared_intro": "This is about the paper, not about the author. For each point in the answers, we looked through all of the paper's text for a passage with the same meaning, not the same words. This shows what the paper says, not whether a point is true. Figures were not read, so what we did not find may be in a figure.",
    "compared_waiting": "We are still comparing the answers with the full text of the paper. Please open this page again in a minute.",
    "compared_failed": "We could not compare the answers with the full text of the paper, because the service could not be used. We try again when PaperViva is started the next time.",
    "compared_nothing": "The answers held no points that we could look for in the paper.",
    "paper_not_found": "The author said: {answers} ({turns}). We did not find any passage in the paper that conveys this answer.",
    "paper_none_found": "The author said: {answers} ({turns}). We did not find any passage in the paper that conveys any of these points.",
    "paper_different": "The author said: {answers} ({turns}). The paper says something different ({page}): {manuscript_quote}. This report does not say which is right.",
    "paper_part": "The author said: {answers} ({turns}). The paper says part of this ({page}): {manuscript_quote}.",
    "paper_unclear": "We could not tell whether the paper says this: {answers} ({turns}).",
    "paper_same": "The author said: {answers} ({turns}). The paper says this too ({page}): {manuscript_quote}.",
    # last lines
    "count": "{total} turns, {counted} of them counted toward the limit of {limit} questions.",
    "count_one": "1 turn, {counted} counted toward the limit of {limit} questions.",
    "optional": "Optional questions have no outcome, so they are not listed here.",
    "end_nothing_left": "The interview ended because nothing useful was left to ask.",
    "end_limit_reached": "The interview ended because the planned limit of questions was reached.",
    "end_author_stopped": "The interview ended early. This says nothing about the author.",
    "end_scope_empty": "The interview ended because the author corrected their scope and no topic was left.",
    "end_system_unavailable": "The interview ended because the system stopped working. This says nothing about the author.",
    "end_open": "The interview has not ended.",
}
TYPE_WORDS = {"explain": "Explain", "justify": "Justify", "critique": "Critique"}
ROLE_WORDS = {"carried_out": "carried out"}

# ---------- models ----------

OutcomeName = Literal["demonstrated", "reasoning_given", "partly_demonstrated", "differs", "declined", "disputed",
                      "not_established", "not_shown", "not_asked",
                      # CAREFUL: two names that are not in the flowchart of 12.1. A question that got no reply was
                      # asked, so "not asked" is false. "Not in declared scope" comes from the table in 12.2.
                      "not_answered", "not_in_scope"]
Note = Literal["after_follow_up", "part_not_checked", "nothing_checked", "no_follow_up", "follow_up_declined",
               "also_mentioned", "restated", "differs", "did_not_know", "disputed"]
SHOWN = ("demonstrated", "reasoning_given", "partly_demonstrated", "differs", "disputed", "not_shown")


class Outcome(Strict):
    """The result for one question type on one topic. The lists hold item ids."""
    id: str                                  # "W1.explain"
    topic: str
    type: QType
    outcome: OutcomeName
    notes: list[Note] = []
    focus: Optional[str] = None              # the statement it was judged on (T4)
    turns: list[int] = []                    # turns that asked this type
    checked: list[str] = []
    unchecked: list[str] = []
    not_given: list[str] = []                # read in an answer to this type, and not there
    restated: list[str] = []
    differs: list[str] = []
    unclear: list[str] = []                  # the system could not tell


class Line(Strict):
    """One fixed sentence, and the words that fill it, exactly as they were said or written (not escaped)."""
    id: str                                  # stable, so an author can attach a response to it
    say: str                                 # key in TEXT
    turns: list[int] = []
    values: dict[str, Union[str, list[str]]] = {}

    def plain(self) -> str:
        return _fill(self, lambda s: s)


class TypeResult(Strict):
    id: str
    type: QType
    title: str                               # key in TITLES
    after_follow_up: bool = False
    one_differs: bool = False
    lines: list[Line]


    def heading(self) -> str:
        return f"{TYPE_WORDS[self.type]}: {TITLES[self.title]}{AFTER_FOLLOW_UP if self.after_follow_up else ''}{ONE_DIFFERS if self.one_differs else ''}."


class TopicResult(Strict):
    topic: str
    name: str
    results: list[TypeResult]


class ScopeShown(Strict):
    topic: str
    name: str
    roles: list[Role]
    share: Optional[Literal["alone", "shared"]] = None


class Report(Strict):
    author: str
    manuscript: str
    graph_reviewed: bool
    awaiting: bool = False                   # no reply yet: everything below is empty
    scope: Optional[list[ScopeShown]] = None # None: there is no record
    scope_left: bool = False                 # every declared topic left during the interview
    outcomes: list[Outcome] = []
    showed: list[TopicResult] = []
    not_covered: list[Line] = []
    not_established: list[Line] = []
    compared_note: str = ""                  # key in TEXT; empty if no full-paper check belongs to this report
    compared: list[Line] = []
    about_manuscript: list[Line] = []
    turns: int = 0
    counted: int = 0
    shown_limit: int = Field(0, ge=0)
    end: list[str] = []                      # keys in TEXT


# ---------- what happened ----------

def _flat(s: str) -> str:
    return " ".join(s.split())


def _checked(record: Record) -> Record:
    """What append() already guarantees (V12), made sure of again.

    A reading whose quotation is missing, or is not in that answer, is thrown away (R8). An open item counts as
    checked only if the answer matched something on the sealed checklist.
    """
    changes = [e for e in record.events if e.event == "scope_changed"]
    items = {i.id: i for c in [*record.checklists, *(c for e in changes for c in e.checklists)] for i in c.items}

    def settle(r: Reading) -> Reading:
        i = items[r.item]
        unproven = r.result == "met_checked" and i.kind == "open" and not any(m in i.matches for m in r.matched)
        return r.model_copy(update={"result": "met_unchecked"}) if unproven else r

    def ok(r: Reading, text: str) -> bool:
        if r.quote is None or not r.quote.strip():
            return r.result not in (*MET, "differs")
        return _flat(r.quote) in _flat(text)
    return record.model_copy(update={"events": [
        e.model_copy(update={"readings": [settle(r) for r in e.readings if ok(r, e.text)]}) if e.event == "replied" else e
        for e in record.events]})


def _roles(e: ScopeEntry) -> set[Role]:
    return {r for r in e.roles if r != "reviewed" or e.discuss}


class _Interview:
    """The record, read once, with the few lookups that outcomes and sentences share."""

    def __init__(self, record: Record):
        record = _checked(record)
        self.f: Facts = facts(record)
        changes = [e for e in record.events if e.event == "scope_changed"]
        # Declared order, never the order of importance (T9).
        self.topics = list(dict.fromkeys(e.topic for e in [*record.scope, *(c.entry for c in changes)] if in_scope(e)))
        self.rankings: list[TopicRank] = [*record.ranking, *(r for c in changes for r in c.ranking)]
        self.checklists: list[Checklist] = [*record.checklists, *(k for c in changes for k in c.checklists)]
        self.answered = any(t.reply for t in self.f.turns)
        reason = self.f.closed.reason if self.f.closed else None
        self.stopped = reason == "system_unavailable" or self.f.paused == "system"      # 10.5, "Pausing"
        if self.stopped and reason == "author_stopped":
            reason = "system_unavailable"
        self.end = reason or "open"
        self._find_withdrawn(record, changes)

    def _find_withdrawn(self, record: Record, changes: list):
        """T4: statements and types that left because the author dropped a role. Nothing negative is said about them.

        The focus of another topic can change too (I9), so every ranked topic is looked at.
        CAREFUL: every earlier focus of the topic is withdrawn, because the record does not say which role each one needed.
        """
        self.gone_foci, self.gone_types = defaultdict(set), defaultdict(set)
        foci, types = defaultdict(set), defaultdict(set)
        roles = {e.topic: _roles(e) for e in record.scope}
        now: dict[str, TopicRank] = {}
        for entry, ranking in [(None, record.ranking), *((c.entry, c.ranking) for c in changes)]:
            new = {r.topic: r for r in ranking}
            if entry:
                if roles.get(entry.topic, set()) - _roles(entry):
                    for t in foci:
                        if t == entry.topic or t not in new or t not in now or new[t].focus != now[t].focus:
                            self.gone_foci[t] |= foci[t]
                            self.gone_types[t] |= types[t]
                roles[entry.topic] = _roles(entry)
            for t, r in new.items():
                foci[t].add(r.focus)
                types[t] |= set(r.types)
                self.gone_foci[t].discard(r.focus)
                self.gone_types[t] -= set(r.types)
            now = new

    def gone(self, topic: str, type: QType, focus: Optional[str]) -> bool:
        return topic not in self.f.scope or type in self.gone_types[topic] or focus in self.gone_foci[topic]

    def item_gone(self, item: Item, topic: str) -> bool:
        return all(self.gone(topic, item.type, c.focus) for c in self.checklists if c.topic == topic and item.id in [i.id for i in c.items])

    def types_now(self, topic: str) -> list[QType]:
        return next((r.types for r in self.f.ranking if r.topic == topic), []) if topic in self.f.scope else []

    def types(self, topic: str) -> list[QType]:
        """Types in scope now, then types that were in scope or asked before."""
        before = [y for r in self.rankings if r.topic == topic for y in r.types]
        asked = [t.asked.type for t in self.f.about(topic) if t.asked.type]
        return list(dict.fromkeys([*self.types_now(topic), *before, *asked]))

    def asks(self, topic: str, type: QType) -> list[Turn]:
        """"Not my part" takes the question back, so it does not count as asked (V5).

        Questions about a withdrawn statement are left out if the type was asked again about another one.
        """
        asked = [t for t in self.f.about(topic, type) if t.kind != "not_my_part"]
        return [t for t in asked if t.checklist and not self.gone(topic, type, t.checklist.focus)] or asked

    def replies(self, topic: str, type: QType) -> list[Turn]:
        return [t for t in self.asks(topic, type) if t.kind not in (None, "rephrase")]

    def follow_ups(self, topic: str, type: QType) -> set[int]:
        """Turns that asked a follow-up, also when it was asked again in other words."""
        found, on = set(), False
        for t in self.f.about(topic, type):
            on = t.asked.move == "probe" or (on and t.asked.move in ("ask_again", "rephrase"))
            if on:
                found.add(t.asked.turn)
        return found & {t.asked.turn for t in self.asks(topic, type)}

    def judged_by(self, topic: str, type: QType) -> tuple[Optional[Checklist], list[Item]]:
        """T4: the newest checklist for the statement the type was last asked about; the current one if it never was."""
        asked = self.replies(topic, type) or self.asks(topic, type)
        mine = [c for c in self.checklists if c.topic == topic]
        if asked:
            c = asked[-1].checklist
            mine = [x for x in mine if c and x.focus == c.focus]
        elif type in self.types_now(topic):
            c, mine = self.f.checklists.get(topic), []
        else:
            c = None
        c = next((x for x in reversed(mine) if any(i.type == type for i in x.items)), c)
        return c, [i for i in c.items if i.type == type] if c else []

    def readings(self, turn: Turn, topic: str, type: QType) -> list[Reading]:
        return [r for r in (turn.reply.readings if turn.reply else [])
                if self.f.items[r.item].topic == topic and self.f.items[r.item].item.type == type]

    def unclear_turns(self, item: Item, topic: str) -> list[int]:
        """Turns where the system could not tell, or did not read the answer for this item."""
        found = {n for n, r in self.f.items[item.id].history if r.result == "undetermined"}
        for t in self.replies(topic, item.type):
            due = t.kind == "answer" or (t.kind == "wrong_question" and t.reply.text.strip())
            if due and t.checklist and item.id in [i.id for i in t.checklist.items] \
                    and item.id not in [r.item for r in t.reply.readings]:
                found.add(t.asked.turn)
        return sorted(found)


# ---------- outcomes (12.1) ----------

def outcomes(record: Record) -> list[Outcome]:
    """One for each topic and type that is or was in scope. Empty if there is no reply yet (T2)."""
    v = _Interview(record)
    return [_outcome(v, t, y) for t in v.topics for y in v.types(t)] if v.answered else []


def _outcome(v: _Interview, topic: str, type: QType) -> Outcome:
    asks, replies, follow_ups = v.asks(topic, type), v.replies(topic, type), v.follow_ups(topic, type)
    checklist, items = v.judged_by(topic, type)
    status = {i.id: v.f.items[i.id] for i in items}
    o = Outcome(id=f"{topic}.{type}", topic=topic, type=type, outcome="not_asked", turns=[t.asked.turn for t in asks],
                focus=checklist.focus if checklist else None)
    mine = [t.asked.turn for t in replies]
    gone = v.gone(topic, type, o.focus)
    for i, s in status.items():
        results = {r.result for _, r in s.history}
        if s.met:
            (o.checked if s.reading.result == "met_checked" else o.unchecked).append(i)
        elif gone:
            continue                         # T4, T6: only what was shown stays
        elif "differs" in results:           # also if a later answer said nothing about it: "not shown" would take a side (T1)
            o.differs.append(i)
        elif v.unclear_turns(s.item, topic):
            o.unclear.append(i)
        elif "restates" in results:
            o.restated.append(i)
        elif any(r.result == "not_shown" and n in mine for n, r in s.history):
            o.not_given.append(i)
    met = o.checked + o.unchecked
    last = replies[-1].kind if replies else None
    said = [r for t in v.f.turns for r in v.readings(t, topic, type)]
    conflicts = {r.item for r in said if r.result == "differs" and not v.item_gone(v.f.items[r.item].item, topic)}
    same_focus = {i.id for c in v.checklists if (c.topic, c.focus) == (topic, o.focus) for i in c.items}

    if items and len(met) == len(items):
        o.outcome = "demonstrated" if o.checked else "reasoning_given"
    elif gone and not (met and replies):
        o.outcome = "not_in_scope"
    elif not replies:
        # CAREFUL: the flowchart says "asked, some items met: partly demonstrated", also if nobody answered the
        # question. Here a type counts as asked only once it has a reply.
        o.outcome = "not_established" if v.stopped else "not_answered" if asks else "not_asked"
    elif met:
        o.outcome = "partly_demonstrated"
    elif conflicts & same_focus:
        o.outcome = "differs"
    elif last == "skip":
        o.outcome = "declined"
    elif last == "wrong_question":
        o.outcome = "disputed"
    elif last == "dont_know":
        o.outcome = "not_shown"              # T8
    elif last == "answer" and any(r.result != "undetermined" for r in v.readings(replies[-1], topic, type)):
        o.outcome = "not_shown"
    else:
        o.outcome = "not_established"

    done = bool(items) and len(met) == len(items)
    notes = {
        "after_follow_up": done and max(s.turn for s in status.values()) in follow_ups,
        "part_not_checked": bool(o.checked and o.unchecked),
        "nothing_checked": o.outcome == "partly_demonstrated" and not o.checked,
        # CAREFUL: 12.1 gives this note only when the turns ran out. It is true, and fair to the author, whenever
        # something is missing and no follow-up was asked, so it is always given, without a reason.
        "no_follow_up": o.outcome in ("partly_demonstrated", "differs", "not_shown") and last == "answer" and not follow_ups
                        and not gone,
        "follow_up_declined": not done and not gone and last == "skip" and mine[-1] in follow_ups,
        "also_mentioned": o.outcome not in SHOWN and any(r.result in MET for r in said),
        "restated": bool(o.restated),
        "differs": bool(conflicts),
        "did_not_know": not done and not gone and last == "dont_know",
        "disputed": not gone and any(t.kind == "wrong_question" for t in replies),
    }
    o.notes = [k for k, yes in notes.items() if yes]
    return o


# ---------- sentences ----------

def build_report(graph: Graph, author: str, record: Optional[Record] = None, check: Union[PaperCheck, Literal["waiting", "failed"], None] = None) -> Report:
    """`check`: the full-paper check, or why there is none yet. Without it, the report only says what the interview itself could confirm."""
    if record and (record.author != author or record.manuscript != graph.title):
        raise ValueError("this record belongs to another author or another manuscript")
    rep = Report(author=author, manuscript=graph.title, graph_reviewed=graph.reviewed_by_person, awaiting=True)
    if record is None:
        return rep
    v = _Interview(record)
    names = {t.id: t.name for t in graph.topics}
    rep.scope = [ScopeShown(topic=t, name=names[t], roles=v.f.scope[t].roles, share=v.f.scope[t].share)
                 for t in v.topics if t in v.f.scope]
    rep.scope_left = not rep.scope and bool(v.f.left)
    if not v.answered:
        return rep
    rep.awaiting = False
    points = _points(v, check) if isinstance(check, PaperCheck) else []
    rep.outcomes = outcomes(record)
    for t in v.topics:
        mine = [o for o in rep.outcomes if o.topic == t]
        if blocks := [b for o in mine if (b := _block(v, graph, o, points))]:
            rep.showed.append(TopicResult(topic=t, name=names[t], results=blocks))
        rep.not_covered += _not_covered(v, names[t], t, mine)
        rep.not_established += _not_established(v, names[t], t, mine)
    discussed = [(t.asked.topic, t.checklist.focus) for t in v.f.turns if t.checklist and t.kind not in (None, "not_my_part")]
    discussed = list(dict.fromkeys(discussed))
    if discussed:
        one = len(discussed) == len({t for t, _ in discussed})
        rep.not_covered.append(Line(id="one_statement", say="one_statement" if one else "one_at_a_time"))
    rep.not_established += [_unreadable(v, t) for t in v.f.turns if t.kind == "unreadable"]
    rep.not_established.sort(key=lambda x: x.turns[:1] or [10**6])       # in turn order, then lines with no turn
    if v.stopped and not (v.f.closed and v.f.closed.reason == "nothing_left"):
        rep.not_established.append(Line(id="extend", say="extend"))
    if check:
        rep.compared, rep.compared_note = _compared(points), f"compared_{check}" if isinstance(check, str) else "compared_intro" if points else "compared_nothing"
    rep.about_manuscript = _about_manuscript(graph, discussed, _reasons_in_paper(v, points))
    rep.turns, rep.counted, rep.shown_limit = len(v.f.turns), v.f.used, current_limit(record)
    rep.end = [f"end_{v.end}"] + (["optional"] if any(t.asked.topic is None and t.reply for t in v.f.turns) else [])
    return rep


def _line(o: Outcome, say: str, turns=(), **values) -> Line:
    parts = [o.id, say, *(f"t{n}" for n in turns)]
    return Line(id=".".join(parts), say=say, turns=list(turns), values=values)


def _quotes(readings: list[Reading]) -> list[str]:
    """T3: no repeats, and none inside a longer one from the same turn."""
    found: dict[str, str] = {}
    for r in readings:
        if r.result in MET:
            found.setdefault(_flat(r.quote), r.quote)
    return [quote for flat, quote in found.items() if not any(flat != other and flat in other for other in found)]


def _block(v: _Interview, graph: Graph, o: Outcome, points: list[Point] = ()) -> Optional[TypeResult]:
    """What the author said about one type. None if there is nothing to put under this heading."""
    if o.outcome in SHOWN:
        title = "partly_unchecked" if "nothing_checked" in o.notes else o.outcome
    elif "also_mentioned" in o.notes:
        title = TOUCHED.get(o.outcome, "also_mentioned")
    elif o.outcome == "not_in_scope":
        return None
    elif "disputed" in o.notes:
        title = "disputed_first"
    elif "differs" in o.notes:
        title = TOUCHED.get(o.outcome, "also_mentioned")
    else:
        return None
    _, items = v.judged_by(o.topic, o.type)
    item = {i.id: i for i in items}
    labels = lambda ids: [item[i].label for i in ids]
    current = v.f.checklists.get(o.topic)
    old_items = {i.id for c in v.checklists if c.topic == o.topic for i in c.items} \
        - {i.id for c in v.checklists if current and c.topic == o.topic and c.focus == current.focus for i in c.items}
    lines, earlier, shown_before = [], [], False
    for t in v.f.turns:
        n, readings = t.asked.turn, v.readings(t, o.topic, o.type)
        own = t.asked.topic == o.topic and t.asked.type == o.type
        quotes, before = _quotes(readings), len(lines)
        kept = [r for r in readings if not v.item_gone(v.f.items[r.item].item, o.topic)]      # T4: the rest only if it was shown
        if own and v.gone(o.topic, o.type, t.checklist.focus if t.checklist else None):
            say = "answered" if quotes else None
        else:
            say = own and _own_turn(t, readings, quotes, shown_before, o)
        if say:
            said = [t.reply.text] if say == "disputed_said" else quotes
            lines.append(_line(o, say, [n], question=t.asked.text, **({"answers": said} if said else {})))
        elif quotes:
            lines.append(_line(o, "offered", [n], answers=quotes))
        if own and t.reply and _needs_full(v, t, say, kept, quotes):
            lines.append(_line(o, "full_answer", [n], answers=[t.reply.text]))
        for r in kept:
            if r.result == "differs":
                lines.append(_differs(graph, o, v.f.items[r.item].item, n, r))
        if o.outcome in SHOWN and (again := [r.item for r in kept if r.result == "restates" and not v.f.items[r.item].met]):
            lines.append(_line(o, "restated", [n], items=[v.f.items[i].item.label for i in again]))
        shown_before = shown_before or bool(quotes)
        if len(lines) > before and current and ((own and t.checklist and t.checklist.focus != current.focus)
                                                or any(r.item in old_items for r in readings)):
            earlier.append(n)
    met = {i: v.f.items[i].reading for i in o.checked}
    lines += [_line(o, say, **values) for say, values in _agreement(graph, item, met)]
    beside = [_beside(v, points, i) for i in o.unchecked]
    if o.unchecked and all(beside):          # every part we could not confirm was looked for in the full paper, and is listed there
        if title in ("reasoning_given", "partly_unchecked"):
            nowhere = all(p.result == "not_found" for ps in beside for p in ps)
            title = ("reasoning_" if title == "reasoning_given" else "partly_") + ("not_found" if nowhere else "compared")
    elif (o.outcome == "reasoning_given" or title == "partly_unchecked") and "differs" not in o.notes:
        focus = graph.node(o.focus)
        none = o.type == "justify" and focus.reason is not None and not focus.reason.stated
        lines.append(_line(o, "no_reason" if none else "no_comparison"))
    elif o.unchecked and o.outcome in SHOWN:
        lines.append(_line(o, "part_unchecked", items=labels(o.unchecked)))
    if o.not_given and o.outcome in SHOWN:
        lines.append(_line(o, "not_given", items=labels(o.not_given)))
    if earlier:
        lines.append(_line(o, "earlier_focus", earlier))
    return TypeResult(id=o.id, type=o.type, title=title, after_follow_up="after_follow_up" in o.notes,
                      one_differs=title != "differs" and any(x.say in ("differs", "differs_unquoted") for x in lines), lines=lines)


def _own_turn(t: Turn, readings: list[Reading], quotes: list[str], shown_before: bool, o: Outcome) -> Optional[str]:
    """The sentence for a turn that asked this type. A skip or a system failure belongs under another heading."""
    if t.kind == "wrong_question":
        return "disputed_said" if t.reply.text.strip() else "disputed"
    if quotes:
        return "answered"
    if t.kind == "dont_know":
        return "did_not_know"
    if t.kind != "answer" or all(r.result == "undetermined" for r in readings):
        return None
    read = {r.item for r in readings if r.result == "not_shown"}
    if read == {r.item for r in readings} and not o.unclear and set(o.not_given) <= read:
        return "nothing_further" if shown_before else "nothing"
    return "asked_only"


def _needs_full(v: _Interview, t: Turn, say: Optional[str], kept: list[Reading], quotes: list[str]) -> bool:
    """T3: where the report says something was not in an answer, the reader can check the whole answer."""
    negative = say in ("nothing", "nothing_further", "asked_only", "did_not_know") \
        or (say != "disputed_said" and any(r.result in ("not_shown", "restates") and not v.f.items[r.item].met for r in kept))
    bare = lambda s: _flat(s).rstrip(".!? ")
    return negative and bool(t.reply.text.strip()) and bare(t.reply.text) not in [bare(q) for q in quotes]


def _differs(graph: Graph, o: Outcome, item: Item, turn: int, r: Reading) -> Line:
    """Both sides. The manuscript's side must be part of a checked quotation in the graph (R8)."""
    anchors = [a.quote for n in graph.nodes for a in n.anchors]
    paper = r.manuscript_quote if r.manuscript_quote and r.manuscript_quote.strip() \
        and any(_flat(r.manuscript_quote) in _flat(a) or _flat(a) in _flat(r.manuscript_quote) for a in anchors) else None
    extra = {"manuscript_quote": [paper]} if paper else {}
    x = _line(o, "differs" if paper else "differs_unquoted", [turn], items=[item.label], answers=[r.quote], **extra)
    return x.model_copy(update={"id": f"{x.id}.{item.id}"})


def _agreement(graph: Graph, item: dict[str, Item], met: dict[str, Reading]) -> list[tuple[str, dict]]:
    """What confirmed the answer. "statement" is used only if nothing more specific did.

    CAREFUL: a match that is not on the sealed checklist, or a swap that a model only reasoned about (R5), gives no line.
    """
    found, general = [], False
    for m in [m for i, r in met.items() for m in r.matched if m in item[i].matches]:
        node = graph.node(m.node)
        if m.alternative is not None:
            swap = node.alternatives[m.alternative]
            if swap.basis != "reasoned":
                say = "calculation" if swap.basis == "calculated" else "reported"
                found.append((say, {"figures": swap.figures}) if swap.figures else (f"{say}_plain", {}))
        elif node.type == "Limitation":
            found.append(("limit", {}))
        else:
            general = True
    found = [x for i, x in enumerate(found) if x not in found[:i]]
    return found or ([("statement", {})] if general else [])


def _not_covered(v: _Interview, name: str, topic: str, mine: list[Outcome]) -> list[Line]:
    if topic in v.f.left:                    # T6: one line
        turn = v.f.left[topic]
        return [Line(id=f"{topic}.left", say="left" if turn else "left_no_turn", turns=[turn] if turn else [], values={"topic": name})]
    if not mine:
        return [Line(id=f"{topic}.no_question", say="no_question", values={"topic": name})]
    if all(o.outcome == "not_asked" for o in mine):
        return [Line(id=f"{topic}.not_asked", say="topic_not_asked", values={"topic": name})]
    lines = []
    for o in mine:
        gone = v.gone(topic, o.type, o.focus)
        add = lambda say, turns=(): lines.append(_line(o, say, turns, topic=name, type=TYPE_WORDS[o.type]))
        asks, replies = v.asks(topic, o.type), v.replies(topic, o.type)
        finished = o.outcome in ("demonstrated", "reasoning_given")
        if o.outcome in ("not_asked", "not_in_scope"):
            add(o.outcome)
        elif not finished and not gone and replies and replies[-1].kind == "skip":
            add("follow_up_declined" if "follow_up_declined" in o.notes else "declined", [replies[-1].asked.turn])
        if asks and asks[-1].kind in (None, "rephrase") and not finished and not gone and not v.stopped:
            add("not_answered", [asks[-1].asked.turn])
        if "no_follow_up" in o.notes:
            add("no_follow_up")
    return lines


def _not_established(v: _Interview, name: str, topic: str, mine: list[Outcome]) -> list[Line]:
    if topic in v.f.left:
        return []
    lines = []
    cut = [o for o in mine if v.stopped and o.outcome == "not_established" and not v.replies(topic, o.type)]
    if cut and len(cut) == len(mine):
        return [Line(id=f"{topic}.stopped", say="topic_stopped", values={"topic": name})]
    for o in mine:
        words = {"topic": name, "type": TYPE_WORDS[o.type]}
        if o in cut:
            lines.append(_line(o, "type_stopped", **words))
        elif o.outcome == "not_established":
            lines += [_line(o, "unread", [t.asked.turn], question=t.asked.text) for t in v.replies(topic, o.type)
                      if t.kind == "answer" and all(r.result == "undetermined" for r in v.readings(t, topic, o.type))]
            lines.append(_line(o, "type_not_established", **words))
            continue
        if v.gone(topic, o.type, o.focus) or o.outcome in ("demonstrated", "reasoning_given"):
            continue
        if v.stopped and o not in cut and v.asks(topic, o.type) and v.asks(topic, o.type)[-1].kind in (None, "rephrase"):
            lines.append(_line(o, "cut_off", [v.asks(topic, o.type)[-1].asked.turn], **words))
        if o.unclear and o.outcome in SHOWN:
            items = [v.f.items[i].item for i in o.unclear]
            turns = sorted({n for i in items for n in v.unclear_turns(i, topic)})
            lines.append(_line(o, "unclear", turns, items=[i.label for i in items], **words))
    return lines


def _unreadable(v: _Interview, t: Turn) -> Line:
    n = t.asked.turn
    later = [x for x in v.f.about(t.asked.topic, t.asked.type) if x.asked.turn > n]
    again = bool(later) and later[0].asked.move == "ask_again"
    return Line(id=f"unreadable.t{n}", say="unreadable_again" if again else "unreadable", turns=[n], values={"question": t.asked.text})


# ---------- the full-paper check (12.4) ----------

ORDER = ("not_found", "different", "part", "unclear", "same")        # what the paper does not say comes first


def _points(v: _Interview, check: PaperCheck) -> list[Point]:
    """Without topics that the author took out of their scope, and only words that are really in that answer (R8)."""
    turns = {t.asked.turn: t for t in v.f.turns if t.reply and t.asked.topic in v.f.scope}
    return [p for p in check.points if p.turn in turns and _flat(p.quote) in _flat(turns[p.turn].reply.text)]


def _beside(v: _Interview, points: list[Point], item: str) -> list[Point]:
    """The points that share words with the answer that met this item."""
    s = v.f.items[item]
    answer = _flat(next(t.reply.text for t in v.f.turns if t.asked.turn == s.turn))
    span = lambda q: (answer.find(_flat(q)), answer.find(_flat(q)) + len(_flat(q)))
    a, b = span(s.reading.quote)
    return [p for p in points if p.turn == s.turn for x, y in [span(p.quote)] if x < b and a < y]


def _compared(points: list[Point]) -> list[Line]:
    """One line for each turn and result. With the paper's words, one line for each point, so that a reader can check it."""
    lines = []
    for result in ORDER:
        mine, groups = [p for p in points if p.result == result], {}
        for n, p in enumerate(mine):
            page = f"page {p.paper.page}" if p.paper and p.paper.page else "page not known"
            groups.setdefault((p.turn, page if p.paper else "", n if p.paper else 0), []).append(p)
        for n, ((turn, page, _), ps) in enumerate(groups.items(), 1):
            values = {"answers": list(dict.fromkeys(p.quote for p in ps))} | ({"page": page} if page else {}) \
                | ({"manuscript_quote": [ps[0].paper.quote]} if ps[0].paper else {})
            lines.append(Line(id=f"paper.{result}.t{turn}.{n}", say="paper_none_found" if result == "not_found" and len(values["answers"]) > 1 else f"paper_{result}", turns=[turn], values=values))
    return lines


def _reasons_in_paper(v: _Interview, points: list[Point]) -> set[str]:
    """Statements whose reason the graph lacks, but the full paper gives after all. "We did not find a stated reason" would be false."""
    return {c.focus for c in v.checklists for i in c.items if i.type == "justify" and "reason" in i.label and v.f.items[i.id].met
            and any(p.result == "same" for p in _beside(v, points, i.id))}


def _about_manuscript(graph: Graph, discussed: list[tuple[str, str]], reasons: set[str] = frozenset()) -> list[Line]:
    """T7. Never worded as a fault of the author."""
    lines = []
    for topic, focus in discussed:
        node = graph.node(focus)
        if node.reason and not node.reason.stated and focus not in reasons:
            say, phrase = ("reason_not_found", node.phrase_ing) if node.phrase_ing else ("reason_not_found_text", node.text)
            lines.append(Line(id=f"manuscript.{topic}.{focus}", say=say, values={"phrase": phrase}))
    opened = {n for topic, _ in discussed for n in graph.topic(topic).nodes}
    return lines + [Line(id=f"manuscript.inconsistency.{i}", say="inconsistency", values={"phrase": x.text})
                    for i, x in enumerate(graph.inconsistencies, 1) if opened & set(x.nodes)]


# ---------- formatting ----------

QUOTED = ("answers", "manuscript_quote")     # values that are quotations, so they get quotation marks


def _fill(line: Line, clean) -> str:
    def words(key, value):
        if isinstance(value, str):
            return clean(value)
        return "; ".join(f'"{clean(x)}"' if key in QUOTED else clean(x) for x in value)
    n = [str(x) for x in line.turns]
    turns = "turn " + n[0] if len(n) == 1 else "turns " + ", ".join(n[:-1]) + " and " + n[-1] if n else ""
    return TEXT[line.say].format(turns=turns, **{k: words(k, x) for k, x in line.values.items()})


def _safe(s: str) -> str:
    """Show the same characters, but never as markdown, HTML, a new line or reordered text."""
    s = _flat(re.sub("[\x00-\x08\x0e-\x1b\x7f\u200e\u200f\u202a-\u202e\u2066-\u2069]", "", s))
    s = re.sub(r'([\\`*_<>\[\]#&~$|"])', r"\\\1", s)
    s = re.sub(r"^([-+])(?=\s|$)", r"\\\1", s)
    return re.sub(r"^(\d+)([.)])(?=\s|$)", r"\1\\\2", s)


def to_markdown(report: Report) -> str:
    r, say = report, lambda key, **values: TEXT[key].format(**values)
    out = ["# " + say("title", author=_safe(r.author)),
           say("header_reviewed" if r.graph_reviewed else "header", manuscript=_safe(r.manuscript))]
    if r.scope is not None:
        shown = [f"{_safe(s.name)} ({', '.join([*(ROLE_WORDS.get(x, x) for x in s.roles), *([s.share] if s.share else [])])})."
                 for s in r.scope]
        out.append(f"**{say('scope')}** " + (" ".join(shown) or say("scope_left" if r.scope_left else "no_scope")))
    if r.awaiting:
        return "\n\n".join([*out, say("awaiting")]) + "\n"
    bullets = lambda lines: "\n".join("- " + _fill(x, _safe) for x in lines)
    out.append("## " + say("showed"))
    if not r.showed:
        out.append(say("nothing_to_show"))
    for t in r.showed:
        out.append("### " + _safe(t.name))
        out.append("\n".join(
            f"- **{b.heading()}**"
            + "".join("\n  - " + _fill(x, _safe) for x in b.lines) for b in t.results))
    for key, lines in (("not_covered", r.not_covered), ("not_established", r.not_established), ("compared", r.compared), ("about_manuscript", r.about_manuscript)):
        intro = say("intro") if key == "not_covered" else say(r.compared_note) if key == "compared" and r.compared_note else ""
        if lines or key == "compared" and intro:
            out += ["## " + say(key), *filter(None, [intro, bullets(lines)])]
    count = say("count_one" if r.turns == 1 else "count", total=r.turns, counted=r.counted, limit=r.shown_limit)
    out += ["---", " ".join([count, *(say(k) for k in r.end)])]
    return "\n\n".join(out) + "\n"
