"""Shared data formats (design spec 5-12). Every other module reads and writes these and nothing else.

Change this file only together with docs/interfaces.md: all parts depend on it.
"""
from __future__ import annotations

import hashlib
import json
from typing import Annotated, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator

NodeType = Literal["Question", "Claim", "Evidence", "Decision", "Procedure", "Condition", "Limitation", "Concept"]
Facet = Literal["framed", "designed", "carried_out", "analysed"]
Role = Literal["framed", "designed", "carried_out", "analysed", "supervised", "wrote", "reviewed"]
QType = Literal["explain", "justify", "critique"]
Effect = Literal["Critical", "Supporting", "Contextual", "Unknown"]
Tier = Literal["P1", "P2", "P3", "P4", "Unknown"]
Weight = Literal["headline", "secondary", "minor"]
Place = Literal["title", "abstract", "contributions", "conclusion"]
SwapEffect = Literal["reverses", "removes", "weakens", "strengthens", "unchanged", "unknown"]

NEVER_IN_GROUPS = ("Limitation", "Concept", "Question")


class Strict(BaseModel):
    """Unknown fields are errors, so a misspelt field is found at once."""
    model_config = ConfigDict(extra="forbid")


# ---------- manuscript graph (spec 5-7) ----------

class Anchor(Strict):
    page: Optional[int] = Field(ge=1)        # None: we do not know where the pages of this paper begin
    kind: Literal["text", "table_cell", "figure", "equation"] = "text"
    quote: str


class Checks(Strict):
    quote_found: bool = True
    meaning: Literal["confirmed", "unclear", "rejected"] = "confirmed"


class Defensible(Strict):
    value: Literal["yes", "no", "disputed"]
    by: Literal["paper", "reader", "organiser"]
    why: str


class Alternative(Strict):
    text: str
    basis: Literal["calculated", "reported", "reasoned"]
    effect_on: str
    effect: SwapEffect
    working: Optional[str] = None
    figures: Optional[str] = None            # short result for the report, e.g. "81.6% and 90%"
    defensible: Optional[Defensible] = None  # missing means nobody has judged it; treated like "yes"


class RemovalResult(Strict):
    claim: str
    effect: Literal["Critical", "Supporting", "Contextual"]
    basis: Literal["calculated", "reported"]


class Reason(Strict):
    """Whether the paper says why a choice was made."""
    stated: bool
    quote: Optional[str] = None


class Node(Strict):
    id: str
    type: NodeType
    subtype: Optional[str] = None
    facets: list[Facet] = Field(min_length=1)
    text: str
    status: Literal["reported", "calculated", "inferred", "hypothetical", "unresolved"] = "reported"
    anchors: list[Anchor] = []
    checks: Checks = Checks()
    alternatives: list[Alternative] = []
    removal_results: list[RemovalResult] = []
    produced_by: Optional[str] = None        # Evidence only: the Procedure behind it
    attached_to: list[str] = []              # Limitations, Concepts, Questions, contradicting evidence
    places: list[Place] = []                 # Claims only: where the paper states it
    passing_mention: bool = False            # Claims only: mentioned in passing, so "minor"
    reason: Optional[Reason] = None          # Decisions and Conditions
    phrase_to: Optional[str] = None          # "count every assigned task"
    phrase_ing: Optional[str] = None         # "counting every assigned task"

    @property
    def cited(self) -> bool:
        """A result taken from another paper."""
        return self.type == "Evidence" and self.subtype == "citation"


class Group(Strict):
    id: str
    target: str                              # a node, or the parent group if nested
    operator: Literal["AND", "OR", "JOINT"]
    inputs: list[str] = Field(min_length=1)
    check: Literal["confirmed", "unclear"] = "confirmed"


class Edge(Strict):
    source: str
    relation: Literal["supports", "required_by", "sets_scope_of", "qualifies", "contradicts", "produces", "uses", "answers"]
    target: str


class Choice(Strict):
    """A key choice proposed by a model and checked against the graph (7.6)."""
    id: str
    order: int = Field(ge=1)
    choice: str
    link: Literal["calculated", "reported", "stated", "open", "rejected"]
    node: Optional[str] = None
    claim: Optional[str] = None
    quote: Optional[str] = None
    why: Optional[str] = None


class Topic(Strict):
    id: str
    name: str                                # neutral: authors see it before the interview (R7)
    pages: list[int] = []
    nodes: list[str] = Field(min_length=1)
    prominence: Literal["front", "heading", "body"] = "body"
    mentions: int = 0


class Inconsistency(Strict):
    """A place where the paper disagrees with itself, and the statements it touches."""
    text: str
    nodes: list[str] = Field(min_length=1)


class Graph(Strict):
    title: str
    authors: list[str] = []                              # as printed at the start of the paper. Empty: anonymous, or not found
    words: int = Field(ge=0)
    kinds: list[str] = ["empirical_quantitative"]
    reviewed_by_person: bool = False
    nodes: list[Node]
    groups: list[Group] = []
    edges: list[Edge] = []
    choices: list[Choice] = []
    topics: list[Topic]
    claim_weights: Optional[dict[str, Weight]] = None   # only to override the rule in 7.3
    inconsistencies: list[Inconsistency] = []

    def node(self, id: str) -> Node:
        return next(n for n in self.nodes if n.id == id)

    def topic(self, id: str) -> Topic:
        return next(t for t in self.topics if t.id == id)

    @model_validator(mode="after")
    def _consistent(self):
        errors = graph_errors(self)
        if errors:
            raise ValueError("; ".join(errors))
        return self


def _repeated(ids) -> list[str]:
    ids = list(ids)
    return sorted({i for i in ids if ids.count(i) > 1})


def graph_errors(g: Graph) -> list[str]:
    """Structural rules from 5.2 and 6.1. An empty list means the graph can be used."""
    E: list[str] = []
    N = {n.id: n for n in g.nodes}
    G = {x.id: x for x in g.groups}
    E += [f"id used twice: {i}" for i in _repeated([*(n.id for n in g.nodes), *(x.id for x in g.groups)])]
    E += [f"topic or choice id used twice: {i}" for i in _repeated(t.id for t in g.topics) + _repeated(c.id for c in g.choices)]
    claim = lambda i: i in N and N[i].type == "Claim"
    for n in g.nodes:
        if n.checks.meaning == "rejected" or not n.checks.quote_found:
            E.append(f"{n.id} failed a check, so it is held and does not belong in the graph")
        if n.produced_by is not None and (n.type != "Evidence" or n.produced_by not in N or N[n.produced_by].type != "Procedure"):
            E.append(f"{n.id}: produced_by is for Evidence and must name a Procedure")
        E += [f"{n.id}: attached to unknown id {a}" for a in n.attached_to if a not in N]
        E += [f"{n.id}: a swap must act on a Claim, not {a.effect_on}" for a in n.alternatives if not claim(a.effect_on)]
        E += [f"{n.id}: a removal result must name a Claim, not {r.claim}" for r in n.removal_results if not claim(r.claim)]
        if n.type != "Claim" and (n.places or n.passing_mention):
            E.append(f"{n.id}: places and passing_mention are for Claims")
    for i in _repeated(x.target for x in g.groups if x.target in N):
        E.append(f"{i} has more than one top group")
    for x in g.groups:
        if x.target in G:
            if x.id not in G[x.target].inputs:
                E.append(f"{x.id} is not an input of its parent {x.target}")
        elif x.target not in N:
            E.append(f"{x.id} has unknown target {x.target}")
        for i in x.inputs:
            if i in G:
                if G[i].target != x.id:
                    E.append(f"{x.id} uses group {i}, which belongs to {G[i].target}")
            elif i not in N:
                E.append(f"{x.id} has unknown input {i}")
            elif N[i].type in NEVER_IN_GROUPS or N[i].attached_to:
                E.append(f"{x.id}: {i} counts against a claim or explains it, so it cannot be in a group")
            elif N[i].status in ("hypothetical", "unresolved"):
                E.append(f"{x.id}: {i} is {N[i].status}, so it cannot be in a group")
    for e in g.edges:
        E += [f"edge to unknown id {i}" for i in (e.source, e.target) if i not in N]
    for c in g.choices:
        if c.link != "rejected" and (c.node not in N or not claim(c.claim)):
            E.append(f"choice {c.id} must name a statement and a Claim")
    E += [f"an inconsistency names unknown id {i}" for x in g.inconsistencies for i in x.nodes if i not in N]
    placed = [i for t in g.topics for i in t.nodes]
    E += [f"{i} is in more than one topic" for i in _repeated(placed)]
    E += [f"{i} is in no topic" for i in N if i not in placed]
    E += [f"a topic lists unknown id {i}" for i in dict.fromkeys(placed) if i not in N]
    E += [f"claim_weights names {i}, which is not a Claim" for i in (g.claim_weights or {}) if not claim(i)]
    if not E and (loop := _loop(g)):
        E.append("loop: " + " -> ".join(loop))
    return E


def _loop(g: Graph) -> Optional[list[str]]:
    """What each item depends on, through groups, produced_by and attached_to."""
    needs: dict[str, list[str]] = {}
    for x in g.groups:
        needs.setdefault(x.id, []).extend(x.inputs)
        if x.target not in {y.id for y in g.groups}:
            needs.setdefault(x.target, []).append(x.id)
    for n in g.nodes:
        needs.setdefault(n.id, []).extend([*([n.produced_by] if n.produced_by else []), *n.attached_to])
    done: set[str] = set()

    def walk(i: str, path: list[str]):
        if i in path:
            return path[path.index(i):] + [i]
        if i in done:
            return None
        for j in needs.get(i, []):
            if found := walk(j, path + [i]):
                return found
        done.add(i)
        return None
    return next((found for i in list(needs) if (found := walk(i, []))), None)


# ---------- importance (spec 7) ----------

class StatementImportance(Strict):
    node: str
    tier: Tier
    placed: int = Field(ge=1, le=4)          # where it is ordered; differs from tier only for Unknown
    effects: dict[str, Effect]               # claim -> effect of removing (or swapping) this statement
    flips: bool = False                      # a usable swap reverses or removes a claim
    choice: Optional[str] = None             # id of the checked choice about it


class TopicRank(Strict):
    topic: str
    tier: Tier
    placed: int = Field(ge=1, le=4)          # used for order and for the full share (10.3)
    focus: str                               # the statement the questions are about
    ask_how_obtained: bool = False           # focus is Evidence with no Procedure: ask how it was obtained, never its values
    types: list[QType]                       # in the order they are asked (9.1), limited by role (8.2)
    choice: Optional[str] = None


# ---------- scope and checklists (spec 8, 9) ----------

class ScopeEntry(Strict):
    topic: str
    roles: list[Role] = []                   # empty: not my part
    share: Optional[Literal["alone", "shared"]] = None
    discuss: bool = False                    # only "reviewed", but the author chose to discuss it


class Match(Strict):
    """Something in the graph that would confirm an answer."""
    node: str
    alternative: Optional[int] = None        # index into that node's alternatives


class Item(Strict):
    id: str
    type: QType
    kind: Literal["content", "open"]
    text: str                                # never shown to the author during the interview
    label: str                               # noun phrase for the report: "the size of the gap"
    basis: list[str] = []                    # content items: the statements that settle it
    matches: list[Match] = []                # open items


class Checklist(Strict):
    topic: str
    focus: str
    items: list[Item] = Field(min_length=1)
    question: Optional[str] = None           # the first Explain question. Its points were written for exactly this question.
    fingerprint: Optional[str] = None

    def compute(self) -> str:
        data = self.model_dump(exclude={"fingerprint"} | ({"question"} if self.question is None else set()))      # older records have no question
        return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

    def seal(self) -> "Checklist":
        return self.model_copy(update={"fingerprint": self.compute()})

    def intact(self) -> bool:
        return self.fingerprint == self.compute()


# ---------- interview (spec 10, 11) ----------

MoveName = Literal["ask", "probe", "ask_again", "rephrase", "re_ask", "experience", "reflection", "disclosure", "close"]
ReplyKind = Literal["answer", "dont_know", "skip", "not_my_part", "rephrase", "wrong_question", "unreadable"]
CloseReason = Literal["nothing_left", "limit_reached", "author_stopped", "scope_empty", "system_unavailable"]


class Settings(Strict):
    max_questions: int = Field(ge=5, le=30)
    exploratory: bool = False
    importance: bool = True                  # switches for experiments (spec 16)
    choices: bool = True
    followups: bool = True
    role_matching: bool = True
    neutral_topics: list[str] = []           # study setting: probes here ask only "anything to add?"


class Plan(Strict):
    total: int
    shares: dict[str, int]                   # full share of every topic in scope
    chosen: list[str]                        # topics guaranteed their full share, in rank order
    pool: int


class Reading(Strict):
    item: str
    result: Literal["met_checked", "met_unchecked", "restates", "not_shown", "differs", "undetermined"]
    quote: Optional[str] = None              # word for word from the answer (R8)
    matched: list[Match] = []
    manuscript_quote: Optional[str] = None   # for "differs"


class PaperWords(Strict):
    page: Optional[int] = None               # None: this paper was saved without its page breaks
    quote: str                               # word for word from the manuscript (R8)


class Point(Strict):
    """One thing an author said, compared with the whole text of the paper. It is about the paper and never changes an outcome."""
    turn: int = Field(ge=1)
    quote: str                               # word for word from the answer (R8)
    result: Literal["same", "part", "different", "not_found", "unclear"]
    paper: Optional[PaperWords] = None       # for "same", "part" and "different"


class PaperCheck(Strict):
    """Kept beside the record, not in it: the interview never reads it."""
    mark: str                                # the paper and the answers it was made from
    model: str
    points: list[Point] = []


class Asked(Strict):
    event: Literal["asked"] = "asked"
    turn: int = Field(ge=1)
    topic: Optional[str] = None              # None for exploratory questions
    move: MoveName
    type: Optional[QType] = None
    text: str
    neutral: bool = False


class Replied(Strict):
    event: Literal["replied"] = "replied"
    turn: int = Field(ge=1)
    reply: ReplyKind
    text: str = ""
    readings: list[Reading] = []
    new_choice: bool = False                 # exploratory answer mentions a choice not yet discussed
    dropped: list[Reading] = []              # readings refused by code, kept for the record


class ScopeChanged(Strict):
    """Confirmed by the author with a click. An entry with no roles means the topic leaves."""
    event: Literal["scope_changed"] = "scope_changed"
    entry: ScopeEntry                        # replaces this topic's entry, or adds a topic
    ranking: list[TopicRank]                 # every topic now in scope, best first
    checklists: list[Checklist] = []         # sealed; each replaces its topic's current checklist


class Paused(Strict):
    event: Literal["paused"] = "paused"
    by: Literal["author", "system"]


class Resumed(Strict):
    event: Literal["resumed"] = "resumed"


class Closed(Strict):
    event: Literal["closed"] = "closed"
    reason: CloseReason


Event = Annotated[Union[Asked, Replied, ScopeChanged, Paused, Resumed, Closed], Field(discriminator="event")]


class Record(Strict):
    """Everything needed to replay one interview. State is always worked out from this, never stored beside it."""
    author: str
    manuscript: str
    settings: Settings
    scope: list[ScopeEntry]                  # as confirmed at the start
    ranking: list[TopicRank]                 # topics in this author's scope, best first
    checklists: list[Checklist]
    plan: Plan
    shown_limit: int
    events: list[Event] = []


class Move(Strict):
    """What code decides to do next. rule is the number in 10.4."""
    move: MoveName
    rule: int = Field(ge=1, le=7)
    topic: Optional[str] = None
    type: Optional[QType] = None
    missing: list[str] = []                  # item ids; for wording code only, never shown
    neutral: bool = False
    offer_break: bool = False
    close_reason: Optional[CloseReason] = None
    not_chosen: list[str] = []               # moves that were possible but lost, for the record
