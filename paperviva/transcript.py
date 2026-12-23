"""Plain facts about a saved record, used by both the interview and the report.

Nothing here decides a move or an outcome. It only says what happened.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .model import Asked, Checklist, Closed, Item, QType, Reading, Record, Replied, ReplyKind, ScopeEntry, TopicRank

MET = ("met_checked", "met_unchecked")
FREE = ("not_my_part", "rephrase", "unreadable")      # replies that never use a question (10.5)
EXPLORATORY = ("experience", "reflection", "disclosure")


@dataclass
class Turn:
    asked: Asked
    reply: Optional[Replied] = None
    counted: bool = False
    checklist: Optional[Checklist] = None              # the topic's checklist when this was asked

    @property
    def kind(self) -> Optional[ReplyKind]:
        return self.reply.reply if self.reply else None


@dataclass
class ItemStatus:
    item: Item
    topic: str
    reading: Optional[Reading] = None                  # a met reading stays; otherwise the latest one
    turn: Optional[int] = None
    history: list[tuple[int, Reading]] = field(default_factory=list)

    @property
    def met(self) -> bool:
        return self.reading is not None and self.reading.result in MET


@dataclass
class Facts:
    scope: dict[str, ScopeEntry]                       # as it stands now; only topics with a role
    left: dict[str, Optional[int]]                     # topic that left -> turn of "not my part", if any
    ranking: list[TopicRank]
    checklists: dict[str, Checklist]                   # current one for each topic
    items: dict[str, ItemStatus]                       # every item of every checklist there has been
    turns: list[Turn] = field(default_factory=list)
    waiting: Optional[Asked] = None                    # asked, not yet answered
    awaiting_scope: bool = False                       # "not my part", and the author has not confirmed yet
    paused: Optional[str] = None
    closed: Optional[Closed] = None

    @property
    def used(self) -> int:
        return sum(t.counted for t in self.turns)

    def spent(self, topic: str) -> int:
        return sum(t.counted for t in self.turns if t.asked.topic == topic)

    def about(self, topic: str, type: Optional[QType] = None) -> list[Turn]:
        return [t for t in self.turns if t.asked.topic == topic and (type is None or t.asked.type == type)]

    def missing(self, topic: str, type: QType) -> list[str]:
        """Items of this type in the topic's current checklist that are not met yet."""
        return [i.id for i in self.checklists[topic].items if i.type == type and not self.items[i.id].met]


def in_scope(e: ScopeEntry) -> bool:
    return any(r != "reviewed" for r in e.roles) or ("reviewed" in e.roles and e.discuss)


def facts(record: Record) -> Facts:
    """Walk the events once, in order."""
    f = Facts({e.topic: e for e in record.scope if in_scope(e)}, {}, list(record.ranking), {}, {})

    def add(c: Checklist):
        f.checklists[c.topic] = c
        for i in c.items:
            f.items.setdefault(i.id, ItemStatus(i, c.topic))
    for c in record.checklists:
        add(c)
    for e in record.events:
        if e.event == "asked":
            f.turns.append(Turn(e, checklist=f.checklists.get(e.topic) if e.topic else None))
            f.waiting = e
        elif e.event == "replied":
            t = f.turns[-1]
            t.reply, f.waiting = e, None
            earlier = [x for x in f.turns[:-1] if x.kind == "wrong_question" and (x.asked.topic, x.asked.type) == (t.asked.topic, t.asked.type)]
            free = e.reply in FREE or (e.reply == "wrong_question" and not earlier)
            t.counted = t.asked.topic is not None and not free      # optional questions have no topic
            f.awaiting_scope = e.reply == "not_my_part"
            for r in e.readings:
                s = f.items[r.item]
                s.history.append((e.turn, r))
                if not s.met:
                    s.reading, s.turn = r, e.turn
        elif e.event == "scope_changed":
            k = e.entry.topic
            if in_scope(e.entry):
                f.scope[k] = e.entry
                f.left.pop(k, None)
            elif k in f.scope:
                del f.scope[k]
                last = f.turns[-1] if f.turns else None
                f.left[k] = last.asked.turn if f.awaiting_scope and last else None
            f.ranking, f.awaiting_scope = list(e.ranking), False
            for c in e.checklists:
                add(c)
        elif e.event == "paused":
            f.paused = e.by
        elif e.event == "resumed":
            f.paused = None
        elif e.event == "closed":
            f.closed = e
    return f
