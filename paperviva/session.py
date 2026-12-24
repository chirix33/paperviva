"""One author's interview on disk: the only place where a page's click becomes an event in the record.

Every step is saved before anything is shown. author_view() is all an author's page ever receives while the interview
runs (R7, V18): no tier, rule, checklist, plan or reason for closing.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from threading import RLock
from time import sleep
from typing import Optional

from .importance import may_ask, rank_topics
from .interview import allowed_replies, append, current_limit, make_plan, next_move, pause_due, recommended_max, shown_limit, start
from .llm import LimitReached, Unavailable
from .model import Asked, Checklist, Closed, Graph, Item, Paused, Record, Replied, Resumed, ScopeChanged, ScopeEntry, Settings, TopicRank
from .transcript import facts, in_scope

MINUTES_PER_QUESTION = 2                                  # a starting value, not a finding (10.3)
MAX_ANSWER = 5000                                         # characters
ROLES = {                                                 # 8.2
    "framed": "I shaped the question or idea", "designed": "I chose how it was done",
    "carried_out": "I did, built, collected or proved it", "analysed": "I worked out what the results mean",
    "supervised": "I guided this part", "wrote": "I drafted this part", "reviewed": "I only commented on or edited it",
}
BUTTONS = {"dont_know": "I don't know", "skip": "Skip", "not_my_part": "Not my part", "rephrase": "What do you mean?", "wrong_question": "This question is wrong"}


class Refused(Exception):
    """A message that is safe to show to the author."""


def _clean(text: str) -> str:
    """Without hidden characters that reverse the text after them on a page, and without broken halves of an emoji."""
    return re.sub("[\u202a-\u202e\u2066-\u2069]", "", text.encode("utf-16", "surrogatepass").decode("utf-16", "replace"))


def _asked_for(entry: ScopeEntry) -> list[str]:
    """The roles that lead to questions (8.2)."""
    return [r for r in entry.roles if r != "reviewed" or entry.discuss]


def replay(record: Record, graph: Graph) -> Record:
    """Build a saved record again from its events, so that a change made by hand is noticed."""
    r = start(record.author, graph, record.scope, record.ranking, record.checklists, record.settings)
    for e in record.events:
        r = append(r, e)
    if r != record:
        raise ValueError("the saved interview does not match its own events")
    return r


class Interview:
    def __init__(self, folder: Path, graph: Graph, helper):
        self.file, self.graph, self.helper, self.lock = folder / "interview.json", graph, helper, RLock()
        self.record: Optional[Record] = None
        self.checked: Optional[tuple[int, str]] = None    # the author was asked whether they meant a button (10.5)
        self.limit = False                                # the spending limit was reached. The organiser's page says what to do.
        self.damaged = False                              # a file is there, but it cannot be used. It is never overwritten.
        if self.file.exists():
            try:
                self.record = replay(Record.model_validate_json(self.file.read_text(encoding="utf-8")), graph)
            except Exception as e:                        # whatever is wrong with the file, the organiser must still get in
                self.damaged = True
                print(f"The saved interview in {self.file} could not be used: {type(e).__name__}: {e}", file=sys.stderr)

    @property
    def number(self) -> int:
        """Tells this interview from earlier ones in the folder, so that an old page cannot answer a new question."""
        return 1 + len(list(self.file.parent.glob("interview-old-*.json")))

    # ---------- saving ----------

    def _save(self, record: Record):
        self.file.parent.mkdir(parents=True, exist_ok=True)
        draft = self.file.with_suffix(".tmp")
        draft.write_text(record.model_dump_json(indent=1), encoding="utf-8")
        for wait in (.05, .1, .2, .4, 0):                 # all or nothing; on Windows a virus scanner can hold the file briefly
            try:
                os.replace(draft, self.file)
                break
            except PermissionError:
                if not wait:
                    raise                                 # the page says so, and nothing has changed
                sleep(wait)
        self.record = record

    def start_again(self):
        """The old interview is kept under a number. Nothing is deleted."""
        with self.lock:
            if self.file.exists():
                n = 1
                while (old := self.file.with_name(f"interview-old-{n}.json")).exists():
                    n += 1
                self.file.rename(old)
            self.record, self.damaged = None, False

    @property
    def finished(self) -> bool:
        return bool(self.record and facts(self.record).closed)

    # ---------- scope ----------

    def _settings(self) -> Settings:
        return Settings(max_questions=recommended_max(self.graph.words))

    def _ranking(self, entries: list[ScopeEntry]) -> list[TopicRank]:
        if {e.topic for e in entries} != {t.id for t in self.graph.topics} or len(entries) != len(self.graph.topics):
            raise Refused("Please go through every part once.")
        return rank_topics(self.graph, entries, self._settings())

    def _checklists(self, wanted: list, entries: list[ScopeEntry]) -> list[Checklist]:
        try:
            return self.helper.checklists(wanted, entries)
        except Unavailable as e:
            raise Refused(f"We cannot use the service that prepares the questions. Nothing was lost. {self._advice(e, 'try again')}") from e

    def _advice(self, e: Unavailable, then: str) -> str:
        print(f"the AI service cannot be used: {e}", file=sys.stderr)
        self.limit = isinstance(e, LimitReached)
        return f"Please tell the organiser. After that, {then}." if self.limit else f"Please wait a few minutes, then {then}."

    def check_scope(self, author: str, entries: list[ScopeEntry]) -> dict:
        """What the author sees before they confirm."""
        ranking, settings = self._ranking(entries), self._settings()
        limit = max(shown_limit(entries, settings), make_plan(ranking, settings).total) if ranking else 0
        ranked = {r.topic for r in ranking}                # the others have a role that leads to no question (8.3)
        return {"limit": limit, "minutes": limit * MINUTES_PER_QUESTION, "no_question": [e.topic for e in entries if in_scope(e) and e.topic not in ranked]}

    def begin(self, author: str, entries: list[ScopeEntry]):
        with self.lock:
            if self.damaged:
                raise Refused("The saved interview could not be opened. Please tell the organiser.")
            if self.record or self.file.exists():
                raise Refused("This interview has already started.")
            author = " ".join(_clean(author).split())
            if not 0 < len(author) <= 100:
                raise Refused("Please give your name.")
            ranking = self._ranking(entries)
            checklists = self._checklists([(r.topic, r.focus, r.types, ()) for r in ranking], entries)
            self._save(self._go_on(start(author, self.graph, entries, ranking, checklists, self._settings())))

    # ---------- replies ----------

    def _go_on(self, record: Record) -> Record:
        """Add events until the author has something to do."""
        if pause_due(record):
            return append(record, Paused(by="system"))
        move = next_move(record)
        if move.move == "close":
            return append(record, Closed(reason=move.close_reason))
        f = facts(record)
        return append(record, Asked(turn=len(f.turns) + 1, topic=move.topic, move=move.move, type=move.type, neutral=move.neutral,
                                    text=self.helper.question(move, f)))

    def _running(self) -> Record:
        if not self.record or self.finished:
            raise Refused("There is no open interview.")
        return self.record

    def reply(self, turn: int, kind: str, text: str = "", not_mine: tuple[str, ...] = ()):
        with self.lock:
            record = self._running()
            f = facts(record)
            if f.paused:
                raise Refused("The interview is paused. Please press “Continue” first.")
            if not f.waiting or f.waiting.turn != turn:
                raise Refused("This question was already answered. Here is the current one.")
            if kind not in allowed_replies(record) or kind == "unreadable":
                raise Refused("That button is not available for this question.")
            text = _clean(text)
            if len(text) > MAX_ANSWER:
                raise Refused(f"Please keep your answer under {MAX_ANSWER:,} characters. It has {len(text):,} now.")
            if kind == "answer":
                if not text.strip():
                    raise Refused("Please type an answer, or use one of the other buttons.")
                record = self._read(record, text)
            elif kind == "wrong_question":                # also read against the checklist (V2)
                read = self._ask_reader(record, text, True) if text.strip() else None
                record = append(record, Replied(turn=turn, reply=kind, text=text, readings=read.readings if read else []))
            else:
                record = append(record, Replied(turn=turn, reply=kind, text=text))
            if kind == "not_my_part":
                record = self._drop_roles(record, f.scope[f.waiting.topic], not_mine)
            self._save(self._go_on(record))

    def _ask_reader(self, record: Record, text: str, as_answer: bool):
        """If the service is down, the interview pauses and the answer is not used up: the author sends it again later (R6)."""
        try:
            return self.helper.read(record, text, as_answer)
        except Unavailable as e:
            self._save(append(record, Paused(by="system")))
            raise Refused("We cannot use the service that reads your answer. Your text has not been saved. It is still in the box when you continue on this page. "
                          + self._advice(e, "press “Continue”")) from e

    def _read(self, record: Record, text: str) -> Record:
        turn = facts(record).waiting.turn
        read = self._ask_reader(record, text, self.checked == (turn, text))
        if isinstance(read, str):                         # a proposal only. Nothing happens without the author's click (10.5).
            if read in allowed_replies(record):
                self.checked = (turn, text)
                raise Refused(f"Did you mean “{BUTTONS[read]}”? If so, please press that button. If not, press “Send” again, and we will read your text as an answer.")
            read = self._ask_reader(record, text, True)
        if read:
            try:
                return append(record, read)
            except ValueError:                            # nothing usable was left after the checks (V14)
                pass
        return append(record, Replied(turn=turn, reply="unreadable", text=text))

    def _drop_roles(self, record: Record, entry: ScopeEntry, not_mine: tuple[str, ...]) -> Record:
        """V5. Saved together with the reply, so an interview never waits half way."""
        if not set(not_mine) & set(_asked_for(entry)):
            raise Refused("Please mark at least one role that was not yours.")
        roles = [r for r in entry.roles if r not in not_mine]
        new = entry.model_copy(update={"roles": roles, "share": entry.share if roles else None, "discuss": entry.discuss and "reviewed" in roles})
        f = facts(record)
        # Every topic, also those the author never had or has left: a refused topic lends no Procedure (I13).
        entries = {e.topic: e for e in [*record.scope, *(e.entry for e in record.events if e.event == "scope_changed"), new]}
        ranking = [self._keep(f, r, new.topic) for r in rank_topics(self.graph, list(entries.values()), record.settings)]
        wanted, allowed = [], may_ask(self.graph, list(entries.values()))
        for r in ranking:                                 # another topic's statement can change too (I9)
            c = f.checklists.get(r.topic)
            open_types = {i.type for i in c.items if not f.items[i.id].met} if c else set()
            if c is None or c.focus != r.focus or set(r.types) - {i.type for i in c.items} or open_types - set(r.types):
                wanted.append((r.topic, r.focus, r.types, self._kept(record, f, r, allowed)))
        checklists = self._checklists(wanted, list(entries.values()))
        return append(record, ScopeChanged(entry=new, ranking=ranking, checklists=checklists))

    def _keep(self, f, new, changed: str):
        """A correction in one topic does not move another topic away from its own statement (I9)."""
        old = next((r for r in f.ranking if r.topic == new.topic), None)
        own = old and old.focus in self.graph.topic(old.topic).nodes
        return old if own and new.topic != changed and new.focus != old.focus else new

    def _kept(self, record: Record, f, r: TopicRank, allowed: set[str]) -> list[Item]:
        """Points already met, and open points that still fit the author's roles. New points beside an old one could take back what was demonstrated."""
        lists = [c for c in [*record.checklists, *(c for e in record.events if e.event == "scope_changed" for c in e.checklists)] if (c.topic, c.focus) == (r.topic, r.focus)]
        still = lambda i: i.type in r.types and set(i.basis) <= allowed | {r.focus}
        return list({i.id: i for c in lists for i in c.items if f.items[i.id].met or c is lists[-1] and still(i)}.values())

    def pause(self):
        with self.lock:
            if not facts(self._running()).paused:
                self._save(append(self.record, Paused(by="author")))

    def resume(self):
        with self.lock:
            if facts(self._running()).paused:
                record = append(self.record, Resumed())
                self._save(record if facts(record).waiting else self._go_on(record))

    def stop(self):
        with self.lock:
            self._save(append(self._running(), Closed(reason="author_stopped")))

    # ---------- what the author may see ----------

    def author_view(self) -> dict:
        with self.lock:
            view = {"title": self.graph.title, "name": self.record.author if self.record else "", "interview": self.number, "service": self.helper.service}
            if self.damaged:
                return view | {"step": "unavailable"}
            if not self.record:
                topics = sorted(self.graph.topics, key=lambda t: t.pages[:1] or [10**6])       # page order, never by importance (7.5)
                return view | {"step": "scope", "authors": self.graph.authors, "roles": ROLES, "topics": [{"id": t.id, "name": t.name, "pages": t.pages} for t in topics]}
            f = facts(self.record)
            if f.closed:
                return view | {"step": "finished"}
            view |= {"answered": f.used, "limit": current_limit(self.record),
                     "earlier": [{"question": t.asked.text, "answer": t.reply.text} for t in f.turns if t.reply and t.reply.text.strip()]}
            if f.paused:
                return view | {"step": "paused", "by_system": f.paused == "system"}
            entry, last = f.scope.get(f.waiting.topic), f.turns[-2] if len(f.turns) > 1 else None
            return view | {
                "step": "question", "turn": f.waiting.turn, "question": f.waiting.text,
                "buttons": sorted(allowed_replies(self.record) - {"answer", "unreadable"}),
                "break": bool(last and last.counted and f.used % 10 == 0),
                "part": self.graph.topic(entry.topic).name if entry else None,
                "my_roles": [{"id": r, "text": ROLES[r]} for r in _asked_for(entry)] if entry else [],
                "example": self.helper.example(self.record)}
