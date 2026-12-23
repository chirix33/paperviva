"""The interview: how many questions, what to do next, and which events are legal (design spec 10).

Nothing is stored beside the record: every function works the whole state out from it again.
V1 to V16 are the rulings in docs/interfaces.md. "Reading:" marks a place where the rules allow
more than one reading and says which one is used here.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Optional, get_args

from .model import (Checklist, Event, Graph, Item, Move, Plan, QType, Reading, Record, Replied, ReplyKind, Role,
                    ScopeChanged, ScopeEntry, Settings, TopicRank)
from .transcript import EXPLORATORY, Facts, Turn, facts, in_scope

REPAIRS = ("ask_again", "rephrase", "re_ask")
MAX_UNREADABLE = 5                                    # since the last pause (V17)
NEEDS_QUOTE = ("met_checked", "met_unchecked", "restates", "differs")
ALL_TYPES = frozenset(get_args(QType))
ROLE_TYPES = {"supervised": {"justify", "critique"}, "wrote": {"explain"}, "reviewed": {"explain"}}   # 8.2; others: all


# ---------- how many questions (10.3) ----------

def recommended_max(words: int) -> int:
    return 15 if words < 5000 else 20 if words <= 12000 else 30


def full_share(placed: int, types: int) -> int:
    """One turn for each type, plus 2 follow-ups for P1 and 1 for P2, never more follow-ups than types."""
    return types + min(types, {1: 2, 2: 1}.get(placed, 0))


def _roles(entry: Optional[ScopeEntry]) -> set[Role]:
    """Roles that allow questions. "reviewed" allows none unless the author chose to discuss the topic."""
    return {r for r in entry.roles if r != "reviewed" or entry.discuss} if entry else set()


def _neutral_share(entry: Optional[ScopeEntry], settings: Settings) -> int:
    """The share this topic would have if it were P1 with every type its roles allow."""
    roles = _roles(entry)
    types = set().union(*(ROLE_TYPES.get(r, ALL_TYPES) for r in roles))
    if roles and not settings.role_matching:
        types = ALL_TYPES
    return full_share(1, len(types))


def shown_limit(scope: list[ScopeEntry], settings: Settings) -> int:
    """What the author sees. It uses topics and roles only, so it does not reveal the ranking (V13)."""
    return min(settings.max_questions, sum(_neutral_share(e, settings) for e in scope))


def make_plan(ranking: list[TopicRank], settings: Settings) -> Plan:
    shares = {r.topic: full_share(r.placed, len(r.types)) for r in ranking}
    total = min(sum(shares.values()), settings.max_questions)
    chosen, left = [], total
    for topic, share in shares.items():
        if share > left:
            break                                     # stop at the first topic that does not fit
        chosen.append(topic)
        left -= share
    return Plan(total=total, shares=shares, chosen=chosen, pool=left)


# ---------- what has been asked ----------

def _last_question(turns: list[Turn]) -> list[Turn]:
    """The latest question with its repairs.

    An "ask" or a "probe" starts a question. Ask again, rephrase and re-ask repair it, once each (V16).
    """
    start = max(i for i, t in enumerate(turns) if t.asked.move not in REPAIRS)
    return turns[start:]


def _moves(question: list[Turn]) -> list[str]:
    return [t.asked.move for t in question]


def _answered(turns: list[Turn]) -> bool:
    """Whether a type with these turns is done with its first question, so that it is not asked again (V1)."""
    if not turns:
        return False
    question, last = _last_question(turns), turns[-1]
    if question[0].asked.move == "probe":
        return True
    if last.kind == "unreadable":
        return "ask_again" in _moves(question)        # V4
    if last.kind == "wrong_question":
        return last.counted                           # V2: the second dispute closes the type
    return last.kind in ("answer", "dont_know", "skip")       # after "not my part" it stays open (V5)


def _rank(f: Facts, topic: Optional[str]) -> Optional[TopicRank]:
    return next((r for r in f.ranking if r.topic == topic), None)


def _open_types(f: Facts, r: TopicRank) -> list[QType]:
    """Types still to be asked: not answered, and not already met by what the author said elsewhere."""
    return [y for y in r.types if f.missing(r.topic, y) and not _answered(f.about(r.topic, y))]


def _same_focus(f: Facts, turn: Turn) -> bool:
    return turn.checklist.focus == f.checklists[turn.asked.topic].focus


def _can_follow_up(f: Facts, r: TopicRank, type: QType, settings: Settings) -> bool:
    """A usable answer, items missing, no follow-up yet (V7). Whether a turn is free is decided elsewhere.

    Reading: an answer about an earlier focus is not followed up, because the author may have left that statement.
    """
    turns = f.about(r.topic, type)
    return (settings.followups and type in r.types and bool(turns) and turns[-1].kind == "answer"
            and "probe" not in _moves(turns) and _same_focus(f, turns[-1]) and bool(f.missing(r.topic, type)))


# ---------- who may use which turns (10.3) ----------

@dataclass
class State:
    f: Facts
    settings: Settings
    total: int
    limit: int                                        # the limit the author has been shown
    largest: dict[str, int]                           # topic -> the largest share it has had
    offered: dict[str, int]                           # topic -> the largest share its roles have put into that limit
    shares: dict[str, int]
    promised: dict[str, int]                          # guaranteed topics -> turns promised, including those used

    def own(self, topic: str) -> int:
        """Promised turns this topic has left. Nobody else can use them."""
        return max(0, self.promised.get(topic, 0) - self.f.spent(topic))

    @property
    def pool(self) -> int:
        return self.total - self.f.used - sum(self.own(t) for t in self.promised)

    def room(self, topic: str) -> int:
        """Turns left before the topic reaches its full share."""
        return self.shares[topic] - self.f.spent(topic)

    @property
    def current(self) -> Optional[TopicRank]:
        """The topic of the last question that was about a topic, if it is still in scope."""
        return _rank(self.f, next((t.asked.topic for t in reversed(self.f.turns) if t.asked.topic), None))

    def probe_now(self) -> Optional[tuple[TopicRank, QType]]:
        """The last answer, if it could be followed up at once."""
        last = next((t for t in reversed(self.f.turns) if t.asked.topic), None)
        r = self.current
        return (r, last.asked.type) if r and _can_follow_up(self.f, r, last.asked.type, self.settings) else None

    def to_ask(self) -> list[TopicRank]:
        """Topics that still have a type to ask and are below their full share, best first."""
        return [r for r in self.f.ranking if self.room(r.topic) > 0 and _open_types(self.f, r)]

    def late(self) -> list[tuple[TopicRank, QType]]:
        """Earlier answers that can still be followed up. Reading: best topic first, then the order of its types."""
        return [(r, y) for r in self.f.ranking for y in r.types
                if self.room(r.topic) > 0 and _can_follow_up(self.f, r, y, self.settings)]

    def release(self):
        """A finished topic gives its unused turns to the pool, for good."""
        now = self.probe_now()
        for r in self.f.ranking:
            if r.topic in self.promised and not _open_types(self.f, r) and not (now and now[0] is r):
                self.promised[r.topic] = min(self.promised[r.topic], self.f.spent(r.topic))

    def rescope(self, e: ScopeChanged, after: Facts):
        """V6. self.f holds the facts just before the change, and after those just after it."""
        topic, spent = e.entry.topic, self.f.spent(e.entry.topic)
        before, most = self.f.scope.get(topic), self.settings.max_questions
        ranked = {r.topic: r for r in e.ranking}
        self.shares = {t: n for t, n in self.shares.items() if t in ranked}
        self.promised = {t: n for t, n in self.promised.items() if t in ranked}
        if topic not in ranked:
            return
        known, old = topic in self.shares, self.shares.get(topic, 0)
        # A share never falls below what was already used, so "no topic passes its full share" stays true. And a type
        # still open keeps a turn if the old share had one for it.
        needed = spent + len(_open_types(after, ranked[topic]))
        full = max(spent, full_share(ranked[topic].placed, len(ranked[topic].types)), min(old, needed))
        if known and not _roles(e.entry) - _roles(before):
            self.shares[topic] = min(old, full)
        else:
            # No topic can use more than its share, so the plan never needs more than the sum of the largest shares.
            # Turns that this topic gave back earlier are in the pool, so they are used again before the plan grows.
            self.shares[topic], self.largest[topic] = full, max(full, self.largest.get(topic, 0))
            growth = max(0, min(most, sum(self.largest.values())) - self.total)
            self.total += growth
            missing = full - max(self.promised.get(topic, 0), spent)
            others_wait = any(t not in self.promised for t in ranked if t != topic)      # the pool is theirs first
            if (topic in self.promised or not known) and missing <= (growth if others_wait else self.pool):
                self.promised[topic] = full
            # Reading: the limit never goes down, because a lower one would show the plan. It grows by roles only.
            # It counts from the topic's largest earlier share, so dropping a role and taking it back adds nothing.
            now, had = _neutral_share(e.entry, self.settings), self.offered.get(topic, 0)
            self.offered[topic] = max(now, had)
            self.limit = min(most, max(self.limit + max(0, now - had), self.total))
        if topic in self.promised:
            self.promised[topic] = min(self.promised[topic], self.shares[topic])


def _state(record: Record) -> State:
    p = record.plan
    s = State(facts(record), record.settings, p.total, record.shown_limit, dict(p.shares),
              {e.topic: _neutral_share(e, record.settings) for e in record.scope}, dict(p.shares), {t: p.shares[t] for t in p.chosen})
    now, so_far = s.f, lambda k: facts(record.model_copy(update={"events": record.events[:k]}))
    for i, e in enumerate(record.events):
        if e.event == "scope_changed":
            s.f = so_far(i)
            s.release()
            s.rescope(e, so_far(i + 1))
    s.f = now
    s.release()
    return s


def current_plan(record: Record) -> Plan:
    """The plan as it stands now. pool holds the turns that are not promised to any topic."""
    s = _state(record)
    return Plan(total=s.total, shares=s.shares, chosen=[r.topic for r in s.f.ranking if r.topic in s.promised], pool=s.pool)


def current_limit(record: Record) -> int:
    """The limit the author has been shown, including after a change of scope."""
    return _state(record).limit


# ---------- choosing the next move (10.4) ----------

def _repair(s: State) -> Optional[Move]:
    """Rule 1. The last reply asks for the same question again in some form."""
    f, last = s.f, s.f.turns[-1] if s.f.turns else None
    r = _rank(f, last.asked.topic) if last else None
    y = last.asked.type if last else None
    # A change of scope can overtake a repair. Then the old question is dropped and the type is still open.
    if not r or y not in r.types or not _same_focus(f, last) or not f.missing(r.topic, y):
        return None
    question = _last_question(f.turns)
    follow_up = question[0].asked.move == "probe"
    # After such a change, a repaired follow-up may not take the turn of a type that is still open (10.3).
    if min(s.room(r.topic), s.own(r.topic) + s.pool) < 1 + (len(_open_types(f, r)) if follow_up else 0):
        return None
    move = None
    if last.kind == "rephrase":
        move = "rephrase"
    elif last.kind == "unreadable" and "ask_again" not in _moves(question):
        move = "ask_again"
    elif last.kind == "wrong_question" and not last.counted and not follow_up:
        move = "re_ask"
    return _move(s, 1, move, r, y, follow_up) if move else None


def _move(s: State, rule: int, move: str, r: TopicRank, type: QType, follow_up: bool = False) -> Move:
    # Reading of V9: a repaired neutral follow-up stays neutral, or its new wording could point at a missing item.
    return Move(move=move, rule=rule, topic=r.topic, type=type, missing=s.f.missing(r.topic, type),
                neutral=follow_up and r.topic in s.settings.neutral_topics)


def _options(s: State) -> Iterator[Move]:
    """Every move that is possible now, best first. The first one wins."""
    f, r, pool, waiting = s.f, s.current, s.pool, s.to_ask()
    repair = _repair(s)
    if repair:
        yield repair
    if r:
        types = _open_types(f, r)
        others = [x for x in waiting if x is not r]
        if now := s.probe_now():
            # Every open type in the topic keeps a turn. The pool pays only when no other topic is waiting.
            if min(s.room(r.topic), s.own(r.topic) + (0 if others else pool)) > len(types):
                yield _move(s, 2, "probe", r, now[1], True)
        if r in waiting and s.own(r.topic) + pool > 0:
            for y in types:
                if not (repair and repair.type == y):
                    yield _move(s, 3, "ask", r, y)
        waiting = others
    # Reading of rules 4 and 5: "not opened" includes a topic that was left and has a new type to ask after a change
    # of scope. Otherwise the plan would grow for questions that no rule could reach.
    for x in waiting:
        if s.own(x.topic):
            yield _move(s, 4, "ask", x, _open_types(f, x)[0])
    if pool > 0:
        for x in waiting:
            if not s.own(x.topic):
                yield _move(s, 5, "ask", x, _open_types(f, x)[0])
        for x, y in s.late() if not s.to_ask() else []:               # only when no new topic or type is left
            if (x, y) != s.probe_now():                               # that one is rule 2
                yield _move(s, 5, "probe", x, y, True)
    optional = [t for t in f.turns if t.asked.move in EXPLORATORY]
    if s.settings.exploratory and f.scope and len(optional) < 2:      # V10
        disclosed = optional and optional[0].kind == "answer" and optional[0].reply.new_choice
        yield Move(move="experience" if not optional else "disclosure" if disclosed else "reflection", rule=6)
    # V11. Reading: a type that is still open is always "left to ask", even if its topic has used its full share.
    # A follow-up counts only below the full share, because rule 5 allows it only there.
    left = any(_open_types(f, x) for x in f.ranking) or s.late()
    yield Move(move="close", rule=7, close_reason="scope_empty" if not f.scope else "limit_reached" if left else "nothing_left")


def _name(m: Move) -> str:
    return f"rule {m.rule}: " + " ".join(x for x in (m.move, m.topic, m.type) if x)


def next_move(record: Record) -> Move:
    s = _state(record)
    if s.f.closed:
        raise ValueError("the interview is closed")
    if s.f.waiting:
        raise ValueError(f"turn {s.f.waiting.turn} has not been answered yet")
    if s.f.awaiting_scope:
        raise ValueError('after "not my part" the author must confirm the change of scope first')
    best, *rest = _options(s)
    # A break is offered once after every 10 counted questions (10.5).
    tenth = bool(s.f.turns) and s.f.turns[-1].counted and s.f.used % 10 == 0
    names = list(dict.fromkeys(_name(m) for m in rest))
    return best.model_copy(update={"offer_break": tenth and best.move != "close", "not_chosen": names})


def pause_due(record: Record) -> bool:
    """The system should pause: two different questions in a row ended "not established" (10.5), or it has failed to
    read MAX_UNREADABLE answers since the last pause (V17). Failures are free, so without this an author could be
    shown far more screens than the limit they were told."""
    f = facts(record)
    since = record.events[max((i for i, e in enumerate(record.events) if e.event == "replied"), default=0):]
    if f.closed or any(e.event == "paused" for e in since):
        return False                                  # this pause has already happened
    last_pause = max((i for i, e in enumerate(record.events) if e.event == "paused"), default=-1)
    if sum(e.event == "replied" and e.reply == "unreadable" for e in record.events[last_pause + 1:]) >= MAX_UNREADABLE:
        return True
    turns = list(f.turns)
    for _ in range(2):
        if not turns:
            return False
        question = _last_question(turns)
        ended = "ask_again" in _moves(question) or question[0].asked.move in EXPLORATORY
        if question[-1].kind != "unreadable" or not ended:
            return False
        turns = turns[:-len(question)]
    return True


# ---------- legal events ----------

def allowed_replies(record: Record) -> set[ReplyKind]:
    """Empty when no question is waiting or the interview is paused."""
    f = facts(record)
    if not f.waiting or f.paused or f.closed:
        return set()
    if f.waiting.move in EXPLORATORY:
        return {"answer", "dont_know", "skip", "unreadable"}    # Reading: an optional question is never repaired
    kinds = set(get_args(ReplyKind))
    if any(t.kind == "rephrase" for t in _last_question(f.turns)):
        kinds.discard("rephrase")                     # V3
    return kinds


def _refuse(problem: object, message: str):
    if problem:
        raise ValueError(message)


def _check_topics(scope: dict[str, ScopeEntry], ranking: list[TopicRank], checklists: list[Checklist],
                  current: dict[str, Checklist], known: dict[str, tuple[str, Item]]):
    """Every ranked topic is in scope and has a sealed checklist for its focus, with an item for each type."""
    topics = [r.topic for r in ranking]
    _refuse(len(set(topics)) < len(topics), "a topic is ranked twice")
    _refuse(bad := [t for t in topics if t not in scope], f"ranked but not in scope: {bad}")
    _refuse(bad := [c.topic for c in checklists if not c.intact()], f"checklist not sealed, or changed after sealing: {bad}")
    _refuse(len({c.topic for c in checklists}) < len(checklists), "a topic has two checklists")
    ids = [i.id for c in checklists for i in c.items]
    _refuse(len(set(ids)) < len(ids), f"item id used twice: {sorted({i for i in ids if ids.count(i) > 1})}")
    # A new checklist may carry over an item of the same topic, so that credit stays (9.2). It must be the same item.
    _refuse(bad := [i.id for c in checklists for i in c.items if known.get(i.id, (c.topic, i)) != (c.topic, i)],
            f"item id already used for something else: {bad}")
    now = current | {c.topic: c for c in checklists}
    for r in ranking:
        c = now.get(r.topic)
        _refuse(c is None or c.focus != r.focus, f"topic {r.topic} has no checklist for its focus {r.focus}")
        _refuse(not r.types or len(set(r.types)) < len(r.types), f"topic {r.topic} has no question types, or one twice")
        _refuse(bad := [y for y in r.types if all(i.type != y for i in c.items)], f"topic {r.topic} has no checklist item for {bad}")


def start(author: str, graph: Graph, scope: list[ScopeEntry], ranking: list[TopicRank], checklists: list[Checklist],
          settings: Settings) -> Record:
    topics, nodes = {t.id for t in graph.topics}, {n.id for n in graph.nodes}
    _refuse(bad := [e.topic for e in scope if e.topic not in topics], f"topics not in the graph: {bad}")
    _refuse(len({e.topic for e in scope}) < len(scope), "a topic is in the scope twice")
    _refuse(bad := [r.focus for r in ranking if r.focus not in nodes], f"focus not in the graph: {bad}")
    _check_topics({e.topic: e for e in scope if in_scope(e)}, ranking, checklists, {}, {})
    plan = make_plan(ranking, settings)
    return Record(author=author, manuscript=graph.title, settings=settings, scope=list(scope), ranking=list(ranking),
                  checklists=list(checklists), plan=plan, shown_limit=max(shown_limit(scope, settings), plan.total))


def _check_scope_change(record: Record, f: Facts, e: ScopeChanged):
    topic = e.entry.topic
    if f.awaiting_scope:
        asked = f.turns[-1].asked.topic
        _refuse(topic != asked or not _roles(f.scope[topic]) - _roles(e.entry),
                f'after "not my part" the change must remove a role from {asked}, or the whole topic')
    scope = {t: x for t, x in (f.scope | {topic: e.entry}).items() if in_scope(x)}
    others = lambda ranking: {r.topic for r in ranking} - {topic}
    _refuse(others(e.ranking) != others(f.ranking), "a change of scope may add or remove only its own topic in the ranking")
    _check_topics(scope, e.ranking, e.checklists, f.checklists, {k: (s.topic, s.item) for k, s in f.items.items()})
    # V15: a focus that already had a checklist keeps the credit given there.
    earlier = [*record.checklists, *(c for x in record.events if x.event == "scope_changed" for c in x.checklists)]
    for c in e.checklists:
        met = {i.id for x in earlier if (x.topic, x.focus) == (c.topic, c.focus) for i in x.items if f.items[i.id].met}
        _refuse(lost := sorted(met - {i.id for i in c.items}), f"the new checklist for {c.focus} must keep items already met: {lost}")


def _kept(r: Reading, text: str, items: dict[str, Item]) -> Optional[Reading]:
    """What may be kept of a reading: all of it, a weaker version, or nothing (V12 and R8)."""
    quote, item = (r.quote or "").strip(), items.get(r.item)
    flat = lambda s: " ".join(s.split())                  # a line break or a double space is not another word
    if item is None or (flat(quote) not in flat(text) if quote else r.result in NEEDS_QUOTE):
        return None
    matched = [m for m in r.matched if m in item.matches]
    unchecked = item.kind == "open" and r.result == "met_checked" and not matched
    return r.model_copy(update={"matched": matched, "result": "met_unchecked" if unchecked else r.result})


def _clean(event: Replied, f: Facts) -> Replied:
    """The reply with only the readings that may be kept. The original of every changed one goes to dropped."""
    items = {i.id: i for r in f.ranking for i in f.checklists[r.topic].items}
    pairs = [(r, _kept(r, event.text, items)) for r in event.readings]
    good = [k for _, k in pairs if k]
    _refuse(event.reply == "answer" and f.waiting.topic and all(r.result == "undetermined" for r in good),
            'no usable reading of this answer: read it again, or record the reply as "unreadable"')       # V14
    return event.model_copy(update={"readings": good, "dropped": [*event.dropped, *(r for r, k in pairs if k != r)]})


def append(record: Record, event: Event) -> Record:
    """The record with one more event. An illegal event raises ValueError and the input is never changed."""
    f, kind = facts(record), event.event
    _refuse(f.closed, "the interview is closed")
    _refuse(f.paused and kind not in ("resumed", "closed"), "the interview is paused")
    if kind == "asked":
        m = next_move(record)
        _refuse(m.move == "close", f"nothing more can be asked: {m.close_reason}")
        _refuse(event.turn != len(f.turns) + 1, f"this must be turn {len(f.turns) + 1}, not {event.turn}")
        expected, got = ((x.move, x.topic, x.type, x.neutral) for x in (m, event))
        _refuse(got != expected, f"the next move is {expected} (move, topic, type, neutral), not {got}")
    elif kind == "replied":
        _refuse(not f.waiting, "nothing was asked")
        _refuse(event.turn != f.waiting.turn, f"turn {f.waiting.turn} is waiting for a reply, not {event.turn}")
        _refuse(event.reply not in allowed_replies(record), f'"{event.reply}" is not allowed here')
        event = _clean(event, f)
    elif kind == "scope_changed":
        # Reading: the author answers the question on the screen first, if only with "not my part".
        _refuse(f.waiting, "a question is waiting for a reply")
        _check_scope_change(record, f, event)
    elif kind == "resumed":
        _refuse(not f.paused, "the interview is not paused")
    elif kind == "closed" and event.reason not in ("author_stopped", "system_unavailable"):      # V11
        m = next_move(record)
        _refuse(m.close_reason != event.reason, f"the next move is {_name(m)} ({m.close_reason}), not close ({event.reason})")
    return record.model_copy(update={"events": [*record.events, event]})
