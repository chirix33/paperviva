"""Step 3: the interview (design spec 10, rulings V1 to V16 in docs/interfaces.md)."""
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pytest

from paperviva.interview import (REPAIRS, allowed_replies, append, current_limit, current_plan, full_share, make_plan,
                                 next_move, pause_due, recommended_max, shown_limit, start)
from paperviva.model import (Asked, Checklist, Closed, Graph, Item, Match, Paused, Reading, Record, Replied, Resumed, ScopeChanged,
                             ScopeEntry, Settings, TopicRank)
from paperviva.transcript import EXPLORATORY, facts

EX = Path(__file__).parent.parent / "examples" / "workflow"
E, J, C = "explain", "justify", "critique"
EJC = (E, J, C)


# ---------- small invented interviews ----------

def graph(topics="ABCDEFGHI"):
    """Topic A holds statements A1, A2 and A3, and so on."""
    ids = [f"{t}{k}" for t in topics for k in (1, 2, 3)]
    return Graph(title="T", words=100, nodes=[{"id": i, "type": "Decision", "facets": ["designed"], "text": i} for i in ids],
                 topics=[{"id": t, "name": t, "nodes": [f"{t}{k}" for k in (1, 2, 3)]} for t in topics])


def rank(topic, placed=1, types=EJC, focus=1):
    tier = f"P{placed}"
    return TopicRank(topic=topic, tier=tier, placed=placed, focus=f"{topic}{focus}", types=list(types))


def item(id, type, focus):
    return Item(id=id, type=type, kind="open", text="t", label="l", matches=[Match(node=focus)])


def checklist(topic, focus=1, each=2, types=EJC):
    """Item "A1e1" is the first Explain item for focus A1. Statement A1 confirms it."""
    items = [item(f"{topic}{focus}{y[0]}{n + 1}", y, f"{topic}{focus}") for y in types for n in range(each)]
    return Checklist(topic=topic, focus=f"{topic}{focus}", items=items).seal()


def entry(topic, *roles, **more):
    return ScopeEntry(topic=topic, roles=list(roles), **more)


class Play:
    """Runs an interview. reply() lists the items that the answer meets; all others stay missing."""

    def __init__(self, *ranks, maximum=15, roles=None, each=2, **settings):
        scope = [entry(r.topic, *(roles or ["designed"])) for r in ranks]
        self.record = start("X", graph(), scope, list(ranks), [checklist(r.topic, each=each) for r in ranks],
                            Settings(max_questions=maximum, **settings))

    def add(self, event):
        self.record = append(self.record, event)
        return self

    @property
    def next(self):
        return next_move(self.record)

    @property
    def move(self):
        """The next move in short: (rule, move, topic, type)."""
        m = self.next
        return m.rule, m.move, m.topic, m.type

    def ask(self):
        m = self.next
        return self.add(Asked(turn=len(facts(self.record).turns) + 1, topic=m.topic, move=m.move, type=m.type, text="?", neutral=m.neutral))

    def reply(self, kind="answer", *met, **more):
        f = facts(self.record)
        q = f.waiting
        readings = [Reading(item=i, result="met_checked", quote="some words", matched=[Match(node=i[:2])]) for i in met]
        if kind == "answer" and q.topic:
            readings += [Reading(item=i, result="not_shown") for i in f.missing(q.topic, q.type) if i not in met]
        return self.add(Replied(turn=q.turn, reply=kind, text="some words", readings=readings, **more))

    def turn(self, kind="answer", *met, **more):
        return self.ask().reply(kind, *met, **more)

    def scope(self, new, ranking, *checklists):
        return self.add(ScopeChanged(entry=new, ranking=list(ranking), checklists=list(checklists)))

    @property
    def used(self):
        return facts(self.record).used

    def finish(self):
        """Every later answer is readable and meets nothing. Returns the short moves."""
        out = []
        while self.next.move != "close":
            out.append(self.move[1:])
            self.turn()
        return out


def full(topic, *types, focus=1):
    """All items for these types."""
    return [f"{topic}{focus}{y[0]}{n}" for y in types or EJC for n in (1, 2)]


# ---------- the worked example (10.6) ----------

NOOR = Record.model_validate_json((EX / "record.json").read_text(encoding="utf-8"))


def test_noor_is_replayed_exactly():
    g = Graph.model_validate_json((EX / "graph.json").read_text(encoding="utf-8"))
    r = start(NOOR.author, g, NOOR.scope, NOOR.ranking, NOOR.checklists, NOOR.settings)
    assert r == NOOR.model_copy(update={"events": []})
    moves, after = [], []
    for e in NOOR.events:
        if e.event in ("asked", "closed"):
            m = next_move(r)
            moves.append((m.rule, m.move, m.topic, m.type))
        r = append(r, e)
        if e.event == "replied":
            after.append((facts(r).used, current_plan(r).pool))
    assert moves == [(4, "ask", "W1", E), (2, "probe", "W1", E), (4, "ask", "W3", C), (1, "ask_again", "W3", C),
                     (3, "ask", "W3", J), (3, "ask", "W3", E), (2, "probe", "W3", E), (4, "ask", "W4", C), (7, "close", None, None)]
    # Column "Counted", and the pool: three turns after W1, one more after W3.
    assert after == [(1, 0), (2, 3), (2, 3), (3, 3), (4, 3), (5, 3), (6, 4), (6, 4)]
    assert m.close_reason == "nothing_left" and r == NOOR
    assert current_plan(r).pool == 8 and current_plan(r).chosen == ["W1", "W3"]      # W4 left, so its 4 turns are free


def test_a_move_names_what_lost():
    r = NOOR.model_copy(update={"events": NOOR.events[:2]})
    assert next_move(r).not_chosen == ["rule 3: ask W1 critique", "rule 3: ask W1 justify", "rule 4: ask W3 critique",
                                       "rule 4: ask W4 critique", "rule 7: close"]
    r = NOOR.model_copy(update={"events": NOOR.events[:6]})
    assert next_move(r).not_chosen == ["rule 3: ask W3 justify", "rule 3: ask W3 explain", "rule 4: ask W4 critique", "rule 7: close"]


# ---------- how many questions (10.3) ----------

@pytest.mark.parametrize("words, most", [(0, 15), (4999, 15), (5000, 20), (12000, 20), (12001, 30)])
def test_recommended_maximum(words, most):
    assert recommended_max(words) == most


@pytest.mark.parametrize("placed, shares", [(1, [5, 4, 2]), (2, [4, 3, 2]), (3, [3, 2, 1]), (4, [3, 2, 1])])
def test_share_table(placed, shares):
    assert [full_share(placed, q) for q in (3, 2, 1)] == shares


@pytest.mark.parametrize("placed, most, total, chosen, pool", [
    ([1, 1, 2], 30, 14, 3, 0), ([1], 20, 5, 1, 0), ([1] * 6, 20, 20, 4, 0), ([1] * 4, 15, 15, 3, 0),
    ([1, 1, 2], 15, 14, 3, 0),          # Noor
    ([1, 1, 2, 3], 12, 12, 2, 2),       # stops at the first that does not fit
    ([1, 2, 3], 8, 8, 1, 3),            # the P3 topic would fit, but the P2 topic before it does not
    ([], 15, 0, 0, 0)])
def test_plan_table(placed, most, total, chosen, pool):
    ranking = [rank(t, p) for t, p in zip("ABCDEF", placed)]
    p = make_plan(ranking, Settings(max_questions=most))
    assert (p.total, p.chosen, p.pool) == (total, list("ABCDEF")[:chosen], pool)
    assert p.shares == {r.topic: full_share(r.placed, 3) for r in ranking}


def test_topics_outside_the_plan_are_opened_with_saved_turns():
    p = Play(*(rank(t) for t in "ABCD"))                       # 15 questions: A, B and C are guaranteed
    for t in "ABC":
        p.turn("answer", *full(t))
    assert p.move == (5, "ask", "D", E) and current_plan(p.record).pool == 12
    p = Play(*(rank(t) for t in "ABCD"))                       # every answer partial: D is never reached
    assert "D" not in {t for _, t, _ in p.finish()}
    assert p.used == 15 and p.next.close_reason == "limit_reached"


def test_the_pool_opens_new_topics_before_it_pays_for_follow_ups():
    p = Play(rank("A", 1), rank("B", 1), rank("C", 1), maximum=12)      # A and B guaranteed, pool 2
    p.turn("answer", *full("A")).turn("answer", *full("B"))             # pool 10
    assert p.turn().move == (2, "probe", "C", E)                        # no topic is waiting, so the pool may pay
    p = Play(*(rank(t) for t in "ABCD"), maximum=10)                    # A and B guaranteed; C and D wait
    p.turn("answer", *full("A")).turn("answer", *full("B"))             # pool 8
    assert p.turn().move == (3, "ask", "C", J)                          # D still waits, so no follow-up yet
    p.turn("answer", *full("C", J)).turn("answer", *full("C", C))
    assert p.move == (5, "ask", "D", E) and p.next.not_chosen == ["rule 7: close"]
    p.turn("answer", *full("D"))
    assert p.move == (5, "probe", "C", E)                               # now the earlier answer gets its follow-up
    p = Play(rank("A"), rank("B")).turn("answer", *full("A", J, C), *full("B"))
    assert current_plan(p.record).pool == 5
    assert p.move == (2, "probe", "A", E) and p.next.not_chosen == ["rule 7: close"]


def test_a_follow_up_never_takes_the_turn_of_a_type_not_yet_asked():
    p = Play(rank("A", 2), maximum=15)                                  # share 4: three types and one follow-up
    assert p.finish() == [("ask", "A", E), ("probe", "A", E), ("ask", "A", J), ("ask", "A", C)]


def test_a_topic_with_one_statement_never_gets_the_turns_of_others():
    p = Play(rank("A"), rank("B"), rank("C"))
    for t in "AB":
        p.ask().reply("not_my_part").scope(entry(t), [rank(x) for x in "ABC" if x > t])
    assert current_plan(p.record).pool == 10
    assert len(p.finish()) == 5 and p.next.close_reason == "nothing_left"


def test_a_break_is_offered_once_after_ten_counted_questions():
    p, offered = Play(*(rank(t) for t in "ABC")), []
    while p.next.move != "close":
        if p.next.offer_break:
            offered.append((p.used, len(facts(p.record).turns)))
        p.turn("rephrase" if len(facts(p.record).turns) == 10 else "answer")
    assert offered == [(10, 10)]                                        # not again after the free reply in turn 11


# ---------- what each reply does (10.5) ----------

FIRST = (3, "ask", "A", J)          # the next type, after Explain is closed
REPLIES = [                         # reply, items met, counted?, next after a question, next after a follow-up
    ("answer", full("A", E), True, FIRST, FIRST),
    ("answer", [], True, (2, "probe", "A", E), FIRST),
    ("dont_know", [], True, FIRST, FIRST),
    ("skip", [], True, FIRST, FIRST),
    ("rephrase", [], False, (1, "rephrase", "A", E), (1, "rephrase", "A", E)),
    ("wrong_question", [], False, (1, "re_ask", "A", E), FIRST),
    ("wrong_question", full("A", E), False, FIRST, FIRST),
    ("unreadable", [], False, (1, "ask_again", "A", E), (1, "ask_again", "A", E)),
]


@pytest.mark.parametrize("follow_up", [False, True])
@pytest.mark.parametrize("kind, met, counted, after_question, after_follow_up", REPLIES)
def test_reply_table(kind, met, counted, after_question, after_follow_up, follow_up):
    p = Play(rank("A"), rank("B"))
    if follow_up:
        p.turn()
    used = p.used
    p.turn(kind, *met)
    assert p.used - used == counted
    assert p.move == (after_follow_up if follow_up else after_question)


@pytest.mark.parametrize("follow_up", [False, True])
def test_reply_table_not_my_part(follow_up):
    """Both ways it can go: the topic leaves, or a role stays."""
    for stays in (False, True):
        p = Play(rank("A"), rank("B"), roles=["designed", "wrote"])
        if follow_up:
            p.turn()
        used = p.used
        p.turn("not_my_part")
        assert p.used == used
        if not stays:
            p.scope(entry("A"), [rank("B")])
            assert p.move == (4, "ask", "B", E)
        else:
            p.scope(entry("A", "wrote"), [rank("B"), rank("A", types=[E], focus=2)], checklist("A", 2, types=[E]))
            # After a question Explain is still open. After a follow-up it was already answered.
            assert p.move == ((4, "ask", "B", E) if follow_up else (3, "ask", "A", E))


# ---------- rulings V1 to V16 ----------

def test_v1_a_type_met_in_another_answer_is_skipped():
    p = Play(rank("A"), rank("B", types=[E]))
    p.turn("answer", *full("A", E, J), *full("B", E))
    assert p.move == (3, "ask", "A", C)
    p.turn("answer", *full("A", C))
    assert p.next.close_reason == "nothing_left" and p.used == 2        # B was met without being opened


def test_v2_a_dispute_is_free_once_for_a_type():
    p = Play(rank("A"), rank("B"))
    p.turn("wrong_question", "A1e1")
    assert p.move == (1, "re_ask", "A", E) and p.next.missing == ["A1e2"]      # the reply was read
    p.turn("wrong_question")
    assert p.used == 1 and p.move == FIRST                                     # the second counts and closes the type
    p = Play(rank("A"), rank("B"))
    p.turn("wrong_question").turn("answer")
    assert p.move == (2, "probe", "A", E)                                      # the new wording can be followed up
    p.turn("wrong_question")
    assert p.used == 2 and p.move == FIRST                                     # second dispute for this type: it counts
    p.turn("wrong_question")
    assert p.used == 2 and p.move == (1, "re_ask", "A", J)                     # another type starts again


def test_v3_what_do_you_mean_once_for_a_question():
    p = Play(rank("A"))
    p.ask()
    assert "rephrase" in allowed_replies(p.record)
    p.reply("rephrase").ask()
    assert allowed_replies(p.record) == {"answer", "dont_know", "skip", "not_my_part", "wrong_question", "unreadable"}
    with pytest.raises(ValueError, match="not allowed"):
        p.reply("rephrase")
    p.reply("answer").ask()                                                    # the follow-up is another question
    assert p.record.events[-1].move == "probe" and "rephrase" in allowed_replies(p.record)


def test_v4_unreadable_twice_closes_the_type():
    p = Play(rank("A"), rank("B"))
    p.turn("unreadable").turn("unreadable")
    assert p.used == 0 and p.move == FIRST
    p.turn("unreadable").turn("answer")
    assert p.move == (2, "probe", "A", J)                                      # a repaired question can be followed up
    p.turn("unreadable")
    assert p.move == (1, "ask_again", "A", J)
    p.turn("unreadable")
    assert p.move == (3, "ask", "A", C)


def test_v5_not_my_part_needs_a_real_change_and_keeps_the_type_open():
    p = Play(rank("A"), rank("B"), roles=["designed", "wrote"]).turn("not_my_part")
    with pytest.raises(ValueError, match="confirm the change"):
        p.next
    ranking = [rank("A"), rank("B")]
    for wrong in (entry("A", "designed", "wrote"), entry("A", "designed", "wrote", "analysed"), entry("B", "wrote")):
        with pytest.raises(ValueError, match="must remove a role"):
            p.scope(wrong, ranking)
    p.scope(entry("A", "wrote"), [rank("A", types=[E]), rank("B")])
    assert p.move == (3, "ask", "A", E)


def test_v5_a_role_that_allowed_nothing_is_not_a_change():
    p = Play(rank("A"), roles=["designed", "reviewed"]).turn("not_my_part")
    with pytest.raises(ValueError, match="must remove a role"):
        p.scope(entry("A", "designed"), [rank("A")])


def test_v6_a_share_shrinks_but_never_grows_without_a_new_role():
    p = Play(rank("A", 3), rank("B"), roles=["designed", "wrote"])
    p.turn("not_my_part").scope(entry("A", "designed"), [rank("A", 1), rank("B")])
    assert current_plan(p.record).shares == {"A": 3, "B": 5}
    p = Play(rank("A"), rank("B"), roles=["designed", "wrote"])
    p.turn("not_my_part").scope(entry("A", "wrote"), [rank("A", types=[E]), rank("B")])
    now = current_plan(p.record)
    assert now.shares == {"A": 2, "B": 5} and now.total == 10 and now.pool == 3


def test_v6_a_new_topic_grows_the_plan():
    p = Play(rank("A"), maximum=15).turn()
    p.scope(entry("B", "designed"), [rank("B", 2), rank("A", 3)], checklist("B"))
    now = current_plan(p.record)
    assert (now.total, now.shares, now.chosen, now.pool) == (9, {"A": 5, "B": 4}, ["B", "A"], 0)   # A keeps its share
    assert current_limit(p.record) == 10
    assert p.move == (2, "probe", "A", E)                                      # the open topic is finished first


def test_v6_a_topic_that_does_not_fit_is_not_guaranteed():
    p = Play(rank("A"), rank("B"), maximum=12).turn()
    p.scope(entry("C", "designed"), [rank("C"), rank("A"), rank("B")], checklist("C"))
    now = current_plan(p.record)
    assert (now.total, now.chosen, now.pool) == (12, ["A", "B"], 2) and current_limit(p.record) == 12


def test_v6_a_new_role_adds_the_missing_share():
    p = Play(rank("A", 3, types=[E]), rank("B"), roles=["wrote"]).turn("answer", *full("A", E))
    p.turn("answer", *full("B"))                                               # both finished; A was left
    p.scope(entry("A", "wrote", "designed"), [rank("A", 1), rank("B")])
    now = current_plan(p.record)
    assert now.shares == {"A": 5, "B": 5} and now.total == 6 + 4
    assert p.move == (4, "ask", "A", J)                                        # A is opened again for its new types


def test_v6_a_topic_that_comes_back_uses_the_turns_it_gave_back():
    p = Play(rank("A"), rank("B"), maximum=30).turn()
    p.scope(entry("A"), [rank("B")]).scope(entry("A", "designed"), [rank("A"), rank("B")])
    now = current_plan(p.record)
    assert (now.total, now.shares["A"], now.pool) == (10, 5, 0)                # 10 + 4; the 4 turns freed earlier stay in the pool


def test_v6_turns_given_to_the_pool_are_not_taken_back():
    p = Play(*(rank(t) for t in "ABCD"), maximum=10)                           # A and B guaranteed
    p.turn("answer", *full("A")).turn("answer", *full("B")).finish()           # C and D use all that was saved
    assert p.used == 10
    p.scope(entry("A", "analysed"), [rank(t, focus=1 + (t == "A")) for t in "ABCD"], checklist("A", 2))
    assert p.next.close_reason == "limit_reached" and current_plan(p.record).pool == 0


def test_v6_a_type_still_open_keeps_a_turn():
    p = Play(rank("A", types=[J, C, E]), roles=["designed", "wrote"]).turn().turn()      # two turns used
    p.turn("not_my_part").scope(entry("A", "wrote"), [rank("A", types=[E])])             # the table gives 2
    now = current_plan(p.record)
    assert now.shares == {"A": 3} and now.total == 5 and now.pool == 2
    assert p.move == (3, "ask", "A", E)
    p.turn()
    assert p.used == 3 and p.next.close_reason == "nothing_left"                         # no follow-up: that would be a fourth


def test_v6_a_type_still_open_gets_no_more_than_the_old_share_had():
    p = Play(rank("A"), roles=["designed", "wrote"]).turn().turn().turn().turn()          # 4 of 5 used, Critique open
    p.scope(entry("A", "designed"), [rank("A", 3, types=[C, J, E], focus=2)], checklist("A", 2))
    assert current_plan(p.record).shares == {"A": 5} and p.move == (3, "ask", "A", C)
    p = Play(rank("A", 3), rank("B"), roles=["designed", "wrote"]).turn("answer", *full("A", E, J, C))      # all met: 1 of 3 used
    p.scope(entry("A", "designed"), [rank("A", 3, focus=2), rank("B")], checklist("A", 2))
    assert current_plan(p.record).shares["A"] == 3                                        # Justify and Critique are open again, not Explain


def test_v6_a_repaired_follow_up_does_not_take_the_turn_of_an_open_type():
    p = Play(rank("A", 2, types=[E, J]), roles=["supervised", "wrote"]).turn().turn("rephrase")     # follow-up on Explain; share 3
    assert p.move == (1, "rephrase", "A", E)
    p.scope(entry("A", "supervised", "wrote"), [rank("A", 3, types=[E, J])])                        # share 2: one turn, for Justify
    assert current_plan(p.record).shares == {"A": 2} and p.move == (3, "ask", "A", J)
    # The same when the share has room but the pool has only one turn.
    p = Play(rank("C"), rank("A"), maximum=5).turn().turn().turn("answer", *full("C", J, C))        # pool 2
    p.turn("answer", *full("A", J, C)).turn("rephrase")
    assert p.move == (1, "rephrase", "A", E) and current_plan(p.record).pool == 1
    again = Checklist(topic="A", focus="A1", items=[*checklist("A").items, item("more", J, "A1")]).seal()
    p.scope(entry("A", "analysed"), [rank("C"), rank("A")], again)                                  # Justify is open again
    assert p.move == (3, "ask", "A", J)


def test_v6_a_share_is_never_less_than_what_was_used():
    p = Play(rank("A"), rank("B")).turn().turn().turn().turn()                                      # 4 of 5
    p.scope(entry("A"), [rank("B")]).scope(entry("A", "designed"), [rank("A", 3), rank("B")])       # the table now gives 3
    assert current_plan(p.record).shares["A"] == 4


def test_v6_an_added_role_gives_the_share_in_the_table_and_no_more():
    """So a type can be left without a turn here: the old share had none for it. Reported to the lead session."""
    p = Play(rank("A", types=[E]), roles=["wrote"]).turn().turn()                                   # 2 of 2
    p.scope(entry("A", "wrote", "designed"), [rank("A", 3)])
    assert current_plan(p.record).shares == {"A": 3} and p.move == (3, "ask", "A", J)
    assert p.turn("answer", *full("A", J)).next.close_reason == "limit_reached"                     # Critique was never asked


def test_v7_a_late_follow_up_needs_a_usable_answer():
    def after(kind):
        """A is opened by the pool while B waits, so the follow-up on A has to wait."""
        p = Play(rank("C"), rank("A"), rank("B"), maximum=5)
        p.turn("answer", *full("C"))
        p.turn(kind)
        if kind == "wrong_question":
            p.turn(kind)
        p.turn("answer", *full("A", J, C))
        return p.turn("answer", *full("B")).move
    assert after("answer") == (5, "probe", "A", E)
    p = Play(rank("C"), rank("A"), rank("B"), maximum=5).turn("answer", *full("C"))
    p.turn().turn("answer", *full("A", J)).turn("answer", *full("A", C)).turn("answer", *full("B"))
    assert p.used == 5 and p.next.close_reason == "limit_reached"              # the follow-up on A had no turn
    assert after("dont_know") == after("skip") == after("wrong_question") == (7, "close", None, None)


def test_v7_a_late_follow_up_respects_the_full_share():
    p = Play(rank("A", 2), rank("B"))
    p.turn().turn().turn().turn("answer", *full("A", C))                       # Justify partial, but A has used its 4
    p.turn("answer", *full("B"))
    assert current_plan(p.record).pool == 4 and p.next.close_reason == "nothing_left"


def test_v8_without_follow_ups_the_plan_is_the_same():
    on, off = Play(rank("A"), rank("B")), Play(rank("A"), rank("B"), followups=False)
    assert on.record.plan == off.record.plan and on.record.shown_limit == off.record.shown_limit
    assert off.finish() == [("ask", t, y) for t in "AB" for y in EJC]
    assert off.next.close_reason == "nothing_left"


def test_v9_neutral_topics_have_the_same_moves():
    plain, neutral = Play(rank("A"), rank("B")), Play(rank("A"), rank("B"), neutral_topics=["A"])
    while plain.next.move != "close":
        a, b = plain.next, neutral.next
        assert a.model_copy(update={"neutral": b.neutral}) == b
        assert b.neutral == (b.move == "probe" and b.topic == "A")
        plain.turn(), neutral.turn()
    p = Play(rank("A"), neutral_topics=["A"]).turn().turn("unreadable")
    assert p.next.move == "ask_again" and p.next.neutral                       # a repaired neutral follow-up stays neutral
    with pytest.raises(ValueError, match="the next move is"):
        p.add(Asked(turn=3, topic="A", move="ask_again", type=E, text="?"))


@pytest.mark.parametrize("kind, new, second", [("answer", True, "disclosure"), ("answer", False, "reflection"), ("skip", False, "reflection")])
def test_v10_optional_questions(kind, new, second):
    p = Play(rank("A", types=[E]), exploratory=True).turn("answer", *full("A", E))
    assert p.move == (6, "experience", None, None)
    assert p.ask() and allowed_replies(p.record) == {"answer", "dont_know", "skip", "unreadable"}
    p.reply(kind, new_choice=new)
    assert p.move == (6, second, None, None)
    p.turn("answer", new_choice=True)
    assert p.next.close_reason == "nothing_left" and p.used == 1


def test_v10_optional_questions_come_after_the_limit_but_not_with_an_empty_scope():
    p = Play(*(rank(t) for t in "ABCD"), exploratory=True)
    assert p.finish()[-2:] == [("experience", None, None), ("reflection", None, None)]
    assert p.next.close_reason == "limit_reached" and p.used == 15
    p = Play(rank("A"), exploratory=True).turn("not_my_part").scope(entry("A"), [])
    assert p.next.close_reason == "scope_empty"


def test_v11_reason_for_closing():
    p = Play(rank("A")).turn("answer", *full("A"))
    for reason in ("limit_reached", "scope_empty"):
        with pytest.raises(ValueError, match="not close"):
            append(p.record, Closed(reason=reason))
    assert append(p.record, Closed(reason="nothing_left"))
    p = Play(rank("A"))
    with pytest.raises(ValueError, match="not close"):
        p.add(Closed(reason="nothing_left"))
    states = [p.record, p.ask().record, p.add(Paused(by="system")).record, Play(rank("A")).turn("not_my_part").record]
    for r in states:
        for reason in ("author_stopped", "system_unavailable"):
            assert facts(append(r, Closed(reason=reason))).closed.reason == reason


@pytest.mark.parametrize("item, result, quote, kept", [
    ("A1e1", "met_checked", "some words", True), ("A1e1", "met_checked", "Some words", False), ("A1e1", "met_unchecked", "other", False),
    ("A1e1", "met_checked", None, False), ("A1e1", "restates", "", False), ("A1e1", "differs", None, False),
    ("A1e1", "not_shown", None, True), ("A1e1", "undetermined", None, True), ("A1e1", "not_shown", "invented", False),
    ("B1e1", "met_checked", "words", True), ("Z1e1", "not_shown", None, False), ("C1e1", "met_checked", "words", False)])
def test_v12_a_reading_without_its_quotation_is_dropped(item, result, quote, kept):
    p = Play(rank("A"), rank("B"), rank("C"))
    p.ask().reply("not_my_part").scope(entry("A"), [rank("B"), rank("C")])
    p.scope(entry("A", "designed"), [rank("A"), rank("B"), rank("C")], checklist("A"))
    p.scope(entry("C"), [rank("A"), rank("B")]).ask()                          # C has left
    reading = Reading(item=item, result=result, quote=quote, matched=[Match(node=item[:2])] if result == "met_checked" else [])
    other = Reading(item="A1j1", result="not_shown")                           # so that the answer is usable (V14)
    p.add(Replied(turn=2, reply="answer", text="some words", readings=[reading, other]))
    last = p.record.events[-1]
    assert (last.readings, last.dropped) == (([reading, other], []) if kept else ([other], [reading]))


@pytest.mark.parametrize("kind, matched, result, kept, became", [
    ("open", ["A1"], "met_checked", ["A1"], "met_checked"),
    ("open", ["A1", "B1"], "met_checked", ["A1"], "met_checked"),              # the wrong match goes, the right one is enough
    ("open", ["B1"], "met_checked", [], "met_unchecked"), ("open", [], "met_checked", [], "met_unchecked"),
    ("open", ["B1"], "not_shown", [], "not_shown"),
    ("content", [], "met_checked", [], "met_checked"), ("content", ["B1"], "met_checked", [], "met_checked")])
def test_v12_only_matches_on_the_sealed_item_count(kind, matched, result, kept, became):
    c = checklist("A")
    c = Checklist(topic="A", focus="A1", items=[i.model_copy(update={"kind": kind}) for i in c.items]).seal()
    p = Play(rank("A"))
    p.record = start("X", graph(), [entry("A", "designed")], [rank("A")], [c], Settings(max_questions=15))
    given = Reading(item="A1e1", result=result, quote="some words", matched=[Match(node=n) for n in matched])
    p.ask().add(Replied(turn=1, reply="answer", text="some words", readings=[given]))
    last = p.record.events[-1]
    assert [(r.result, [m.node for m in r.matched]) for r in last.readings] == [(became, kept)]
    assert last.dropped == ([] if (became, kept) == (result, matched) else [given])
    assert facts(p.record).items["A1e1"].met == (result == "met_checked")      # a wrong match costs the author nothing


def test_v12_a_match_to_another_alternative_is_not_the_same_match():
    r = NOOR.model_copy(update={"events": NOOR.events[:3]})
    reply = NOOR.events[3]
    wrong = [x.model_copy(update={"matched": [Match(node="D1", alternative=1)]}) if x.item == "Q1" else x for x in reply.readings]
    last = append(r, reply.model_copy(update={"readings": wrong})).events[-1]
    assert next(x for x in last.readings if x.item == "Q1").result == "met_unchecked" and len(last.dropped) == 1


def test_v14_an_answer_needs_a_usable_reading():
    unclear, invented = Reading(item="A1e1", result="undetermined"), Reading(item="A1e2", result="met_checked", quote="invented")
    p = Play(rank("A"), exploratory=True).ask()
    give = lambda kind, *readings: Replied(turn=1, reply=kind, text="some words", readings=list(readings))
    for readings in ([], [unclear], [unclear, invented], [invented]):
        with pytest.raises(ValueError, match='record the reply as "unreadable"'):
            append(p.record, give("answer", *readings))
        assert append(p.record, give("wrong_question", *readings))             # a dispute is always accepted
        assert append(p.record, give("unreadable", *readings))
    for fine in (Reading(item="A1e2", result="not_shown"), Reading(item="A1j1", result="met_unchecked", quote="words")):
        assert append(p.record, give("answer", unclear, fine))
    p.reply("answer", *full("A"))
    assert p.move[1] == "experience" and p.turn("answer")                      # an optional answer needs no reading


def test_v15_a_focus_that_comes_back_keeps_its_credit():
    p = Play(rank("A"), rank("B")).turn("answer", "A1e1", "A1j2")
    there = [rank("A", focus=2), rank("B")]
    new = lambda *keep: Checklist(topic="A", focus="A1", items=[item(f"new{y[0]}", y, "A1") for y in EJC]
                                  + [i for i in checklist("A").items if i.id in keep]).seal()

    def both_ways(r):
        for keep in ([], ["A1e1"], ["A1e2", "A1j2"]):
            with pytest.raises(ValueError, match="must keep items already met"):
                append(r, ScopeChanged(entry=entry("A", "analysed"), ranking=[rank("A"), rank("B")], checklists=[new(*keep)]))
        r = append(r, ScopeChanged(entry=entry("A", "analysed"), ranking=[rank("A"), rank("B")], checklists=[new("A1e1", "A1j2")]))
        assert facts(r).missing("A", J) == ["newj"]
    both_ways(p.record)                                                        # a new checklist for the same focus
    both_ways(p.scope(entry("A", "framed"), there, checklist("A", 2)).record)  # the focus went to A2 and comes back


def test_v16_a_follow_up_has_its_own_repairs():
    p = Play(rank("A")).turn("unreadable").turn("rephrase").turn("wrong_question")
    assert [t.asked.move for t in facts(p.record).turns] == ["ask", "ask_again", "rephrase"] and p.move[1] == "re_ask"
    p.turn("answer").turn("unreadable").turn("rephrase").turn("unreadable")    # ask again is used up for the follow-up
    assert p.move == (3, "ask", "A", J)


def test_v13_the_limit_shown_depends_on_topics_and_roles_only():
    s = Settings(max_questions=30)
    roles = lambda *r, **k: shown_limit([entry("A", *r, **k)], s)
    assert [roles("designed"), roles("supervised"), roles("wrote"), roles("supervised", "wrote")] == [5, 4, 2, 5]
    assert [roles("reviewed"), roles("reviewed", discuss=True), roles()] == [0, 2, 0]
    assert shown_limit([entry("A", "wrote")], Settings(max_questions=30, role_matching=False)) == 5
    assert shown_limit(NOOR.scope, NOOR.settings) == 15
    assert shown_limit([entry(t, "designed") for t in "ABCD"], Settings(max_questions=15)) == 15
    tiers = [Play(rank("A", p), rank("B", p)).record.shown_limit for p in (1, 2, 3)]
    assert tiers == [10, 10, 10]


def test_v13_the_limit_never_goes_down():
    p = Play(rank("A"), rank("B"), maximum=30).turn("not_my_part").scope(entry("A"), [rank("B")])
    assert current_limit(p.record) == 10
    p.scope(entry("C", "designed"), [rank("B"), rank("C", 3)], checklist("C"))
    assert current_plan(p.record).total == 13 and current_limit(p.record) == 15        # 13 would show that C is not P1


# ---------- a change of scope can meet a question in progress ----------

def test_types_already_asked_stay_asked_when_the_focus_changes():
    p = Play(rank("A"), rank("B"), roles=["designed", "wrote"]).turn()                   # Explain on A1, partial
    p.scope(entry("A", "designed"), [rank("A", focus=2), rank("B")], checklist("A", 2))
    assert p.move == (3, "ask", "A", J)                                                  # no second Explain, no follow-up about A1


def test_a_waiting_repair_is_dropped_when_its_question_leaves():
    p = Play(rank("A"), rank("B"), roles=["designed", "wrote"]).turn("rephrase")
    gone = append(p.record, ScopeChanged(entry=entry("A"), ranking=[rank("B")]))
    assert (next_move(gone).move, next_move(gone).topic) == ("ask", "B")
    p.scope(entry("A", "designed"), [rank("A", focus=2), rank("B")], checklist("A", 2))
    assert p.move == (3, "ask", "A", E)                                                  # asked afresh about A2


def test_a_waiting_repair_keeps_its_turn_when_the_share_gets_smaller():
    p = Play(rank("A"), roles=["designed", "supervised"]).turn().turn().turn().turn()    # two types, each followed up
    p.turn("rephrase").scope(entry("A", "supervised"), [rank("A", types=[J, C])])
    assert current_plan(p.record).shares == {"A": 5} and p.move == (1, "rephrase", "A", C)


def test_credit_stays_when_a_topic_comes_back():
    p = Play(rank("A"), rank("B")).turn("answer", *full("A", E))
    p.scope(entry("A"), [rank("B")]).scope(entry("A", "designed"), [rank("B"), rank("A")], checklist("A"))
    f = facts(p.record)
    assert f.missing("A", E) == [] and f.missing("A", J) == full("A", J)
    assert p.move == (3, "ask", "A", J)


# ---------- pausing (10.5) ----------

def test_the_same_question_waits_after_a_pause():
    p = Play(rank("A")).ask().add(Paused(by="author"))
    assert allowed_replies(p.record) == set() and facts(p.record).waiting.turn == 1
    with pytest.raises(ValueError, match="paused"):
        p.reply()
    p.add(Resumed())
    assert facts(p.record).waiting.turn == 1 and p.reply().move == (2, "probe", "A", E)


def test_pausing_changes_no_later_move():
    """A pause after every event of Noor's interview: the rest can still be appended and gives the same moves."""
    for at in range(len(NOOR.events)):
        a = b = NOOR.model_copy(update={"events": []})
        for i, e in enumerate(NOOR.events):
            if i == at:
                b = append(append(b, Paused(by="author")), Resumed())
            if e.event in ("asked", "closed"):
                assert next_move(a) == next_move(b)
            a, b = append(a, e), append(b, e)


def test_pause_due_after_two_questions_the_system_could_not_read():
    p = Play(rank("A"), rank("B"))
    p.turn("unreadable").turn("unreadable").turn("unreadable")
    assert not pause_due(p.record)                        # the second question can still be asked again
    p.turn("unreadable")
    assert pause_due(p.record)
    p.add(Paused(by="system"))
    assert not pause_due(p.record)
    assert not pause_due(p.add(Resumed()).record)         # not at once again
    p.turn("skip")
    for _ in range(4):
        p.turn("unreadable")
    assert pause_due(p.record)                            # an earlier pause does not count for later trouble
    p = Play(rank("A"), rank("B")).turn("unreadable").turn("unreadable").turn("skip").turn("unreadable").turn("unreadable")
    assert not pause_due(p.record)                        # not in a row


# ---------- events that are refused ----------

def test_start_refuses_bad_checklists():
    def begin(*lists, ranking=(rank("A"), rank("B")), scope=(entry("A", "designed"), entry("B", "designed"))):
        return start("X", graph(), list(scope), list(ranking), list(lists), Settings(max_questions=15))
    a, b = checklist("A"), checklist("B")
    assert begin(a, b)
    same = Checklist(topic="B", focus="B1", items=b.items + a.items[:1]).seal()
    for lists, message in [((a, b.model_copy(update={"fingerprint": None})), "not sealed"),
                           ((a, b.model_copy(update={"items": b.items[1:]})), "not sealed"),
                           ((a,), "no checklist for its focus"), ((a, checklist("B", 2)), "no checklist for its focus"),
                           ((a, same), "used twice"), ((a, checklist("B", types=[E, J])), "no checklist item"),
                           ((a, b, checklist("B", 2)), "two checklists")]:
        with pytest.raises(ValueError, match=message):
            begin(*lists)
    with pytest.raises(ValueError, match="not in scope"):
        begin(a, b, scope=[entry("A", "designed"), entry("B", "reviewed")])
    with pytest.raises(ValueError, match="ranked twice"):
        begin(a, b, ranking=[rank("A"), rank("A")])
    with pytest.raises(ValueError, match="not in the graph"):
        begin(a, b, scope=[entry("A", "designed"), entry("B", "designed"), entry("Z", "designed")])


def test_illegal_events_are_refused_and_change_nothing():
    p = Play(rank("A"), rank("B"), roles=["designed", "wrote"])
    good = dict(turn=1, topic="A", move="ask", type=E, text="?")
    answer = Replied(turn=1, reply="answer", text="x")

    def refused(message, *events):
        before = p.record.model_dump_json()
        for e in events:
            with pytest.raises(ValueError, match=message):
                append(p.record, e)
        assert p.record.model_dump_json() == before
    refused("nothing was asked", answer)
    refused("the next move is", *(Asked(**good | x) for x in ({"topic": "B"}, {"type": J}, {"move": "probe"}, {"neutral": True})))
    refused("must be turn 1", Asked(**good | {"turn": 2}))
    refused("not paused", Resumed())
    p.ask()
    refused("not been answered", Asked(**good | {"turn": 2}), Closed(reason="nothing_left"))
    refused("turn 1 is waiting", Replied(turn=2, reply="answer"))
    refused("a question is waiting", ScopeChanged(entry=entry("A"), ranking=[rank("B")]))
    p.reply("not_my_part")
    two = checklist("A", 2)
    changed = lambda e, ranking, *lists: ScopeChanged(entry=e, ranking=ranking, checklists=list(lists))
    left = entry("A", "wrote")
    refused("not sealed", changed(left, [rank("A", focus=2), rank("B")], two.model_copy(update={"fingerprint": None})))
    refused("no checklist for its focus", changed(left, [rank("A", focus=2), rank("B")]))
    refused("only its own topic", changed(entry("A"), []), changed(entry("A"), [rank("B"), rank("C")]))
    refused("not in scope", changed(entry("A"), [rank("A"), rank("B")]))
    stolen = Checklist(topic="A", focus="A2", items=two.items + [checklist("B").items[0]]).seal()
    reworded = Checklist(topic="A", focus="A1", items=[i.model_copy(update={"text": "easier"}) for i in checklist("A").items]).seal()
    refused("already used", changed(left, [rank("A", focus=2), rank("B")], stolen), changed(left, [rank("A"), rank("B")], reworded))
    refused("confirm the change", Asked(**good | {"turn": 2}), Closed(reason="nothing_left"))
    p.scope(entry("A"), [rank("B")]).turn("answer", *full("B"))
    refused("nothing more can be asked", Asked(turn=3, topic="B", move="ask", type=E, text="?"))
    p.add(Closed(reason="nothing_left"))
    refused("closed", Resumed(), Paused(by="author"), Closed(reason="author_stopped"), answer, changed(entry("A"), []))
    with pytest.raises(ValueError, match="closed"):
        p.next


# ---------- random interviews ----------

ALLOWED = {"designed": EJC, "analysed": EJC, "supervised": (J, C), "wrote": (E,), "reviewed": (E,)}


class Invented:
    """One random interview. Roles, ranks, replies, readings and changes of scope all come from one seed."""

    def __init__(self, seed):
        self.rng = random.Random(seed)
        rng = self.rng
        self.added, self.focus, self.moves = 0, {}, []
        self.mood = rng.choice([[8, 1, 1, 1, 1, 1, 1], [3, 1, 1, 1, 2, 2, 2], [20, 0, 1, 0, 0, 0, 0], [1, 1, 1, 3, 1, 1, 1]])
        self.good = rng.choice([0.1, 0.5, 0.9])                       # how likely an item is met
        self.settings = Settings(max_questions=rng.choice([5, 7, 10, 15, 20, 30]), exploratory=rng.random() < .3,
                                 followups=rng.random() < .85, role_matching=rng.random() < .7,
                                 neutral_topics=rng.sample("ABCDEFGHI", 3))
        self.record, self.ranks, self.count = None, {}, 0
        self.scope = {t: self.roles(t) for t in rng.sample("ABCDEFGHI", rng.randint(1, 8))}
        lists = [c for t in self.scope for c in self.place(t)]
        self.record = start("X", GRAPH, list(self.scope.values()), self.ranking(), lists, self.settings)

    def roles(self, topic):
        return entry(topic, *self.rng.sample(list(ALLOWED), self.rng.randint(1, 3)), discuss=self.rng.random() < .5)

    def place(self, topic):
        """Rank the topic for its present roles, half of the time with a new focus. Returns the new checklists."""
        self.ranks.pop(topic, None)
        types = list(allowed(self.scope[topic], self.settings))
        if not types:
            return []
        self.rng.shuffle(types)
        new = topic not in self.focus or self.rng.random() < .5
        if new:
            self.focus[topic] = self.rng.randint(1, 3)                # can be the same focus again, or an earlier one
        self.ranks[topic] = rank(topic, self.rng.randint(1, 4), types, self.focus[topic])
        return [self.checklist(topic, f"{topic}{self.focus[topic]}")] if new else []

    def checklist(self, topic, focus):
        """New items, and the items that were already met for this focus (V15)."""
        self.count += 1
        items = [item(f"{focus}{y[0]}{n}-{self.count}", y, focus) for y in EJC for n in range(self.rng.randint(1, 2))]
        return Checklist(topic=topic, focus=focus, items=items + self.met(focus)).seal()

    def met(self, focus):
        return [s.item for i, s in facts(self.record).items.items() if s.met and i.startswith(focus)] if self.record else []

    def ranking(self):
        order = list(self.ranks.values())
        self.rng.shuffle(order)
        return sorted(order, key=lambda r: r.placed)

    def change(self, topic, new):
        self.scope[topic] = new
        e = ScopeChanged(entry=new, ranking=[], checklists=self.place(topic))
        e.ranking = self.ranking()
        for c in e.checklists:
            for lost in self.met(c.focus)[:1]:
                short = Checklist(topic=topic, focus=c.focus, items=[i for i in c.items if i != lost]).seal()
                with pytest.raises(ValueError, match="must keep items already met"):
                    append(self.record, e.model_copy(update={"checklists": [short]}))
        return e

    def event(self):
        """Any legal next event."""
        rng, f = self.rng, facts(self.record)
        if f.paused:
            return Resumed()
        if rng.random() < .03:
            return Paused(by=rng.choice(["author", "system"]))
        if rng.random() < .002:
            return Closed(reason=rng.choice(["author_stopped", "system_unavailable"]))
        if f.waiting:
            kinds = ["answer", "dont_know", "skip", "not_my_part", "rephrase", "wrong_question", "unreadable"]
            ok = allowed_replies(self.record)
            weights = [w * (k in ok) for k, w in zip(kinds, self.mood)]
            return Replied(turn=f.waiting.turn, reply=rng.choices(kinds, weights)[0], text="some words", new_choice=rng.random() < .5)
        if f.awaiting_scope:
            topic = f.turns[-1].asked.topic
            kept, discuss = list(self.scope[topic].roles), self.scope[topic].discuss
            kept.remove(rng.choice([r for r in kept if r != "reviewed" or discuss]))
            return self.change(topic, entry(topic, *(kept if rng.random() < .8 else []), discuss=discuss))
        if rng.random() < .06 and self.added < 4:
            self.added += 1                                           # an author who adds topics for ever is never finished
            topic = rng.choice("ABCDEFGHI")
            return self.change(topic, self.roles(topic) if rng.random() < .8 else entry(topic))
        m = next_move(self.record)
        self.moves.append(m)
        if m.move == "close":
            return Closed(reason=m.close_reason)
        return Asked(turn=len(f.turns) + 1, topic=m.topic, move=m.move, type=m.type, text="?", neutral=m.neutral)

    def read(self, e):
        """Random readings for the type that was asked, and sometimes for any other item in scope."""
        rng, f = self.rng, facts(self.record)
        for r in f.ranking:
            for i in f.checklists[r.topic].items:
                asked = (r.topic, i.type) == (f.waiting.topic, f.waiting.type)
                if asked or rng.random() < .05:
                    result = rng.choice(["met_checked", "met_unchecked"]) if rng.random() < self.good else \
                        rng.choice(["not_shown", "restates", "differs", "undetermined"])
                    matched = [Match(node=n) for n in rng.choice([[i.id[:2]], [i.id[:2]], [i.id[:2], "Z9"], ["Z9"], []])]
                    e.readings.append(Reading(item=i.id, result=result, matched=matched, quote="some words" if rng.random() < .97 else "invented"))


GRAPH = graph()


def allowed(new, settings):
    """Types this entry allows (8.2), in the usual order."""
    roles = [r for r in new.roles if r != "reviewed" or new.discuss]
    return EJC if roles and not settings.role_matching else [y for y in EJC if any(y in ALLOWED[r] for r in roles)]


def open_types(f, r):
    """Types without an answer that still have something to show. Worked out apart from the code under test."""
    def done(y):
        turns = f.about(r.topic, y)
        last = turns[-1] if turns else None
        repaired = "ask_again" in [t.asked.move for t in turns[max((i for i, t in enumerate(turns) if t.asked.move == "ask"), default=0):]]
        return last and (any(t.asked.move == "probe" for t in turns) or last.kind in ("answer", "dont_know", "skip")
                         or last.kind == "unreadable" and repaired or last.kind == "wrong_question" and last.counted)
    return [y for y in r.types if f.missing(r.topic, y) and not done(y)]


def check_share(before, old, after, new):
    """V6, for the change of scope that is the last event. old and new are the shares before and after it."""
    e, f = after.events[-1], facts(after)
    topic = e.entry.topic
    assert {t: n for t, n in old.items() if t != topic} == {t: n for t, n in new.items() if t != topic}
    if topic in old and topic in new:
        roles = lambda f: {r for r in f.scope[topic].roles if r != "reviewed" or f.scope[topic].discuss}
        assert new[topic] <= old[topic] or roles(f) - roles(facts(before))
        r = next(r for r in f.ranking if r.topic == topic)
        assert new[topic] - f.spent(topic) >= min(old[topic] - f.spent(topic), len(open_types(f, r)))


def check_follow_up(record, plan):
    """If a follow-up or its repair was just asked, every open type in the topic can still get a turn (10.3)."""
    f = facts(record)
    asked = f.waiting
    if asked.topic and any(t.asked.move == "probe" for t in f.about(asked.topic, asked.type)):
        r = next(r for r in f.ranking if r.topic == asked.topic)
        assert min(plan.shares[r.topic] - f.spent(r.topic), plan.total - f.used) > len(open_types(f, r))


def check_reply(given, record):
    """V12 and V14: what was kept, and that nothing is lost without a trace."""
    e, f = record.events[-1], facts(record)
    for r in e.readings:
        sealed = f.items[r.item].item
        assert r.quote in e.text and all(m in sealed.matches for m in r.matched)
        assert r.result != "met_checked" or r.matched
        assert r in given.readings or any(d.item == r.item for d in e.dropped)
    assert all(d in given.readings for d in e.dropped) and len(given.readings) == len([r for r in e.readings if r in given.readings]) + len(e.dropped)


def check(record, changed, limit):
    """What must be true after every event (spec 10.3 and 10.4). Returns the plan."""
    f, plan = facts(record), current_plan(record)
    assert f.used <= plan.total <= limit <= record.settings.max_questions
    assert plan.pool >= 0
    assert all(f.spent(t) <= share for t, share in plan.shares.items())
    asked, probed, repairs = Counter(), Counter(), Counter()
    for i, t in enumerate(f.turns):
        key = t.asked.topic, t.asked.type
        if t.asked.move in REPAIRS:
            repairs[t.asked.move] += 1
            assert repairs[t.asked.move] == 1, "one repair of each kind for a question"
            continue
        repairs.clear()
        if t.asked.move == "probe":
            probed[key] += 1
        elif t.asked.move == "ask":
            # An "ask" may come back only when a change of scope took away the question before it was answered (V5).
            last = next((x for x in reversed(f.turns[:i]) if (x.asked.topic, x.asked.type) == key), None)
            unanswered = last and (last.kind in ("not_my_part", "rephrase", "unreadable") or last.kind == "wrong_question" and not last.counted)
            assert not asked[key] or (changed and unanswered)
            asked[key] += 1
    assert all(n == 1 for n in probed.values())
    assert sum(t.asked.move in EXPLORATORY for t in f.turns) <= 2
    return plan


def check_end(record):
    """Every guaranteed topic was reached, unless the author stopped or the answers had already met all its items."""
    f, plan = facts(record), current_plan(record)
    if f.closed.reason in ("author_stopped", "system_unavailable"):
        return
    still = any(e.event == "scope_changed" for e in record.events)
    if f.closed.reason == "nothing_left":
        assert all(f.about(r.topic, y) or not f.missing(r.topic, y) for r in f.ranking for y in r.types)
    elif f.closed.reason == "limit_reached":
        assert plan.pool == 0 or any(f.spent(t) == share for t, share in plan.shares.items())
    for r in f.ranking:
        if r.topic in plan.chosen:
            assert f.about(r.topic) or not any(f.missing(r.topic, y) for y in r.types)
            if not still:
                assert all(f.about(r.topic, y) or not f.missing(r.topic, y) for y in r.types)


def play_at_random(seed):
    """One interview from start to end, checked after every event. Returns its events and the reason for closing."""
    x, changed = Invented(seed), False
    plan, limit = current_plan(x.record), x.record.shown_limit
    for _ in range(400):
        e = x.event()
        if e.event == "replied" and e.reply in ("answer", "wrong_question"):
            x.read(e)
        before = x.record
        try:
            x.record = append(x.record, e)
        except ValueError as error:                                   # V14: then the caller records it as unreadable
            good = [r for r in e.readings if r.quote == "some words" and r.result != "undetermined"]
            assert "unreadable" in str(error) and e.reply == "answer" and not good
            e = Replied(turn=e.turn, reply="unreadable", text=e.text, dropped=e.readings)
            x.record = append(x.record, e)
        changed = changed or e.event == "scope_changed"
        limit = current_limit(x.record) if e.event == "scope_changed" else limit      # nothing else can change it
        old, plan = plan, check(x.record, changed, limit)
        if e.event == "scope_changed":
            check_share(before, old.shares, x.record, plan.shares)
        elif e.event == "replied" and e.reply != "unreadable":
            check_reply(e, x.record)
        elif e.event == "asked":
            check_follow_up(x.record, plan)
        if e.event == "closed":
            break
    assert x.record.events[-1].event == "closed", "it did not end"
    check_end(x.record)
    assert limit == current_limit(x.record)
    # The saved file gives the same moves again, also without its pauses.
    saved = Record.model_validate_json(x.record.model_dump_json())
    assert saved == x.record
    events, again = [e for e in saved.events if e.event not in ("paused", "resumed")], []
    for i, e in enumerate(events):
        if e.event in ("asked", "closed") and len(again) < len(x.moves):
            again.append(next_move(saved.model_copy(update={"events": events[:i]})))
    assert again == x.moves, "the saved record gave other moves"
    return Counter(e.event for e in saved.events), saved.events[-1].reason


def play_block(seeds):
    reasons, events = Counter(), Counter()
    for seed in seeds:
        try:
            seen, reason = play_at_random(seed)
        except (Exception, pytest.fail.Exception) as error:           # the second is not an Exception, and cannot be sent back
            raise AssertionError(f"play_at_random({seed}) failed: {error!r}") from None
        reasons[reason] += 1
        events += seen
    return reasons, events


def test_random_interviews_keep_every_limit():
    """5,000 interviews in six processes, only to save time: each one depends on its own seed alone."""
    reasons, events = Counter(), Counter()
    with ProcessPoolExecutor(6) as pool:
        for r, e in pool.map(play_block, [range(k, 5000, 6) for k in range(6)]):
            reasons += r
            events += e
    assert sum(reasons.values()) == 5000
    assert min(reasons[k] for k in ("nothing_left", "limit_reached", "scope_empty", "author_stopped", "system_unavailable")) > 20
    assert events["scope_changed"] > 4000 and events["paused"] > 4000


def test_taking_a_dropped_role_back_does_not_raise_the_limit():
    """V13. The topic can never use more than before, so a higher limit would only hint at its tier."""
    p = Play(rank("A", 1), roles=["designed", "wrote"])
    assert current_limit(p.record) == 5
    p.ask().reply("not_my_part").scope(entry("A", "wrote"), [rank("A", 3, [E])])
    p.scope(entry("A", "designed", "wrote"), [rank("A", 1)])
    assert current_limit(p.record) == 5


def test_pause_after_five_unreadable_answers_since_the_last_pause():
    """V17. Here no two questions in a row fail for good, so only the count can stop it."""
    p = Play(*(rank(t, 1) for t in "ABC"))
    for n in range(1, 6):
        assert not pause_due(p.record)
        p.turn("unreadable")
        if n < 5:
            p.turn("skip")
    assert pause_due(p.record)
    p.add(Paused(by="system")).add(Resumed())
    assert not pause_due(p.record)
