"""The example run through the same calls the pages make."""
import json
import random
from pathlib import Path

import pytest

import paperviva
from paperviva.model import Record, ScopeEntry
from paperviva.report import build_report
from paperviva.scripted import Scripted
from paperviva.session import ROLES, Interview, Refused, replay
from paperviva.transcript import facts
from test_formats import EX, load_graph, load_record

SECRET = ["tier", "rule", "missing", "plan", "pool", "share", "focus", "checklist", "critical", "P1", "W1", "explain", "critique", "justify", "limit_reached"]


def fresh(tmp_path):
    h = Scripted.load(EX)
    return Interview(tmp_path, h.graph, h)


def noor(i):
    i.begin("Noor", load_record().scope)


def follow_examples(i):
    for _ in range(40):
        view = i.author_view()
        if view["step"] != "question":
            return view
        e = view["example"]
        i.reply(view["turn"], e["reply"], e["text"], tuple(r["id"] for r in view["my_roles"]) if e["reply"] == "not_my_part" else ())


def test_the_example_answers_give_the_stored_interview(tmp_path):
    i = fresh(tmp_path)
    noor(i)
    assert follow_examples(i)["step"] == "finished"
    assert i.record == load_record()
    assert fresh(tmp_path).record == i.record                                  # and it survives a restart


def test_the_author_sees_nothing_about_the_ranking(tmp_path):
    i = fresh(tmp_path)
    first = i.author_view()
    assert [t["name"] for t in first["topics"]] == [t.name for t in load_graph().topics] and set(first["topics"][0]) == {"id", "name", "pages"}
    noor(i)
    while (view := i.author_view())["step"] == "question":
        text = json.dumps({k: v for k, v in view.items() if k != "my_roles"})
        assert not [w for w in SECRET if f'"{w}' in text], text
        assert set(view) == {"title", "name", "interview", "service", "answered", "limit", "earlier", "step", "turn", "question", "buttons", "break", "part", "my_roles", "example"}
        e = view["example"]
        i.reply(view["turn"], e["reply"], e["text"], ("analysed",) if e["reply"] == "not_my_part" else ())
    assert set(view) == {"title", "name", "interview", "service", "step"}


def test_the_author_can_pick_a_name_from_the_paper(tmp_path):
    i = fresh(tmp_path)
    assert i.author_view()["authors"] == []                                   # none printed, so the page asks them to type it
    i.graph = i.graph.model_copy(update={"authors": ["Noor Example", "Sam Sample"]})
    assert i.author_view()["authors"] == ["Noor Example", "Sam Sample"]
    i.begin("Somebody Else", load_record().scope)                             # not in the list: a typed name is as good
    assert i.record.author == "Somebody Else" and "authors" not in i.author_view()


def test_the_page_offers_the_names():
    page = (Path(paperviva.__file__).parent / "web" / "interview.js").read_text(encoding="utf-8")
    assert "who(v.authors || []" in page and 'h("option", { value: "other" }, "My name is not in this list")' in page
    assert "We do not tell the service which author is answering" in page and "the text of the paper is sent along with your answers, and your name may be printed there" in page
    assert 'names.map((n, i) => h("option", { value: String(i) }, n))' in page and 'other.hidden ? names[list.value] || "" : typed.value.trim()' in page     # the name that is shown is the one that is sent
    assert '"button:not(:disabled), input:not(:disabled), select:not(:disabled), textarea:not(:disabled)"' in page and "drafts.delete(body.turn + 1);" in page and "again ? drafts.set(now.turn" in page                          # and it stays so while we wait


def test_scope_is_checked_before_the_interview(tmp_path):
    i, scope = fresh(tmp_path), load_record().scope
    assert i.check_scope("Noor", scope) == {"limit": 15, "minutes": 30, "no_question": []}
    carried = [e.model_copy(update={"roles": ["carried_out"] if e.topic == "W1" else []}) for e in scope]
    assert i.check_scope("Noor", carried) == {"limit": 0, "minutes": 0, "no_question": ["W1"]}
    with pytest.raises(Refused):
        i.begin("  ", scope)
    with pytest.raises(Refused):
        i.begin("Noor", scope[:2])
    noor(i)
    with pytest.raises(Refused):
        noor(i)


def test_a_click_that_is_too_late_changes_nothing(tmp_path):
    i = fresh(tmp_path)
    noor(i)
    i.reply(1, "answer", "A completed 80% and B completed 72%.")
    before = i.record
    for turn, kind, text, roles in [(1, "answer", "x", ()), (2, "answer", "  ", ()), (2, "unreadable", "", ()), (2, "nonsense", "", ()),
                                    (2, "not_my_part", "", ()), (2, "not_my_part", "", ("framed",)), (2, "answer", "x" * 5001, ())]:
        with pytest.raises(Refused):
            i.reply(turn, kind, text, roles)
        assert i.record is before
    assert fresh(tmp_path).record == before


def test_own_words_are_never_judged_without_a_reader(tmp_path):
    i = fresh(tmp_path)
    noor(i)
    for _ in range(2):
        i.reply(i.author_view()["turn"], "answer", "Something in my own words.")
    f = facts(i.record)
    assert [t.kind for t in f.turns[:2]] == ["unreadable"] * 2 and f.used == 0 and not any(s.reading for s in f.items.values())


def test_a_repair_never_repeats_the_same_words(tmp_path):
    for clicks in (["rephrase", "wrong_question", "skip"], ["wrong_question", "rephrase", "skip"]):
        i = fresh(tmp_path / clicks[0])
        noor(i)
        seen = []
        for c in clicks:
            seen.append(i.author_view()["question"])
            i.reply(i.author_view()["turn"], c)
        assert len(set(seen)) == 3, seen


def begin(i, **roles):
    i.begin("Noor", [ScopeEntry(topic=t.id, roles=roles.get(t.id, [])) for t in i.graph.topics])


def test_leaving_one_topic_does_not_touch_another(tmp_path):
    """W2 was never theirs. After they leave W4, W3 must not turn into questions about W2's procedure (I13)."""
    i = fresh(tmp_path)
    begin(i, W3=["carried_out"], W4=["carried_out"])
    focus = lambda: next(r.focus for r in facts(i.record).ranking if r.topic == "W3")
    before = focus()
    while facts(i.record).waiting.topic == "W3":
        i.reply(i.author_view()["turn"], "dont_know")
    i.reply(i.author_view()["turn"], "not_my_part", "", ("carried_out",))
    assert focus() == before and list(facts(i.record).scope) == ["W3"]
    r = build_report(i.graph, "Noor", i.record)
    w3 = {o.type: o.outcome for o in r.outcomes if o.topic == "W3"}
    assert len(w3) == 3 and set(w3.values()) == {"not_shown"}


def test_a_dropped_role_takes_its_checklist_items_along(tmp_path):
    i = fresh(tmp_path)
    begin(i, W1=["designed", "wrote"])
    i.reply(1, "not_my_part", "", ("designed",))
    f = facts(i.record)
    assert f.ranking[0].types == ["explain"] and {x.type for x in f.checklists["W1"].items} == {"explain"}


def test_a_damaged_file_is_kept_and_does_not_lock_anyone_out(tmp_path, capsys):
    (tmp_path / "interview.json").write_text("{}", encoding="utf-8")
    i = fresh(tmp_path)
    assert i.author_view()["step"] == "unavailable" and "could not be used" in capsys.readouterr().err
    with pytest.raises(Refused):
        noor(i)
    assert i.file.read_text(encoding="utf-8") == "{}"
    i.start_again()
    noor(i)
    assert i.author_view()["step"] == "question" and (tmp_path / "interview-old-1.json").read_text(encoding="utf-8") == "{}"


def test_a_second_program_cannot_overwrite_an_interview(tmp_path):
    first, second = fresh(tmp_path), fresh(tmp_path)
    noor(first)
    with pytest.raises(Refused):
        noor(second)
    assert fresh(tmp_path).record == first.record


def test_hidden_characters_and_half_an_emoji(tmp_path):
    i = fresh(tmp_path)
    i.begin("No\u202eor", load_record().scope)
    i.reply(1, "dont_know", "a\u202eb \ud83d c \ud83d\ude00")
    assert i.record.author == "Noor" and facts(i.record).turns[0].reply.text == "ab \ufffd c \U0001f600"


def test_pause_stop_and_start_again(tmp_path):
    i = fresh(tmp_path)
    noor(i)
    question = i.author_view()["question"]
    i.pause()
    assert i.author_view()["step"] == "paused" and "question" not in i.author_view()
    with pytest.raises(Refused):
        i.reply(1, "skip")
    i = fresh(tmp_path)
    i.resume()
    assert i.author_view()["question"] == question
    i.stop()
    assert i.finished
    i.start_again()
    assert i.record is None and (tmp_path / "interview-old-1.json").exists() and fresh(tmp_path).record is None


def test_a_record_changed_by_hand_is_refused(tmp_path):
    i = fresh(tmp_path)
    noor(i)
    follow_examples(i)
    raw = json.loads(i.file.read_text(encoding="utf-8"))
    raw["plan"]["total"] = 12
    with pytest.raises(ValueError):
        replay(Record.model_validate(raw), i.graph)


@pytest.mark.parametrize("seed", range(6))
def test_any_path_ends(tmp_path, seed):
    """Random roles and random clicks never get stuck and always survive a restart."""
    rng, h = random.Random(seed), Scripted.load(EX)
    for run in range(25):
        i = Interview(tmp_path / str(run), h.graph, h)
        i.begin("Noor", [ScopeEntry(topic=t.id, roles=rng.sample(list(ROLES), rng.randint(0, 4)), discuss=rng.random() < .5) for t in h.graph.topics])
        for _ in range(150):
            v = i.author_view()
            if v["step"] == "finished":
                break
            if v["step"] == "paused":
                i.resume()
                continue
            e, kind = v["example"], rng.choice([*v["buttons"], "answer", "answer", "answer"])
            text = e["text"] if e and rng.random() < .7 else rng.choice(["", "own words"])
            if kind == "answer" and not text:
                continue
            i.reply(v["turn"], kind, text, tuple(rng.sample([r["id"] for r in v["my_roles"]], 1)) if kind == "not_my_part" else ())
        assert i.finished
        assert Interview(tmp_path / str(run), h.graph, h).record == i.record
