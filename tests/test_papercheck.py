"""The full-paper check (spec 12.4), with a stand-in for the model."""
import json
from time import monotonic, sleep

import pytest

from paperviva import papercheck
from paperviva.llm import NoUsableReply, Unavailable
from paperviva.model import PaperCheck, PaperWords, Point
from paperviva.papercheck import PaperReader, copied, load, mark, said
from paperviva.report import TEXT as SENTENCES, TITLES, build_report, to_markdown
from paperviva.views import report_view
from paperviva.web import App
from test_formats import EX, load_graph, load_record
from test_interviewer import Fake
from test_session import follow_examples

TEXT = "A paper\n\nWe ran it on 100 tasks. Each had 60 seconds.\n\nAll tasks count.\n\nIt covers one region."
ONE = (1, "Why?", "Because each one had a minute.", "each one had a minute", "Each task had a time limit of a minute.")
FOUND = {"why": "", "result": "same", "passage": 1, "quote": "Each had 60 seconds."}
NOWHERE = {"why": "", "result": "not_there", "passage": None, "quote": None}


def reader(text=TEXT, starts=None, **replies):
    return PaperReader(text, Fake(**replies), starts)


def tags(r):
    return [t for t, _ in r.model.seen]


# ---------- reading the paper ----------

def test_every_passage_is_read_once_however_long_the_paper_is(monkeypatch):
    monkeypatch.setattr(papercheck, "PART", 100)
    r = reader("\n\n".join(f"Passage number {n} " + "x" * (n * 7 % 90) for n in range(60)))
    parts = r.parts()
    assert len(parts) > 5 and [n for p in parts for n in p] == list(range(60))
    r = reader("\n\n".join(f"Passage number {n} {'x' * 60}" for n in range(9)), searching={"passages": []}, second_search={"sentences": []})
    assert r.one(*ONE).result == "not_found"
    assert tags(r) == ["searching"] * len(r.parts()) + ["second search"] * len(r.parts()) and len(r.parts()) > 3


def test_pages_come_from_where_each_page_begins():
    r = reader(starts=[0, TEXT.index("All tasks")])
    assert [p for _, p in r.passages] == [1, 1, 2, 2]
    assert [p for _, p in reader().passages] == [None] * 4


def test_a_quotation_must_be_in_the_text():
    assert copied("the “best”  one", 'It is the "best" one.') == 'the "best" one'
    assert copied("the worst one", "It is the best one.") is None and copied("  ", "words") is None


# ---------- the decision ----------

def test_found_with_the_papers_own_words():
    p = reader(starts=[0], searching={"passages": [1]}, comparing=FOUND).one(*ONE)
    assert (p.result, p.paper) == ("same", PaperWords(page=1, quote="Each had 60 seconds."))


def test_words_that_are_not_in_the_paper_decide_nothing():
    p = reader(searching={"passages": [1]}, comparing=FOUND | {"quote": "Each had 90 seconds."}).one(*ONE)
    assert (p.result, p.paper) == ("unclear", None)


def test_not_found_needs_a_second_look():
    r = reader(searching={"passages": [2]}, comparing=NOWHERE, second_search={"sentences": []})
    assert r.one(*ONE).result == "not_found" and "second search" in tags(r)
    replies = iter([NOWHERE, FOUND])
    r = reader(searching={"passages": [2]}, comparing=lambda _: next(replies), second_search={"sentences": [{"passage": 1, "quote": "Each had 60"}]})
    p = r.one(*ONE)
    assert p.result == "same" and p.paper.quote == "Each had 60 seconds."


@pytest.mark.parametrize("broken", ["searching", "comparing", "second_search"])
def test_a_part_that_could_not_be_read_never_becomes_not_found(broken):
    replies = {"searching": {"passages": [2]}, "comparing": NOWHERE, "second_search": {"sentences": []}} | {broken: NoUsableReply("x")}
    assert reader(**replies).one(*ONE).result == "unclear"


def test_a_contradiction_needs_a_second_opinion():
    different = FOUND | {"result": "different"}
    say = lambda x: reader(searching={"passages": [1]}, comparing=different, contradiction={"why": "", "result": x}).one(*ONE)
    assert say("contradicts").result == "different" and say("contradicts").paper
    assert say("both_possible").result == "unclear" and say("both_possible").paper is None


# ---------- a whole interview ----------

def test_only_answers_in_the_authors_words_are_compared():
    record = load_record()
    assert [n for n, _, _ in said(record)] == [1, 2, 4, 6, 7]          # not the skipped, unreadable or "not my part" ones
    r = reader(points=lambda task: {"points": [{"quote": "invented words", "point": "x"}] if "Both are out" in task else []}, searching={"passages": []}, second_search={"sentences": []})
    r.model.name = "stand-in"
    c = r.check(record)
    assert [(p.turn, p.result) for p in c.points] == [(6, "unclear")]  # words the author never said cost nothing and prove nothing


def test_a_service_that_is_down_leaves_nothing_behind():
    with pytest.raises(Unavailable):
        reader(points=Unavailable("down")).check(load_record())


def test_a_saved_check_must_belong_to_this_paper_and_these_answers(tmp_path):
    record, file = load_record(), tmp_path / "c.json"
    text = (EX / "manuscript.txt").read_text(encoding="utf-8")
    good = PaperCheck(mark=mark(text, record), model="m", points=[Point(turn=6, quote="Both are out of the same 100 tasks", result="same", paper=PaperWords(quote="each given the same 100 tasks"))])
    def kept(c, t=text, r=record):
        file.write_text(c.model_dump_json(), encoding="utf-8")
        return load(file, t, r)
    assert load(file, text, record) is None and kept(good) == good
    assert kept(good, text + " changed") is None
    assert kept(good.model_copy(update={"points": [good.points[0].model_copy(update={"quote": "never said"})]})) is None
    assert kept(good.model_copy(update={"points": [good.points[0].model_copy(update={"paper": PaperWords(quote="never written")})]})) is None
    assert kept(good.model_copy(update={"points": [good.points[0].model_copy(update={"paper": None})]})) is None
    file.write_text("{", encoding="utf-8")
    assert load(file, text, record) is None


# ---------- the report ----------

REASON, SECOND = "We count timeouts because we care about every assigned task", "Excluding them removes more failures from B, so B would come out ahead"


def report(*points, record=None):
    return to_markdown(build_report(load_graph(), "Noor", record or load_record(), PaperCheck(mark="m", model="m", points=list(points))))


def test_without_a_check_the_report_is_as_before():
    plain = to_markdown(build_report(load_graph(), "Noor", load_record()))
    assert plain == (EX / "expected_report.md").read_text(encoding="utf-8") and "Compared with the full paper" not in plain


def test_not_found_is_said_only_when_every_part_was_looked_for():
    both = report(Point(turn=2, quote=REASON, result="not_found"), Point(turn=2, quote=SECOND, result="not_found"))
    assert f"**Justify: {TITLES['reasoning_not_found']}.**" in both and "could not confirm it from the manuscript" not in both
    assert f"**Justify: {TITLES['reasoning_given']}.**" in report(Point(turn=2, quote=REASON, result="not_found"))
    mixed = report(Point(turn=2, quote=REASON, result="same", paper=PaperWords(page=1, quote="The study counts every assigned task")), Point(turn=2, quote=SECOND, result="not_found"))
    assert f"**Justify: {TITLES['reasoning_compared']}.**" in mixed
    for key in ("reasoning_compared", "partly_compared"):               # a heading sends the reader to a section by its real name
        assert f'"{SENTENCES["compared"]}"' in TITLES[key]
    assert "## " + SENTENCES["compared"] in mixed


def test_the_report_says_that_meaning_was_looked_for_and_not_words():
    page = report(Point(turn=2, quote=REASON, result="not_found"))
    assert f'- The author said: "{REASON}" (turn 2). We did not find any passage in the paper that conveys this answer.' in page
    two = report(Point(turn=2, quote=REASON, result="not_found"), Point(turn=2, quote=SECOND, result="not_found"))
    assert f'- The author said: "{REASON}"; "{SECOND}" (turn 2). We did not find any passage in the paper that conveys any of these points.' in two
    assert "a passage with the same meaning, not the same words" in page and "not whether a point is true" in page


def test_the_report_does_not_say_two_things_about_one_reason():
    line = "We did not find a stated reason for counting every assigned task"
    same = Point(turn=2, quote=REASON, result="same", paper=PaperWords(page=1, quote="The study counts every assigned task"))
    assert line in report(Point(turn=2, quote=REASON, result="not_found")) and line not in report(same)


def test_a_check_never_changes_an_outcome():
    without = build_report(load_graph(), "Noor", load_record())
    for result in ("same", "part", "different", "not_found", "unclear"):
        p = Point(turn=2, quote=REASON, result=result, paper=PaperWords(page=1, quote="The study counts every assigned task") if result in ("same", "part", "different") else None)
        assert build_report(load_graph(), "Noor", load_record(), PaperCheck(mark="m", model="m", points=[p])).outcomes == without.outcomes


def test_what_the_page_shows_is_what_the_file_says():
    r = build_report(load_graph(), "Noor", load_record(), PaperCheck(mark="m", model="m", points=[
        Point(turn=6, quote="Both are out of the same 100 tasks", result="part", paper=PaperWords(page=1, quote="each given the same 100 tasks"))]))
    s = next(s for s in report_view(r)["sections"] if s["title"] == "Compared with the full paper")
    assert "not about the author" in s["intro"] and "Figures were not read" in s["intro"]
    assert [x["text"] for x in s["lines"]] == ['The author said: "Both are out of the same 100 tasks" (turn 6). The paper says part of this (page 1): "each given the same 100 tasks".']


def test_every_match_shows_the_papers_words_so_that_a_mistake_can_be_seen():
    for result, says in (("same", "says this too"), ("part", "says part of this"), ("different", "says something different")):
        page = report(Point(turn=6, quote="Both are out of the same 100 tasks", result=result, paper=PaperWords(quote="each given the same 100 tasks")))
        assert f'(turn 6). The paper {says} (page not known): "each given the same 100 tasks"' in page


def test_topics_the_author_took_out_are_left_out():
    assert "I didn" not in report(Point(turn=8, quote="I didn't work on the timeout part", result="not_found")).split("Compared with the full paper")[1]


# ---------- the app ----------

def test_the_app_compares_once_after_the_end_and_never_touches_the_record(tmp_path, capsys):
    app = App(EX, tmp_path)
    i = app.interview
    i.begin("Noor", load_record().scope)
    app.model = Fake(points={"points": []})
    assert app.paper_check() is None and app.model.seen == []           # nothing while it is open
    follow_examples(i)
    before = (tmp_path / "interview.json").read_bytes()
    app.model.name = "stand-in"
    assert app.paper_check() == "waiting"
    until = monotonic() + 10
    while (c := app.paper_check()) == "waiting" and monotonic() < until:
        sleep(.02)
    assert isinstance(c, PaperCheck), capsys.readouterr().err
    calls = len(app.model.seen)
    assert app.paper_check() == c and len(app.model.seen) == calls
    assert (tmp_path / "interview.json").read_bytes() == before and "held no points" in app.get("author", "report.md")


def test_a_failed_comparison_leaves_the_report_readable(tmp_path, capsys):
    app = App(EX, tmp_path)
    app.interview.begin("Noor", load_record().scope)
    follow_examples(app.interview)
    app.model = Fake(points=Unavailable("down"))
    app.paper_check()
    until = monotonic() + 10
    while app.paper_check() == "waiting" and monotonic() < until:
        sleep(.02)
    assert app.paper_check() == "failed" and not list(tmp_path.glob("paper-check*"))
    page = app.get("author", "report.md")
    assert "could not compare the answers" in page and "Justify: reasoning given (we could not confirm it from the manuscript)" in page
