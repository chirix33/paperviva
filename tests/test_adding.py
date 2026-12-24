"""Adding a PDF on the page: nothing is sent without a yes, every failure says what to do, and papers never mix."""
import http.client
import json
import shutil
from pathlib import Path
from threading import Event, Thread
from time import monotonic, sleep
from types import SimpleNamespace
from urllib.parse import quote

import pytest

from paperviva import web
from paperviva.adding import PDF, REFUSED, STAGE, STAGES, Adding, folder_name
from paperviva.llm import LimitReached, Model, NoUsableReply, Unavailable
from paperviva.session import Refused
from paperviva.web import App, Desk, serve
from test_formats import EX
from test_reader import PAPER, Fake, make_pdf

OTHER = [PAPER[0], *(p.replace("workflow", "process") for p in PAPER[1:])]


def reader(**answers):
    f = Fake(**answers)
    f.kind, f.stop = SimpleNamespace(id="fake/1", host="nowhere", label="Fake, run by nobody"), 0.5
    return f


class Place:
    """A computer with one open paper (the example), and a page that can add others."""

    def __init__(self, folder):
        self.folder, self.model, self.made = folder, reader(), []
        self.adding = Adding(folder / "papers", folder / "runs", lambda f: self.model)
        self.app = App(EX, folder / "runs" / "example")
        self.desk = Desk(self.app, self.adding, self.asks)
        self.server = serve(self.desk, 0)
        Thread(target=self.server.serve_forever, args=(.02,), daemon=True).start()

    def asks(self, runs):
        def send(*_):
            self.made.append(runs.name)
            raise OSError("no connection in a test")
        return Model("qwen", runs / "ai-calls.jsonl", 1.0, send=send, wait=0)

    def pdf(self, name="My paper.pdf", pages=None):
        return make_pdf(self.folder / f"made-{abs(hash(name))}.pdf", pages or [PAPER]).read_bytes()

    def ask(self, what, body=None, role="organiser", headers=None, code=None):
        c = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=20)
        kind = {"Content-Type": "application/pdf"} if isinstance(body, bytes) else {"Content-Type": "application/json"}
        c.request("GET" if body is None else "POST", f"/{role}/{code or self.app.codes[role]}/api/{what}", body if body is None or isinstance(body, bytes) else json.dumps(body), {**(kind if body is not None else {}), **(headers or {})})
        r = c.getresponse()
        return r.status, json.loads(r.read())

    def choose(self, name="My paper.pdf", pages=None):
        return self.ask("choose", self.pdf(name, pages), headers={"X-File-Name": quote(name)})

    def yes(self, **more):
        """What the button sends: the yes belongs to the paper that the page shows."""
        return self.ask("read", {"agree": True, "ticket": self.ask("papers")[1]["adding"].get("ticket", ""), **more})

    def wait(self):
        end = monotonic() + 15
        while (v := self.ask("papers")[1]["adding"])["step"] == "reading":
            assert monotonic() < end
            sleep(.02)
        return v

    def add(self, name="My paper.pdf", pages=None):
        assert self.choose(name, pages)[0] == 200
        assert self.yes()[0] == 200
        return self.wait()


@pytest.fixture
def place(tmp_path):
    p = Place(tmp_path)
    yield p
    p.server.shutdown()
    p.server.server_close()
    for held in p.desk.held:
        held.close()


def test_from_a_pdf_to_an_interview(place):
    v = place.add()
    assert (v["step"], v["name"]) == ("done", "My paper") and v["statements"] > 5 and v["topics"] == 3
    folder = place.folder / "papers" / "My paper"
    assert (folder / PDF).read_bytes() == place.pdf() and (folder / "pages.json").exists()
    assert place.ask("papers")[1]["papers"] == [{"name": "My paper", "title": PAPER[0], "ready": True, "here": False}]
    links = place.ask("open", {"name": "My paper"})[1]                        # the page named both services before the reading
    code = links["organiser"].split("/")[2]
    assert place.ask("paper", code=code)[1]["title"] == PAPER[0]
    assert place.ask("interview", role="author", code=links["author"].split("/")[2])[1]["step"] == "scope"
    assert place.ask("paper")[1]["title"] != PAPER[0]                         # the first paper is still there, under its own link
    assert place.ask("open", {"name": "My paper"})[1] == links                # opening twice is one interview
    assert [p["here"] for p in place.ask("papers", code=code)[1]["papers"]] == [True]


def test_nothing_is_sent_or_saved_before_a_yes(place):
    assert place.choose()[0] == 200
    v = place.ask("papers")[1]
    assert v["adding"]["step"] == "chosen" and v["adding"]["pages"] == 1 and v["adding"]["opening"] == PAPER[0]
    assert "Fake" in v["reader"] and "Qwen" in v["asks"] and (v["read_stop"], v["stop"]) == (.5, 1.0)
    for body in ({}, {"agree": False}, {"agree": "yes"}):
        assert place.ask("read", body)[0] == 400
    assert place.yes(anyway=True)[0] == 409       # there was no doubt yet that somebody could overrule
    assert place.ask("forget", {})[0] == 200 and place.yes()[0] == 409
    assert not place.model.asked and not place.made and not (place.folder / "papers").exists()


def test_a_yes_counts_only_for_the_paper_it_was_shown_with(place):
    place.choose()
    old = place.ask("papers")[1]["adding"]["ticket"]
    place.choose("Of a co-author.pdf", [OTHER])                               # in another tab
    for ticket in (old, "", None):
        status, r = place.ask("read", {"agree": True, "ticket": ticket})
        assert status == 409 and "nothing was sent" in r["error"]
    assert not place.model.asked and not (place.folder / "papers").exists()


def test_a_paper_that_was_read_elsewhere_needs_its_own_yes(place):
    place.add()
    (place.folder / "runs" / "My paper" / "agreed.txt").unlink()
    r = place.ask("open", {"name": "My paper"})[1]
    assert "Qwen, run by Modal" in r["ask"] and "$1.00" in r["ask"] and set(r) == {"ask"} and not place.made
    assert set(place.ask("open", {"name": "My paper", "agree": True})[1]) == {"author", "organiser"}


def test_files_that_cannot_be_used_say_why(place):
    for body, words in ((b"this is not a PDF", "damaged or is not a PDF"), (b"", "damaged or is not a PDF"), (place.pdf("scan", [[]]), "no text")):
        status, r = place.ask("choose", body)
        assert status == 409 and words in r["error"]
    assert place.ask("papers")[1]["adding"]["step"] == "none"


def test_what_another_website_or_the_author_could_try(place, monkeypatch):
    assert place.ask("choose", b"x", headers={"Content-Type": "text/plain"})[0] == 400
    assert place.ask("choose", {"a": 1})[0] == 400
    for what, body in (("papers", None), ("choose", place.pdf()), ("read", {"agree": True}), ("open", {"name": "x"}), ("go-on", {"name": "x"}), ("forget", {})):
        assert place.ask(what, body, role="author")[0] in (400, 409)
    assert place.adding.step == "none"
    monkeypatch.setattr(web, "MAX_PDF", 1000)
    status, r = place.ask("choose", b"x" * 300_000)
    assert status == 409 and "too large" in r["error"]


def test_only_papers_in_the_list_can_be_opened(place):
    place.add()
    shutil.copytree(place.folder / "papers" / "My paper", place.folder / "elsewhere")
    for name in ("../elsewhere", "..", "", "My paper/steps", "nothing", str(place.folder / "elsewhere")):
        assert place.ask("open", {"name": name, "agree": True})[0] == 409
        assert place.ask("go-on", {"name": name})[0] == 409


def test_a_failure_keeps_what_was_read_and_can_be_tried_again(place):
    place.model = reader(_5=Unavailable("HTTP 503"))
    v = place.add()
    assert v["step"] == "failed" and "try again" in v["message"] and "503" not in v["message"]
    assert [p["ready"] for p in place.ask("papers")[1]["papers"]] == [False]
    place.model = reader()
    assert place.yes()[0] == 200 and place.wait()["step"] == "done"
    assert not any(tag[0] in "1234" for tag in place.model.asked)


def test_going_on_after_a_restart(place):
    place.model = reader(_5=Unavailable("gone"))
    place.add()
    place.adding._clear()                                                     # what a new start knows
    assert place.ask("go-on", {"name": "My paper"})[0] == 200
    assert place.ask("papers")[1]["adding"]["step"] == "chosen"               # it asks again before it sends anything
    place.model = reader()
    place.yes()
    assert place.wait()["name"] == "My paper" and "3-graph" not in place.model.asked


@pytest.mark.parametrize("error, words", [(LimitReached("x"), "--read-stop"), (Unavailable("no OPENROUTER_API_KEY in .env"), "OPENROUTER_API_KEY"),
                                          (NoUsableReply("3-graph: secret detail"), "no reply that we could use"), (RuntimeError("secret detail"), "on our side")])
def test_every_failure_says_what_to_do(place, error, words):
    place.model = reader(_3=error)
    v = place.add()
    assert v["step"] == "failed" and words in v["message"] and "secret" not in v["message"]


def test_papers_we_do_not_support(place):
    place.model = reader(_1=lambda r: r | {"verdict": "no", "reason": "It is a poem."})
    v = place.add()
    assert v["step"] == "refused" and "It is a poem." in v["message"] and place.ask("papers")[1]["papers"] == []
    place.model = reader(_1=lambda r: r | {"verdict": "unsure", "reason": "It may be a survey."})
    v = place.add("Survey.pdf", [OTHER])
    assert (v["step"], v["message"]) == ("unsure", "It may be a survey.") and "3-graph" not in place.model.asked
    assert place.yes(anyway=True)[0] == 200 and place.wait()["step"] == "done"
    assert not (place.folder / "papers" / "Survey" / REFUSED).exists()


def test_the_same_paper_is_not_read_and_paid_for_twice(place):
    place.add()
    status, r = place.choose("Another name.pdf")
    assert status == 409 and "already read" in r["error"] and "My paper" in r["error"]
    folder = place.folder / "papers" / "My paper"
    (folder / PDF).unlink()                                                   # read with the command line, by an older version that set paragraphs differently
    (folder / "manuscript.txt").write_text((folder / "manuscript.txt").read_text(encoding="utf-8").replace("\n\n", " "), encoding="utf-8")
    assert place.choose("Another name.pdf")[0] == 409


def test_two_papers_with_one_file_name_do_not_mix(place):
    place.add()
    v = place.add("My paper.pdf", [OTHER])
    assert v["name"] == "My paper-2"
    assert place.add("example.pdf", [[*PAPER, "One more sentence that makes this a different paper."]])["name"] == "example-2"      # runs/example belongs to the invented example


def test_one_paper_at_a_time_and_progress(place):
    go, began = Event(), Event()

    def slow(r):
        began.set()
        assert go.wait(10)
        return r
    place.model = reader(_4=slow)
    place.choose()
    place.yes()
    assert began.wait(10)
    v = place.ask("papers")[1]
    assert v["adding"]["step"] == "reading" and v["adding"]["stage"] == 2 and v["adding"]["stages"] == STAGES and v["papers"] == []
    for what, body in (("choose", place.pdf("b", [OTHER])), ("read", {"agree": True}), ("forget", {})):
        status, r = place.ask(what, body)
        assert status == 409 and "Another paper is being read" in r["error"]
    go.set()
    assert place.wait()["step"] == "done" and set(STAGE.values()) == set(range(len(STAGES)))


def test_a_paper_open_in_another_window(place):
    place.add()
    held = web.only_one(place.folder / "runs" / "My paper")
    status, r = place.ask("open", {"name": "My paper"})
    assert status == 409 and "another PaperViva window" in r["error"]
    held.close()
    assert "author" in place.ask("open", {"name": "My paper"})[1]


@pytest.mark.parametrize("name, folder", [("My paper.pdf", "My paper"), ("../../evil.PDF", "evil"), ("C:\\x\\a.b?c*.pdf", "a b c"), ("", "paper"), ("...pdf", "paper"), ("CON.pdf", "paper CON"),
                                          ("com1.pdf", "paper com1"), ("Überblick 数据.pdf", "Überblick 数据"), ("a" * 200 + ".pdf", "a" * 60), ("x\n\u202ey.pdf", "x y")])
def test_folder_names_are_safe(name, folder):
    assert folder_name(name) == folder


def test_a_program_with_one_paper_only_has_no_such_page(tmp_path):
    server = serve(App(EX, tmp_path), 0)
    assert server.RequestHandlerClass.desk.adding is None
    server.server_close()


def test_the_reader_page_never_promises_what_the_code_does_not_keep():
    page = (Path(web.ROOT) / "web" / "papers.js").read_text(encoding="utf-8")
    assert "We ask before anything is sent" in page and "agree: true" in page and "ask them first" in page
