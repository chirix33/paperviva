"""The pages over real HTTP: who may see what, and that every sentence of the report arrives unchanged."""
import http.client
import json
import re
import shutil
from threading import Thread

import pytest

from paperviva.importance import statement_importance, what_if
from paperviva.llm import Model
from paperviva.model import Graph
from paperviva.report import Outcome, build_report, outcomes, to_markdown
from paperviva.transcript import facts
from paperviva.views import KIND_WORDS, KINDS, OUTCOME_WORDS, chart_view, report_view
from paperviva.web import ROOT, App, agreed, only_one, serve
from test_formats import EX, load_graph, load_record
from test_session import follow_examples

JSON = {"Content-Type": "application/json"}
SCOPE = [e.model_dump() for e in load_record().scope]


@pytest.fixture
def site(tmp_path):
    app = App(EX, tmp_path)
    server = serve(app, 0)
    Thread(target=server.serve_forever, daemon=True).start()

    def ask(path, body=None, role=None, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
        path = f"/{role}/{app.codes[role]}/{path}" if role else path
        data = None if body is None else body if isinstance(body, (str, bytes)) else json.dumps(body)
        c.request("GET" if body is None else "POST", path, data, {**(JSON if body is not None else {}), **(headers or {})})
        r = c.getresponse()
        return r.status, r.read().decode(), dict(r.getheaders())
    ask.app, ask.port = app, server.server_port
    yield ask
    server.shutdown()
    server.server_close()


def test_the_author_cannot_open_anything_early(site):
    begin = lambda: site("api/begin", {"interview": 1, "name": "Noor", "scope": SCOPE}, "author")
    for step in (lambda: None, begin):
        step()
        for what in ("report", "report.md", "chart"):
            status, text, _ = site(f"api/{what}", role="author")
            assert status == 409 and json.loads(text) == {"error": "This opens when the interview has ended."}
        for what in ("graph", "paper", "nonsense"):
            assert site(f"api/{what}", role="author")[0] in (400, 409)
        assert site("api/start-again", {}, "author")[0] == 400
    assert site("api/report", role="organiser")[0] == 409                        # held for the organiser as well, while it runs


def test_codes_hosts_and_files(site):
    author, organiser = site.app.codes["author"], site.app.codes["organiser"]
    assert author != organiser
    for path in ("/", "/organiser/", f"/organiser/{author}/", f"/organiser/{author}/api/graph", "/author/%C3%A9/", "/static/../web.py", "/static/..%2fweb.py",
                 "/static/codes.json", "/runs/codes.json"):
        status, text, _ = site(path)
        assert status == 404 and author not in text and organiser not in text, path
    assert site(f"/organiser/{organiser}/api/graph", headers={"Host": "evil.example"})[0] == 403
    status, _, headers = site("", role="author")
    assert status == 200 and headers["Content-Security-Policy"] == "default-src 'self'" and headers["Referrer-Policy"] == "no-referrer"
    assert organiser not in site("api/interview", role="author")[1]


def test_bad_requests_are_refused_in_plain_words(site):
    for body in ("{", "[]", {"interview": 1, "name": "Noor"}, {"interview": 1, "name": "Noor", "scope": [{"topic": "W1", "roles": ["boss"]}]},
                 {"interview": 1, "name": "Noor", "scope": [{"topic": "nope"}]}, {"interview": "x", "name": "Noor", "scope": SCOPE}, {"name": "Noor", "scope": SCOPE},
                 b"x" * 1_200_000):
        status, text, _ = site("api/begin", body, "author")
        assert status in (400, 409) and "W1" not in text and "Traceback" not in text
    assert all(site("api/begin", b"x" * 1_200_000, "author")[0] == 400 for _ in range(30))      # the refusal itself must always arrive
    for size in ("-1", "many"):
        assert site("api/begin", "{}", "author", {"Content-Length": size})[0] == 400
    assert site("api/begin", "{}", "author", {"Content-Type": "text/plain"})[0] == 400              # what a form on another site could send
    assert site.app.interview.record is None


def test_an_internal_problem_never_explains_itself_to_the_author(site, monkeypatch, capsys):
    def broken():
        raise ValueError("the next move is rule 3: ask W1 critique")
    monkeypatch.setattr(site.app.interview, "author_view", broken)
    status, text, _ = site("api/interview", role="author")
    assert status == 500 and "rule" not in text and "rule 3" in capsys.readouterr().err


def test_a_fault_of_ours_is_not_blamed_on_the_page(site, monkeypatch, capsys):
    site("api/begin", {"interview": 1, "name": "Noor", "scope": SCOPE}, "author")

    def broken(*_):
        raise KeyError("item Q9")
    monkeypatch.setattr(site.app.helper, "read", broken)
    status, text, _ = site("api/reply", {"interview": 1, "turn": 1, "reply": "answer", "text": "x"}, "author")
    assert status == 500 and "Q9" not in text and "Q9" in capsys.readouterr().err


def test_an_old_page_cannot_answer_a_new_interview(site):
    site("api/begin", {"interview": 1, "name": "Noor", "scope": SCOPE}, "author")
    site("api/start-again", {}, "organiser")
    assert site("api/begin", {"interview": 2, "name": "Noor", "scope": SCOPE}, "author")[0] == 200
    assert site("api/reply", {"interview": 1, "turn": 1, "reply": "skip"}, "author")[0] == 409
    assert site("api/reply", {"interview": 2, "turn": 1, "reply": "skip"}, "author")[0] == 200


def test_an_interview_keeps_the_graph_it_began_with(tmp_path):
    paper = tmp_path / "paper"
    shutil.copytree(EX, paper)
    app = App(paper, tmp_path / "runs")
    app.interview.begin("Noor", load_record().scope)
    file = paper / "graph.json"
    file.write_text(file.read_text(encoding="utf-8").replace(app.graph.topics[0].name, "Another name for this part"), encoding="utf-8")
    again = App(paper, tmp_path / "runs")
    assert again.graph == app.graph and again.interview.record and not again.interview.damaged
    again.interview.stop()
    again.post("organiser", "start-again", {})
    assert again.graph.topics[0].name == "Another name for this part" and again.interview.record is None


def test_nothing_is_sent_without_a_yes(tmp_path, monkeypatch):
    model, file = Model("qwen", tmp_path / "log"), tmp_path / "agreed.txt"
    monkeypatch.setattr("builtins.input", lambda _: "")
    assert not agreed(file, model, 1, False) and not file.exists()
    monkeypatch.setattr("builtins.input", lambda _: "y")
    assert agreed(file, model, 1, False)
    monkeypatch.setattr("builtins.input", lambda _: "")
    assert agreed(file, model, 1, False)                                          # asked once for each service
    assert not agreed(file, Model("deepseek", tmp_path / "log"), 1, False)


def test_one_program_for_each_folder_and_port(tmp_path, site):
    held = only_one(tmp_path / "x")
    assert held and only_one(tmp_path / "x") is None
    held.close()
    again = only_one(tmp_path / "x")
    assert again
    again.close()
    with pytest.raises(OSError):
        serve(site.app, site.port)


def words(page):
    """Every sentence of the report page, in order."""
    out = [page["title"], page["header"], *([page["scope_title"]] if page["scope_title"] else []), *page["scope"], *([page["awaiting"]] if page["awaiting"] else [])]
    for s in page["sections"]:
        out += [s["title"], *([s["intro"]] if s["intro"] else [])]
        for t in s["topics"]:
            out += [t["name"], *(w for b in t["results"] for w in (b["title"], *(x["text"] for x in b["lines"])))]
        out += [x["text"] for x in s["lines"]]
    return out + ([page["end"]] if page["end"] else [])


def test_the_page_and_the_text_file_say_the_same(site):
    bare = lambda s: " ".join(re.sub(r"[*#>\\]|^\s*-{1,3} ?|^---$", "", s, flags=re.M).split())
    for record in (None, load_record()):
        r = build_report(load_graph(), "Noor", record)
        assert " ".join(" ".join(words(report_view(r))).split()) == bare(to_markdown(r))
    assert report_view(build_report(load_graph(), "Noor"))["sections"] == []       # R2


def test_the_finished_interview_over_http(site):
    assert site("api/begin", {"interview": 1, "name": "Noor", "scope": SCOPE}, "author")[0] == 200
    follow_examples(site.app.interview)
    assert site("api/report.md", role="author")[1] == (EX / "expected_report.md").read_text(encoding="utf-8")
    assert [site(f"api/{x}", role="author")[0] for x in ("graph", "paper")] == [400, 400]        # the organiser's, also afterwards
    chart = json.loads(site("api/chart", role="author")[1])
    found = {t["name"]: [(o["words"], o["kind"]) for o in t["outcomes"]] for t in chart["topics"]}
    assert found["How completion was counted"] == [("Explain: demonstrated, after a follow-up", "shown"), ("Critique: demonstrated", "shown"),
                                                 ("Justify: reasoning given (we could not confirm it from the manuscript)", "shown")]
    assert found["How the test was set up"] == [] and chart["author"] == "Noor"
    assert [t["name"] for t in chart["topics"] if t["declared"]] == ["How completion was counted", "What the completion results show"]   # W4 left
    assert site("api/start-again", {}, "organiser")[0] == 200 and json.loads(site("api/interview", role="author")[1])["step"] == "scope"


def test_the_chart_never_calls_unchecked_reasoning_demonstrated(tmp_path):
    i = App(EX, tmp_path).interview
    i.begin("Noor", [e.model_copy(update={"roles": ["supervised"] if e.topic == "W1" else []}) for e in load_record().scope])
    while (v := i.author_view())["step"] == "question":
        ask = facts(i.record).waiting
        if ask.type == "justify" and ask.move == "ask":
            i.reply(v["turn"], "answer", v["example"]["text"])
        else:
            i.reply(v["turn"], "skip")
    words = [o["words"] for t in chart_view(i.graph, i.record)["topics"] for o in t["outcomes"] if o["type"] == "Justify"]
    assert words == ["Justify: reasoning partly given (we could not confirm it from the manuscript)"]


def test_every_outcome_has_words_and_a_kind():
    names = set(Outcome.model_fields["outcome"].annotation.__args__)
    assert set(KINDS) == names and set(KINDS.values()) == set(KIND_WORDS) and names <= set(OUTCOME_WORDS)
    css = (ROOT / "web" / "style.css").read_text(encoding="utf-8")
    assert all(f".k-{k} " in css for k in KIND_WORDS)
    assert {KINDS[o.outcome] for o in outcomes(load_record())} == {"shown", "partly", "not_covered"}


def test_the_pages_never_put_text_in_as_html():
    for f in (ROOT / "web").glob("*.js"):
        assert not re.search(r"innerHTML|outerHTML|insertAdjacentHTML|document\.write|eval\(|https?://(?!www\.w3\.org)", f.read_text(encoding="utf-8")), f.name


def test_what_if_agrees_with_the_tiers():
    g = load_graph()
    d1 = what_if(g, "D1")
    assert d1["remove"] == {"C1": "Critical", "C2": "Contextual"} and d1["swaps"][0]["effect"] == "reverses"
    for n, s in statement_importance(g).items():
        assert what_if(g, n)["remove"] == s.effects or n == "C1", n                # no swap changes an effect in this example
    # a swap alone: removal says nothing, and the two are not mixed
    raw = g.model_dump()
    raw["groups"][0]["inputs"].remove("D1")
    alone = Graph.model_validate(raw)
    assert what_if(alone, "D1")["remove"]["C1"] == "Contextual" and statement_importance(alone)["D1"].effects["C1"] == "Critical"
