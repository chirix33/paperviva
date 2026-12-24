"""alphaXiv: only the person signs in, only two things are asked for, nothing private leaks, and a paper goes to an AI service only after its own yes."""
import ctypes
import http.client
import json
import re
import sys
from pathlib import Path
from threading import Event, Thread, Timer, current_thread, main_thread
from time import monotonic, sleep, time
from urllib.error import HTTPError
from urllib.parse import parse_qsl, urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, build_opener

import pytest

import paperviva.alphaxiv as module
from fake_alphaxiv import FakeAlphaXiv
from paperviva import web
from paperviva.adding import ORIGIN, TEXT
from paperviva.alphaxiv import HOST, AlphaXiv, SignedOut, Trouble
from paperviva.document import CannotRead, read_text
from paperviva.llm import Unavailable
from paperviva.session import Refused
from test_adding import OTHER, Place, reader
from test_reader import PAPER

END = "Further reading. " + "These words stand on the second page, and no statement of the graph comes from them at all. " * 4
RAW = "\n".join(PAPER) + "\n1\n\n" + END + "\n2"
RAW2 = "\n".join(OTHER) + "\n1\n\n" + END + "\n2"
PRIVATE = "0199aaaa-1111-7222-8333-444455556666"


class Stay(HTTPRedirectHandler):
    def redirect_request(self, *_):
        return None


def visit(url):
    """The person's browser, one step at a time."""
    try:
        r = build_opener(Stay).open(url)
    except HTTPError as e:
        r = e
    return r.status, r.headers.get("Location"), r.read().decode()


def answer(url, how="allow"):
    return visit(url.replace("/auth/oauth2/authorize", "/" + how))[1]


class Desktop(Place):
    def __init__(self, folder, fake):
        super().__init__(folder)
        self.fake, self.alphaxiv = fake, AlphaXiv(folder / "home", fake.host)
        self.desk.alphaxiv = self.alphaxiv

    def do(self, what, **more):
        return self.ask("alphaxiv", {"do": what, **more})

    def view(self):
        """After everything that runs in the background."""
        end = monotonic() + 15
        while (v := self.ask("papers")[1]["alphaxiv"])["looking"] or v["getting"]:
            assert monotonic() < end
            sleep(.01)
        return v

    def connect(self, how="allow"):
        status, r = self.do("connect")
        assert status == 200, r
        assert visit(r["go"])[0] == 200                                       # alphaXiv shows its own page
        found = visit(answer(r["go"], how))
        return found, self.view()

    def due(self):
        """The sign-in has to be renewed before the next request."""
        self.alphaxiv._keep_sign_in(self.alphaxiv._sign_in() | {"until": 0})

    def adds(self):
        return self.ask("papers")[1]["adding"]

    def look(self):
        self.alphaxiv.last = -1e9
        assert self.do("look")[0] == 200
        return self.view()


@pytest.fixture
def fake():
    f = FakeAlphaXiv()
    yield f
    f.close()


@pytest.fixture
def desk(tmp_path, fake):
    d = Desktop(tmp_path, fake)
    yield d
    d.server.shutdown()
    d.server.server_close()
    for held in d.desk.held:
        held.close()


@pytest.fixture
def signed_in(desk):
    desk.fake.upload("old", "An old draft", RAW2)
    desk.connect()
    return desk


# ---------- the whole way ----------

def test_from_an_upload_to_an_interview(desk):
    desk.fake.upload("old", "An old draft", RAW2)
    assert desk.view() | {"message": ""} == {"connected": False, "message": "", "looking": False, "getting": "", "new": [], "papers": [], "shelves": [], "looked": "", "elsewhere": 0}
    assert desk.fake.clients == {} and desk.fake.calls == []                  # nothing happens before the click
    (status, back, _), v = desk.connect()
    assert (status, back) == (303, f"/organiser/{desk.app.codes['organiser']}/#papers")
    assert v["connected"] and v["new"] == [] and [p["title"] for p in v["papers"]] == ["An old draft"]       # what was there before is not news
    desk.fake.upload(PRIVATE, "My new/draft", RAW)
    assert [p["title"] for p in desk.look()["new"]] == ["My new/draft"]
    assert desk.do("prepare", id=PRIVATE)[0] == 200
    desk.view()
    a = desk.ask("papers")[1]["adding"]
    assert (a["step"], a["from"], a["file"], a["pages"], a["like"]) == ("chosen", "alphaxiv", "My new/draft", 2, None) and a["opening"] == PAPER[0]
    assert not desk.model.asked and not (desk.folder / "papers").exists()     # it is here, but nobody said yes
    assert [p["id"] for p in desk.view()["new"]] == [PRIVATE]                 # and it does not get lost if they stop here
    assert desk.yes()[0] == 200 and desk.wait()["name"] == "My new draft"
    folder = desk.folder / "papers" / "My new draft"
    assert (folder / TEXT).read_text(encoding="utf-8") == RAW and json.loads((folder / "pages.json").read_text()) and json.loads((folder / ORIGIN).read_text(encoding="utf-8"))["ids"] == [PRIVATE]
    v = desk.look()
    assert v["new"] == [] and next(p for p in v["papers"] if p["id"] == PRIVATE)["here"] == {"name": "My new draft", "ready": True, "refused": False, "reading": False}
    links = desk.ask("open", {"name": "My new draft"})[1]
    assert desk.ask("interview", role="author", code=links["author"].split("/")[2])[1]["step"] == "scope"


def test_no_is_an_answer(desk):
    (status, back, _), v = desk.connect("deny")
    assert status == 303 and not v["connected"] and "did not allow" in v["message"]


def test_going_on_after_a_restart_without_a_pdf(signed_in):
    signed_in.model = reader(_5=Unavailable("gone"))
    signed_in.do("prepare", id="old")
    signed_in.view()
    signed_in.yes()
    assert signed_in.wait()["step"] == "failed"
    signed_in.adding._clear()
    assert [p["ready"] for p in signed_in.ask("papers")[1]["papers"]] == [False]
    assert signed_in.ask("go-on", {"name": "An old draft"})[0] == 200
    signed_in.model = reader()
    signed_in.yes()
    assert signed_in.wait()["step"] == "done"


def test_a_paper_that_is_here_already(signed_in):
    signed_in.fake.upload("pdf", "The same paper", RAW)
    folder = signed_in.folder / "papers" / "Read before"
    signed_in.add("Read before.pdf")
    (folder / "manuscript.txt").write_text(read_text(RAW.encode()).text, encoding="utf-8")       # as if the PDF had held the same words
    signed_in.look()
    signed_in.do("prepare", id="pdf")
    assert "already read" in signed_in.view()["message"] and "Read before" in signed_in.view()["message"]
    assert next(p for p in signed_in.view()["papers"] if p["id"] == "pdf")["here"]["name"] == "Read before"     # and it is not offered again
    signed_in.fake.upload("v2", "A new version", RAW.replace("one region", "one region of one country"))
    signed_in.look()
    signed_in.do("prepare", id="v2")
    signed_in.view()
    like = signed_in.ask("papers")[1]["adding"]["like"]
    assert like["name"] == "Read before" and .5 < like["share"] < 1


# ---------- the sign-in ----------

def test_our_address_works_only_for_a_sign_in_that_began_here(desk):
    at = f"http://127.0.0.1:{desk.server.server_port}/alphaxiv/callback"
    go = desk.do("connect")[1]["go"]
    q = dict(parse_qsl(urlsplit(go).query))
    assert q["redirect_uri"] == at and desk.app.codes["organiser"] not in go and set(q["scope"].split()) == {"email", "profile", "offline_access"}
    for sent in ({}, {"state": "x", "code": "y"}, {"state": q["state"][:-1], "code": "y", "iss": desk.alphaxiv.issuer}):
        status, where, text = visit(at + "?" + urlencode(sent))
        assert status == 400 and where is None and desk.app.codes["organiser"] not in text
    back = answer(go)
    assert visit(back)[0] == 303 and desk.view()["connected"]                 # the wrong ones did not spoil the right one
    access = set(desk.fake.access)
    assert visit(back)[0] == 400 and desk.fake.access == access and desk.view()["connected"]     # loading the page again changes nothing
    go = desk.do("connect")[1]["go"]
    assert visit(answer(go).replace("iss=http", "iss=https"))[0] == 303 and "did not come from alphaXiv" in desk.view()["message"]


def test_a_sign_in_page_that_was_open_too_long(desk, monkeypatch):
    monkeypatch.setattr(module, "SIGN_IN_TIME", -1)
    assert visit(answer(desk.do("connect")[1]["go"]))[0] == 400 and not desk.view()["connected"]


def test_the_number_from_alphaxiv_is_kept_but_never_a_dead_end(desk):
    desk.connect()
    desk.do("disconnect")
    desk.connect()
    assert len(desk.fake.clients) == 1
    desk.do("disconnect")
    desk.fake.clients.clear()                                                 # alphaXiv forgot us: it shows an error there and nobody comes back
    assert visit(desk.do("connect")[1]["go"])[0] == 400
    assert visit(desk.do("connect")[1]["go"])[0] == 200


def test_a_sign_in_is_renewed_once_even_by_two_programs(signed_in, fake):
    home, other = signed_in.alphaxiv.home, AlphaXiv(signed_in.alphaxiv.home, fake.host)
    s = signed_in.alphaxiv._sign_in()
    signed_in.alphaxiv._keep_sign_in(s | {"until": time() - 5})
    found = []
    both = [Thread(target=lambda x=x: found.append(x._token())) for x in (signed_in.alphaxiv, other) * 4]
    [t.start() for t in both]
    [t.join() for t in both]
    assert len(set(found)) == 1 and len(found) == 8 and len(fake.used) == 1 and found[0][1] != s["access"]
    assert json.loads((home / "alphaxiv-sign-in.json").read_text())["sign_in"]["refresh"] in fake.refresh
    fake.access.clear()                                                       # ended early: alphaXiv says so with 401
    assert signed_in.look()["message"] == "" and len(fake.used) == 2


def test_offline_is_not_signed_out(signed_in, fake):
    gone = lambda to: fake.send(to, 503, b"secret detail")
    fake.fail["/auth/oauth2/token"] = gone
    signed_in.alphaxiv._keep_sign_in(signed_in.alphaxiv._sign_in() | {"until": 0})
    v = signed_in.look()
    assert v["connected"] and "busy" in v["message"] and [p["id"] for p in v["papers"]] == ["old"]      # what we knew stays on the page
    fake.fail.clear()
    assert signed_in.look()["message"] != ""                                  # we wait for as long as we were told
    signed_in.alphaxiv.pause_until = 0
    assert signed_in.look()["message"] == ""
    fake.upload("new", "Uploaded while signed out", RAW)
    fake.refresh.clear()
    fake.access.clear()
    v = signed_in.look()
    assert not v["connected"] and "has ended" in v["message"]
    _, v = signed_in.connect()
    assert [p["id"] for p in v["new"]] == ["new"] and v["message"] == ""      # and nothing is announced twice or lost


def test_no_connection_at_all(signed_in):
    signed_in.fake.server.shutdown()
    signed_in.fake.server.server_close()
    v = signed_in.look()
    assert v["connected"] and "could not reach alphaXiv" in v["message"]
    signed_in.do("disconnect")
    v = signed_in.view()
    assert not v["connected"] and "did not confirm" in v["message"] and "Connected apps" in v["message"]
    signed_in.fake.server = type("Closed", (), {"shutdown": lambda s: None, "server_close": lambda s: None})()


def test_disconnecting(signed_in, fake):
    home = signed_in.alphaxiv.home
    fake.hold = Event()
    signed_in.alphaxiv.last = -1e9
    signed_in.do("look")
    while len(fake.calls) < 2:
        sleep(.01)
    signed_in.do("disconnect")                                                # while a look is on its way
    fake.hold.set()
    v = signed_in.view()
    assert not v["connected"] and v["papers"] == [] and "withdrawn at alphaXiv" in v["message"] and fake.refresh == {}
    assert not (home / "alphaxiv-shelves.json").exists() and "secret" not in (home / "alphaxiv-sign-in.json").read_text()
    assert signed_in.look()["connected"] is False and len(fake.calls) == 2


def test_damaged_files_do_not_stop_anything(signed_in):
    for name, text in (("alphaxiv-shelves.json", "{"), ("alphaxiv-shelves.json", '{"chosen": 3, "seen": [1]}'), ("alphaxiv-sign-in.json", '{"sign_in": {"access": 1}, "clients": 4}'), ("alphaxiv-sign-in.json", "[]")):
        (signed_in.alphaxiv.home / name).write_text(text)
        assert signed_in.look()["connected"] is name.startswith("alphaxiv-shelves")
    assert signed_in.connect()[1]["connected"]


def test_the_buttons_never_wait_for_alphaxiv(signed_in, fake):
    """alphaXiv renews the sign-in but does not answer yet. Meanwhile the person presses buttons."""
    slow = fake.late["/auth/oauth2/token"] = Event()
    signed_in.due()
    signed_in.alphaxiv.last = -1e9
    signed_in.do("look")
    while not fake.used:
        sleep(.01)
    began = monotonic()
    assert signed_in.do("not-this", id="old")[0] == 200 and signed_in.do("shelves", ids=["f1"])[0] == 200
    fake.late["/auth/oauth2/revoke"] = Event()                                # and the withdrawal is slow too
    assert signed_in.do("disconnect")[0] == 200
    v = signed_in.ask("papers")[1]["alphaxiv"]
    assert monotonic() - began < 2 and not v["connected"] and "We are withdrawing it" in v["message"] and v["looking"]
    slow.set()
    fake.late["/auth/oauth2/revoke"].set()
    v = signed_in.view()
    end = monotonic() + 5
    while signed_in.alphaxiv.renewal.locked() and monotonic() < end:
        sleep(.01)
    assert not v["connected"] and "withdrawn at alphaXiv" in v["message"] and fake.refresh == {}      # also the renewed one, which came too late


def test_stopping_the_program_does_not_lose_the_sign_in(signed_in, fake):
    slow = fake.late["/auth/oauth2/token"] = Event()
    signed_in.due()
    signed_in.alphaxiv.last = -1e9
    signed_in.do("look")
    while not fake.used:
        sleep(.01)
    ends = Thread(target=signed_in.alphaxiv.finish)
    ends.start()
    sleep(.1)
    assert ends.is_alive()
    slow.set()
    ends.join(5)
    assert not ends.is_alive() and signed_in.alphaxiv._sign_in()["refresh"] in fake.refresh
    n = len(fake.calls)
    signed_in.view()
    assert signed_in.look()["connected"] and len(fake.calls) <= n + 1         # no new look: the program is ending
    source = Path(web.__file__).read_text(encoding="utf-8")
    assert source.index("server.serve_forever()") < source.index("alphaxiv.finish()")


def test_pressing_ctrl_c_twice(signed_in, fake, monkeypatch, capsys):
    """The window looks stuck while we wait, so people press it again."""
    slow = fake.late["/auth/oauth2/token"] = Event()
    signed_in.due()
    signed_in.alphaxiv.last = -1e9
    signed_in.do("look")
    while not fake.used:
        sleep(.01)
    pressed = []

    def waits(seconds):
        if current_thread() is main_thread() and len(pressed) < 3:
            pressed.append(1)
            raise KeyboardInterrupt
        sleep(seconds)
    monkeypatch.setattr(module, "sleep", waits)
    Timer(.3, slow.set).start()
    signed_in.alphaxiv.finish()
    assert len(pressed) == 3 and signed_in.alphaxiv._sign_in()["refresh"] in fake.refresh and "a few seconds" in capsys.readouterr().out
    n = len(fake.used)
    signed_in.due()
    with pytest.raises(Trouble):
        signed_in.alphaxiv._token()                                           # and nothing new begins now
    assert len(fake.used) == n
    signed_in.alphaxiv.finish()
    assert capsys.readouterr().out == ""                                      # nothing to wait for, nothing to say


@pytest.mark.skipif(sys.platform != "win32", reason="only Windows blocks files like this")
@pytest.mark.parametrize("sharing", [0, 1])                                   # nobody else may use the file, or others may only read it
def test_a_renewed_sign_in_waits_until_it_can_be_saved(signed_in, fake, sharing):
    x = signed_in.alphaxiv
    signed_in.due()
    slow = fake.late["/auth/oauth2/token"] = Event()
    x.last = -1e9
    signed_in.do("look")
    while not fake.used:
        sleep(.01)
    opens = ctypes.WinDLL("kernel32").CreateFileW
    opens.restype, opens.argtypes = ctypes.c_void_p, [ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p]
    holds = opens(str(x._sign_in_file), 0x80000000, sharing, None, 3, 0, None)
    assert holds != ctypes.c_void_p(-1).value
    slow.set()
    sleep(2)
    ctypes.WinDLL("kernel32").CloseHandle(ctypes.c_void_p(holds))
    v = signed_in.view()
    assert v["connected"] and v["message"] == "" and x._sign_in()["refresh"] in fake.refresh


def test_another_program_holds_our_files(signed_in, fake):
    """For example a backup. On Windows a file cannot be replaced or deleted then."""
    x = signed_in.alphaxiv
    signed_in.due()
    with open(x._sign_in_file):
        assert signed_in.look()["message"] == "" and x._sign_in()["refresh"] in fake.refresh
    with open(x._shelves_file):
        assert signed_in.do("disconnect")[0] == 200
    v = signed_in.view()
    assert "withdrawn at alphaXiv" in v["message"] and fake.refresh == {} and x._shelves()["seen"] == [] and not list(x.home.glob("*.new"))


def test_what_cannot_be_saved_is_said(desk, fake, monkeypatch):
    def full(*_):
        raise OSError("the disk is full")
    go = desk.do("connect")[1]["go"]
    monkeypatch.setattr(desk.alphaxiv, "_save", full)
    status, back, _ = visit(answer(go))
    v = desk.view()
    assert status == 303 and not v["connected"] and "could not save the sign-in" in v["message"] and fake.refresh == {}      # and it does not live on there
    monkeypatch.undo()
    desk.connect()
    monkeypatch.setattr(desk.alphaxiv, "_save", full)
    status, r = desk.do("disconnect")
    assert status == 409 and "still connected" in r["error"] and desk.view()["connected"]


def test_alphaxiv_forgot_us_while_we_were_connected(signed_in, fake):
    signed_in.due()
    fake.clients.clear()
    assert "has ended" in signed_in.look()["message"]
    assert visit(signed_in.do("connect")[1]["go"])[0] == 200                  # the first press works


def test_an_answer_that_got_lost(signed_in, fake):
    signed_in.due()
    fake.fail["/auth/oauth2/token"] = lambda to: to.connection.shutdown(2)
    v = signed_in.look()
    assert v["connected"] and "may have to connect again" in v["message"]
    fake.fail.clear()
    assert signed_in.look()["message"] == ""                                  # this time alphaXiv had not renewed it


def test_two_sign_in_pages_were_finished(desk, fake):
    pages = [desk.do("connect")[1]["go"] for _ in range(2)]
    for go in pages:
        assert visit(answer(go))[0] == 303 and len(fake.refresh) == 1
    assert desk.view()["connected"]
    desk.do("disconnect")
    assert "withdrawn at alphaXiv" in desk.view()["message"] and fake.refresh == {}


def test_the_list_belongs_to_one_sign_in(signed_in, fake):
    """Two PaperViva windows on one computer, and then another person signs in."""
    other = Desktop(signed_in.folder, fake)
    assert [p["title"] for p in other.view()["papers"]] == ["An old draft"]
    fake.refresh.clear()
    fake.access.clear()
    assert "has ended" in other.look()["message"]
    fake.shelves[0]["papers"].clear()
    fake.upload("hers", "Another person's paper", RAW)
    fake.hold = Event()
    visit(answer(signed_in.do("connect")[1]["go"]))
    v = other.ask("papers")[1]["alphaxiv"]
    assert v["connected"] and v["papers"] == [] and v["message"] == "" and v["looking"]
    fake.hold.set()
    assert [p["title"] for p in other.view()["papers"]] == ["Another person's paper"]
    other.do("disconnect")
    assert "withdrawn" in other.view()["message"]
    visit(answer(signed_in.do("connect")[1]["go"]))                           # connected again, but in the first window
    v = other.view()
    assert v["connected"] and v["message"] == ""                              # not "Connected." and "Disconnected." together
    other.server.shutdown()
    other.server.server_close()


def test_a_new_sign_in_waits_until_the_old_one_is_withdrawn(signed_in, fake):
    """alphaXiv ends all sign-ins when a used one comes back. If the withdrawal came later, it would end the new one too."""
    slow = fake.late["/auth/oauth2/revoke"] = Event()
    signed_in.do("disconnect")
    go, done = signed_in.do("connect")[1]["go"], []
    comes_back = Thread(target=lambda: done.append(visit(answer(go))))
    comes_back.start()
    sleep(.3)
    assert not done and not fake.refresh and not signed_in.alphaxiv.connected
    slow.set()
    comes_back.join(10)
    v = signed_in.view()
    assert done and v["connected"] and v["message"] == "" and len(fake.refresh) == 1


def test_the_page_asks_until_it_knows_how_it_ended(signed_in):
    """The sign-in is already deleted, and the sentence about it comes a moment later."""
    signed_in.do("disconnect")
    signed_in.view()
    signed_in.alphaxiv.looking = True
    assert signed_in.ask("papers")[1]["alphaxiv"]["looking"]
    signed_in.alphaxiv.looking = False


@pytest.mark.parametrize("fails", [False, True])
def test_connecting_again_while_an_old_look_is_running(signed_in, fake, fails):
    fake.hold = Event()
    if fails:
        fake.fail["list_library"] = lambda to: (fake.hold.wait(10), fake.fail.clear(), to.connection.shutdown(2))
    signed_in.alphaxiv.last = -1e9
    signed_in.do("look")
    while len(fake.calls) < 2:
        sleep(.01)
    signed_in.do("disconnect")
    visit(answer(signed_in.do("connect")[1]["go"]))
    fake.hold.set()
    end = monotonic() + 10
    while not (v := signed_in.view())["papers"] and monotonic() < end:
        sleep(.01)
    assert v["connected"] and [p["title"] for p in v["papers"]] == ["An old draft"] and v["message"] == ""


# ---------- what is asked for ----------

def test_only_two_things_can_be_asked_for(signed_in, fake):
    n, x = len(fake.calls), signed_in.alphaxiv
    for tool, paper in (("delete_folder", ""), ("publish_paper", "old"), ("list_library", "old"), ("get_paper_content", ""), ("get_paper_content", "not-in-the-list"), ("get_paper_content", "old?x=1")):
        with pytest.raises(ValueError):
            x._ask(tool, paper)
    for id in ("", "not-in-the-list", "../old", "old/../../x"):
        status, r = signed_in.do("prepare", id=id)
        assert status == 409 and "not in the list" in r["error"]
    for body in ({"do": "delete"}, {}, {"do": "shelves"}, {"do": "shelves", "ids": "f1"}):
        assert signed_in.ask("alphaxiv", body)[0] == 400
    assert len(fake.calls) == n
    code = re.sub(r'""".*?"""', "", Path(module.__file__).read_text(encoding="utf-8"), flags=re.S)
    assert code.count('"tools/call"') == 1 and code.count("_open(request") == 1 and code.count("def _ask") == 1


def test_the_author_and_strangers_reach_none_of_it(signed_in):
    for body in ({"do": "connect"}, {"do": "look"}, {"do": "prepare", "id": "old"}, {"do": "disconnect"}):
        assert signed_in.ask("alphaxiv", body, role="author")[0] == 400
        c = http.client.HTTPConnection("127.0.0.1", signed_in.server.server_port, timeout=20)
        c.request("POST", "/organiser/wrong/api/alphaxiv", json.dumps(body), {"Content-Type": "application/json"})
        assert c.getresponse().status == 404
    assert signed_in.ask("papers", role="author")[0] in (400, 409) and signed_in.view()["connected"]
    c = http.client.HTTPConnection("127.0.0.1", signed_in.server.server_port, timeout=20)
    c.request("GET", "/alphaxiv/callback?state=x", headers={"Host": "evil.example"})
    assert c.getresponse().status == 403
    c = http.client.HTTPConnection("127.0.0.1", signed_in.server.server_port, timeout=20)
    c.request("POST", "/alphaxiv/callback", "{}", {"Content-Type": "application/json"})
    assert c.getresponse().status == 404


def test_the_sign_in_never_follows_a_redirect(signed_in, fake):
    other, seen = FakeAlphaXiv(), []
    other.page = lambda to: (seen.append(dict(to.headers)), other.send(to, 200, {}))
    other.answer = lambda to, *_: (seen.append(dict(to.headers)), other.send(to, 200, {}))
    for status in (301, 302, 303, 307, 308):
        fake.fail["list_library"] = lambda to: fake.send(to, status, Location=other.host + "/mcp/v1")
        assert signed_in.look()["message"] and signed_in.view()["connected"]
    assert seen == []
    other.close()


def test_nothing_secret_or_private_is_printed_or_shown(signed_in, fake, capfd):
    bad = [lambda to: fake.send(to, 200, b"secret-access and An old draft"), lambda to: fake.send(to, 500, b"secret"), lambda to: fake.send(to, 403, b"secret"), lambda to: fake.send(to, 200, {"result": {"content": [{"type": "text", "text": "secret-access"}]}}),
           lambda to: fake.send(to, 200, b"data: {\"id\": 1", "text/event-stream"), lambda to: to.connection.shutdown(2)]
    texts = []
    for tool in TOOLS_AND_PATHS:
        for f in bad:
            fake.fail[tool] = f
            signed_in.alphaxiv.pause_until = 0
            signed_in.alphaxiv.message = ""
            looked = signed_in.look()["message"]
            assert bool(looked) is (tool != "get_paper_content")
            signed_in.alphaxiv.pause_until = 0
            signed_in.do("prepare", id="old")
            got = signed_in.view()["message"]
            assert got or tool == "list_library"
            texts += [looked, got]
            signed_in.ask("forget", {})
        fake.fail.clear()
    signed_in.alphaxiv.pause_until = 0
    signed_in.alphaxiv._keep_sign_in(signed_in.alphaxiv._sign_in() | {"access": "secret-access\nX: y"})      # a token that breaks a header
    texts.append(signed_in.look()["message"])
    out = capfd.readouterr()
    assert texts[-1] and not any(w in t for w in ("secret", "old draft", "http") for t in [out.out, out.err, *texts])
    assert signed_in.view()["connected"]


TOOLS_AND_PATHS = ("list_library", "get_paper_content", "/mcp/v1")


def test_a_strange_token_is_not_kept(desk):
    desk.fake.fail["/auth/oauth2/token"] = lambda to: desk.fake.send(to, 200, {"access_token": "a\nb", "token_type": "Bearer"})
    _, v = desk.connect()
    assert not v["connected"] and v["message"] and desk.fake.calls == []


def test_answers_in_every_allowed_form(signed_in, fake):
    title = "Line\u2028separator, naïve 数据"
    fake.upload("u", title, RAW)
    for form in ("sse", "json"):
        fake.stream = form
        assert signed_in.look()["papers"][0]["title"] == " ".join(title.split())
    ours = lambda m: isinstance(m, dict) and m.get("id") == 7
    whole = 'data: {"id": 7,\r\ndata: "x": "a\u2028b"}\r\n\r\n'.encode()

    class Slow:
        def __init__(self, parts): self.parts = [*parts, b""]
        def read1(self, _): return self.parts.pop(0)
    for size in (1, 2, 3, len(whole)):
        parts = [whole[i:i + size] for i in range(0, len(whole), size)]
        assert signed_in.alphaxiv._from_stream(Slow(parts), monotonic() + 5, ours) == {"id": 7, "x": "a\u2028b"}
    with pytest.raises(Trouble):
        signed_in.alphaxiv._from_stream(Slow([b": keepalive\n\n"] * 3), monotonic() - 1, ours)       # signs of life are not an answer


def test_we_do_not_ask_too_often(signed_in, fake):
    n = len(fake.calls)
    for _ in range(5):
        signed_in.do("look")
    signed_in.view()
    assert len(fake.calls) == n
    fake.fail["list_library"] = lambda to: fake.send(to, 429, {"message": "slow down"}, X_Retry_After="600")
    assert "busy" in signed_in.look()["message"] and 500 < signed_in.alphaxiv.pause_until - monotonic() <= 600
    n = len(fake.calls)
    signed_in.alphaxiv.last = -1e9
    signed_in.do("look-now")
    assert "busy" in signed_in.view()["message"] and len(fake.calls) == n


def test_messages_are_true_and_go_away(signed_in, fake):
    fake.fail["get_paper_content"] = lambda to: to.connection.shutdown(2)
    signed_in.do("prepare", id="old")
    said = signed_in.view()["message"]
    assert "could not reach alphaXiv" in said and "try again." in said and "We will" not in said      # nobody asks for this paper on their own
    assert signed_in.look()["message"] == said                                # they may not have read it yet
    signed_in.choose()
    assert signed_in.view()["message"] == ""
    signed_in.ask("forget", {})
    signed_in.do("prepare", id="old")
    signed_in.view()
    fake.refresh.clear()
    fake.access.clear()
    v = signed_in.look()
    assert not v["connected"] and "has ended" in v["message"]                 # the newer and more important one


# ---------- shelves ----------

def test_a_new_shelf_starts_without_news(signed_in, fake):
    fake.upload("mine", "A public paper", RAW, shelf=1, private=False)
    fake.upload("elsewhere", "A private one on another shelf", RAW, shelf=1)
    v = signed_in.look()
    assert v["new"] == [] and v["elsewhere"] == 1
    assert signed_in.do("shelves", ids=["f1", "f2"])[0] == 200
    v = signed_in.view()
    assert v["new"] == [] and v["elsewhere"] == 0 and {p["id"] for p in v["papers"]} == {"old", "mine", "elsewhere"} and all(s["chosen"] for s in v["shelves"])
    fake.upload("next", "Next", RAW, shelf=1)
    fake.upload("next", "Next", RAW)                                          # on both shelves
    assert [p["id"] for p in signed_in.look()["new"]] == ["next"]
    signed_in.do("not-this", id="next")
    v = signed_in.view()
    assert v["new"] == [] and "next" in {p["id"] for p in v["papers"]}        # a click by mistake can be made good
    for ids in ([], ["f1", "unknown"]):
        assert signed_in.do("shelves", ids=ids)[0] == 409


def test_a_look_that_failed_does_not_count_as_seen(desk, fake):
    fake.upload("old", "Old", RAW)
    for bad in ({"result": {"isError": True, "content": [{"type": "text", "text": "{\"folders\": []}"}]}}, {"result": {"content": [{"type": "text", "text": "{\"folders\": [{}]}"}]}}):
        fake.fail["list_library"] = lambda to: fake.send(to, 200, {"jsonrpc": "2.0", "id": desk.alphaxiv.numbers, **bad})
        _, v = desk.connect() if not desk.alphaxiv.connected else (None, desk.look())
        assert v["message"] and v["papers"] == []
    fake.fail.clear()
    v = desk.look()
    assert v["new"] == [] and len(v["papers"]) == 1


def test_a_long_shelf_is_named(signed_in, fake):
    for i in range(55):
        fake.upload(f"p{i}", f"Paper {i}", RAW)
    v = signed_in.look()
    assert [s["cut"] for s in v["shelves"]] == [True, False] and len(v["papers"]) == 50


@pytest.mark.parametrize("papers, gone", [(70, 15), (52, 3), (51, 1), (40, 5)])
def test_old_papers_that_move_up_are_not_news(desk, fake, papers, gone):
    for i in range(papers):
        fake.upload(f"p{i}", f"Paper {i}", RAW)
    assert desk.connect()[1]["new"] == []
    shelf = fake.shelves[0]["papers"]
    del shelf[:gone]
    assert desk.look()["new"] == []
    fake.upload("n1", "News 1", RAW)
    fake.upload("n2", "News 2", RAW)
    assert [p["id"] for p in desk.look()["new"]] == ["n2", "n1"]
    desk.do("not-this", id="n2")
    del shelf[5]
    assert [p["id"] for p in desk.look()["new"]] == ["n1"]


# ---------- the text ----------

def test_the_text_goes_only_to_the_question_it_was_asked_for(signed_in, fake):
    fake.hold = Event()
    signed_in.do("prepare", id="old")
    assert signed_in.ask("papers")[1]["alphaxiv"]["getting"] == "An old draft"
    assert signed_in.do("prepare", id="old")[0] == 409
    signed_in.choose()                                                        # meanwhile the person adds a PDF
    fake.hold.set()
    assert "in the meantime" in signed_in.view()["message"]
    assert signed_in.ask("papers")[1]["adding"]["file"] == "My paper.pdf"


def test_an_open_question_is_never_replaced(signed_in, fake):
    """A click meant for one paper must not send another one that arrived a moment before."""
    signed_in.choose()
    status, r = signed_in.do("prepare", id="old")
    assert status == 409 and "My paper.pdf" in r["error"] and len(fake.calls) == 1 and signed_in.adds()["file"] == "My paper.pdf"
    signed_in.ask("forget", {})
    signed_in.do("prepare", id="old")
    signed_in.view()
    assert signed_in.adds()["file"] == "An old draft"
    signed_in.model = reader(_5=Unavailable("gone"))
    signed_in.yes()
    assert signed_in.wait()["step"] == "failed" and signed_in.do("prepare", id="old")[0] == 409      # "Try again" stands in the same place


def test_the_same_paper_was_uploaded_twice(signed_in, fake):
    fake.upload("one", "Draft", RAW)
    fake.upload("two", "Draft, again", RAW)
    assert [p["id"] for p in signed_in.look()["new"]] == ["two", "one"]
    signed_in.model = reader(_5=Unavailable("gone"))
    signed_in.do("prepare", id="one")
    signed_in.view()
    signed_in.yes()
    assert signed_in.wait()["step"] == "failed"
    signed_in.ask("forget", {})
    signed_in.model = reader()
    signed_in.do("prepare", id="two")                                         # the same words, so it goes on where the first one stopped
    signed_in.view()
    signed_in.yes()
    assert signed_in.wait()["step"] == "done" and signed_in.view()["new"] == []
    fake.upload("three", "Draft, once more", RAW)
    signed_in.look()
    signed_in.do("prepare", id="three")
    v = signed_in.view()
    assert "already read" in v["message"] and v["new"] == [] and {p["here"]["name"] for p in v["papers"] if p["id"] != "old"} == {"Draft"}


def test_nothing_arrives_after_disconnecting(signed_in, fake):
    fake.hold = Event()
    signed_in.do("prepare", id="old")
    while len(fake.calls) < 2:
        sleep(.01)
    signed_in.do("disconnect")
    fake.hold.set()
    end = monotonic() + 10
    while signed_in.alphaxiv.getting and monotonic() < end:
        sleep(.01)
    assert "withdrawn at alphaXiv" in signed_in.view()["message"] and signed_in.adds()["step"] == "none"


def test_a_text_that_arrives_while_the_page_asks(signed_in, monkeypatch):
    """The page must learn that it has to ask again at once, not after 20 seconds."""
    x, view = signed_in.alphaxiv, signed_in.adding.view

    def arrives():
        found, x.getting = view(), ""
        return found
    x.getting = "A paper"
    monkeypatch.setattr(signed_in.adding, "view", arrives)
    assert signed_in.ask("papers")[1]["alphaxiv"]["getting"] == "A paper" and signed_in.ask("papers")[1]["alphaxiv"]["getting"] == ""


def test_the_page_knows_what_was_sent_and_what_is_being_read(signed_in):
    signed_in.do("prepare", id="old")
    signed_in.view()
    assert signed_in.adds()["sent"] is False
    signed_in.model = reader(_5=Unavailable("gone"))
    signed_in.yes()
    signed_in.wait()
    folder = signed_in.folder / "papers" / "An old draft"
    (folder / "ai-calls.jsonl").write_text("{}\n")                            # the real connection writes this, our stand-in does not
    signed_in.ask("forget", {})
    signed_in.ask("go-on", {"name": "An old draft"})
    assert signed_in.adds()["step"] == "chosen" and signed_in.adds()["sent"] is True
    signed_in.adding.step = "reading"
    assert signed_in.view()["papers"][0]["here"] == {"name": "An old draft", "ready": False, "refused": False, "reading": True}
    signed_in.adding.step = "chosen"


@pytest.mark.parametrize("text, words", [("", "could not give us"), ("No text.", "did not send the text"), ("# A summary\n" + "word " * 300, "looks like a summary"), ("Overview\n## A\nx\n## B\ny\n### C\n" + "word " * 300, "looks like a summary")])
def test_a_text_that_is_not_the_paper(signed_in, fake, text, words):
    fake.fail["get_paper_content"] = lambda to: fake.send(to, 200, {"jsonrpc": "2.0", "id": signed_in.alphaxiv.numbers, "result": {"content": [{"type": "text", "text": text}]}})
    signed_in.do("prepare", id="old")
    assert words in signed_in.view()["message"] and signed_in.ask("papers")[1]["adding"]["step"] == "none"


def test_a_prompt_in_the_appendix_is_not_a_summary():
    body = "A paper about language models\n" + "It has many words in it. " * 200
    assert "Task" in read_text(f"{body}\n# Task\nDo it.\n## Rules\nNone.\n## Output\nWords.\n### End\n".encode()).text
    with pytest.raises(CannotRead):
        read_text(b"\n  # Title\n" + b"word " * 300)


def test_page_numbers_are_given_only_when_the_paper_confirms_them(signed_in, fake):
    d = read_text(RAW.encode())
    assert d.paged and len(d.pages) == 2 and d.page(0) == 1 and d.page(len(d.text) - 1) == 2 and "[page 2]" in d.for_model()
    split = "\n".join(PAPER) + "\n\n" + "a = b\n" + END + "\n1\n\n" + END + "\n2"             # an empty line inside page 1
    assert not read_text(split.encode()).paged                                # it could also be a page 1 without a number, and a formula on page 2 that ends in 1
    page = lambda n, more="": f"{more}{END} {END}\n{n}"
    eight = [page(n) for n in range(1, 9)]
    d = read_text("\n\n".join(eight).encode())
    assert d.paged and len(d.pages) == 8
    for n in (1, 2, 5, 8):                                                    # a formula on page n ends in n, followed by an empty line
        assert not read_text("\n\n".join([*eight[:n - 1], page(n, f"x\n{n}\n\nN "), *eight[n:]]).encode()).paged
    assert read_text("\n\n".join([*eight[:4], page(5, "x\n2\n\nN "), *eight[5:]]).encode()).paged      # another number says nothing
    for main, more in ((4, 6), (2, 4), (8, 12), (1, 5)):                      # a supplement that counts from 1 again
        assert not read_text("\n\n".join([page(n) for n in range(1, main + 1)] + [page(n) for n in range(1, more + 1)]).encode()).paged
    assert read_text("\n\n".join([*eight[:2], page(3, "x\n\nN "), *eight[3:]]).encode()).paged      # an empty line inside page 3
    bare = f"{END} {END}"
    for pages in ([bare, page(2, f"x\n1\n\n{bare} ")], [f"x\n1\n\n{bare}", page(2)]):       # page 1 prints no number, and a formula ends in 1
        assert not read_text("\n\n".join([*pages, *eight[2:]]).encode()).paged
    for n in range(1, 6):                                                     # a short paper without any printed number
        for ending in range(1, n + 2):
            assert not read_text("\n\n".join([*[bare] * (n - 1), f"{bare}\nx\n{ending}\n\n{bare}"]).encode()).paged
        assert n == 1 or not read_text("\n\n".join([*[bare] * (n - 1), f"{bare}\n1"]).encode()).paged      # the last cell of a table
    assert read_text("\n\n".join([page(1, "# Task\nx\n# Rules\ny\n# Output\nz\n"), *eight[1:]]).encode()).paged      # a prompt on page 1 is not a summary
    words = lambda n: "\n".join(f"The {['amber', 'birch', 'cedar', 'dune', 'ember', 'fjord'][n]} {w} stands on this page and on no other page of the paper." for w in ("river", "tower", "garden", "bridge", "harbour"))
    lines = lambda n, size=55, text="": "\n".join([*(f"{i:03}" for i in range(n * size, n * size + size)), text or words(n)])
    copy = [lines(n) for n in range(6)]                                       # a review copy: line numbers on every page, and no page number
    d = read_text("\n\n".join(copy).encode())
    assert d.paged and len(d.pages) == 6 and "054" not in d.text and d.page(len(d.text) - 1) == 6
    for wrong in ([*copy[:3], lines(3, text=f"x\n\n{bare}"), *copy[4:]], [*copy[:2], *copy[3:]], copy[1:], [*copy[:5], bare], [copy[0], copy[0]], [bare, *copy]):
        assert not read_text("\n\n".join(wrong).encode()).paged              # an empty line inside a page, or a page that is missing or prints no line numbers
    d = read_text(RAW.replace("\n1\n\n", "\n\n").removesuffix("\n2").encode())                # no printed numbers
    assert not d.paged and d.page(0) is None and "[page" not in d.for_model() and d.find(PAPER[0])[0] is None
    fake.texts["old"] = RAW2.replace("\n1\n\n", "\n\n").removesuffix("\n2")
    signed_in.do("prepare", id="old")
    signed_in.view()
    assert signed_in.ask("papers")[1]["adding"]["pages"] is None
    signed_in.yes()
    assert signed_in.wait()["step"] == "done"
    folder = signed_in.folder / "papers" / "An old draft"
    graph = json.loads((folder / "graph.json").read_text(encoding="utf-8"))
    assert not (folder / "pages.json").exists() and {a["page"] for n in graph["nodes"] for a in n["anchors"]} == {None} and all(t["pages"] == [] for t in graph["topics"])
    assert "page not known" in (folder / "check-this.md").read_text(encoding="utf-8")
    links = signed_in.ask("open", {"name": "An old draft"})[1]
    assert signed_in.ask("interview", role="author", code=links["author"].split("/")[2])[1]["topics"][0]["pages"] == []


# ---------- the program ----------

def test_the_real_address_and_place():
    assert HOST == "https://api.alphaxiv.org"
    source = Path(web.__file__).read_text(encoding="utf-8")
    assert 'AlphaXiv(Path.home() / ".paperviva")' in source                   # never inside the project
    page = (Path(web.ROOT) / "web" / "alphaxiv.js").read_text(encoding="utf-8")
    for promise in ("never sees your password", "would allow more", "disconnect at any time", "ask again before it goes to an AI service"):
        assert promise in page


def test_without_alphaxiv_the_page_still_works(desk):
    desk.desk.alphaxiv = None
    assert desk.ask("papers")[1]["alphaxiv"] is None and desk.do("connect")[0] == 400
    assert visit(f"http://127.0.0.1:{desk.server.server_port}/alphaxiv/callback?state=x")[0] == 404


def test_it_looks_on_its_own(signed_in, fake, monkeypatch):
    monkeypatch.setattr(module, "EVERY", .05)
    monkeypatch.setattr(module, "AGAIN", 0)
    stop, n = Event(), len(fake.calls)
    signed_in.alphaxiv.keep_looking(stop)
    end = monotonic() + 10
    while len(fake.calls) < n + 3 and monotonic() < end:
        sleep(.02)
    stop.set()
    assert len(fake.calls) >= n + 3
