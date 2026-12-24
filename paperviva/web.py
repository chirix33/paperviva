"""The local web app: one author for each paper.

    .venv/Scripts/python -m paperviva.web                               the invented example, with fixed answers and no AI
    .venv/Scripts/python -m paperviva.web --paper papers/<name>         a paper read with paperviva.reader
    .venv/Scripts/python -m paperviva.web --paper examples/workflow --model qwen      the example, with an AI model

It prints two links. The organiser's link opens everything, and there a PDF can be added and other papers opened. Each paper has its own two links. The author's link opens the interview only, and the report
and chart once it is over. The server answers on this computer only, and no page loads anything from the internet. With an AI model, this program
sends the manuscript and the answers to the service named on the pages. After "Connect alphaXiv" it also looks at the person's library there.
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import socket
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock, Thread
from typing import Callable, Optional
from urllib.parse import parse_qsl, unquote

from pydantic import TypeAdapter

from .adding import Adding
from .alphaxiv import AlphaXiv, Trouble
from .interviewer import Interviewer
from .llm import DEFAULT, MODELS, READS_PAPERS, Model, Unavailable
from .locks import hold
from .model import Graph, ScopeEntry
from .papercheck import PaperReader, load, mark
from .report import build_report, to_markdown
from .scripted import Scripted
from .session import Interview, Refused
from .views import chart_view, graph_view, paper_view, report_view

ROOT = Path(__file__).parent
PAGES = {"author": "interview.html", "organiser": "organiser.html"}
TYPES = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8",
         ".woff2": "font/woff2", ".svg": "image/svg+xml", ".png": "image/png"}
MAX_BODY, MAX_PDF = 1_000_000, 50_000_000
CALLBACK = "alphaxiv/callback"                            # where alphaXiv sends the person after the sign-in
ENTRIES = TypeAdapter(list[ScopeEntry])


class Unexpected(Exception):
    """The request itself is wrong. Any other exception is a fault of ours."""


class App:
    """Everything the pages can ask for. No HTTP here."""

    def __init__(self, paper: Path, runs: Path, model: Optional[Model] = None):
        """Without a model: only the invented example, with its fixed answers."""
        self.paper, self.runs, self.model = paper, runs, model
        self.codes = self._codes(runs / "codes.json")
        self.checks, self.checking = {}, Lock()           # full-paper checks that are running or failed since the start
        self._open()

    def _open(self):
        """An interview keeps its own copy of the paper and graph. Correcting the graph, or reading the paper again, never changes an interview that has begun."""
        source, kept, files = self.paper, self.runs / "paper", ("graph.json", "manuscript.txt")
        if (self.runs / "interview.json").exists() and all((kept / x).exists() for x in files):
            if any((kept / x).read_bytes() != (source / x).read_bytes() for x in files):
                print("The graph of this paper was changed after this interview began. The interview keeps the version it began with. A new interview will use the new one.", flush=True)
            source = kept
        self.graph = Graph.model_validate_json((source / "graph.json").read_text(encoding="utf-8"))
        self.text = (source / "manuscript.txt").read_text(encoding="utf-8")
        if source is not kept:
            kept.mkdir(parents=True, exist_ok=True)
            for x in files:
                (kept / x).write_bytes((source / x).read_bytes())
        self.pages = self._pages(source) or self._pages(self.paper)
        model = self.model
        self.helper = Interviewer(self.graph, self.text, model, self.runs / f"questions-{model.name}.json") if model else Scripted.load(self.paper)
        self.interview = Interview(self.runs, self.graph, self.helper)
        reader, name = self.runs / "model.txt", model.name if model else "none"
        before = reader.read_text(encoding="utf-8") if reader.exists() else "none"
        if not self.interview.record:
            reader.write_text(name, encoding="utf-8")
        elif before != name and not self.interview.finished:       # one interview, one model
            raise ValueError(f"This interview was started with the model {before!r}. Start PaperViva with that one until it is finished.")

    def _pages(self, folder: Path) -> Optional[list[int]]:
        """Where each page begins. Older papers do not have it, and then the report says "page not known"."""
        try:
            same = (folder / "manuscript.txt").read_text(encoding="utf-8") == self.text
            starts = json.loads((folder / "pages.json").read_text(encoding="utf-8"))
            return starts if same and starts == sorted(starts) and all(isinstance(x, int) for x in starts) else None
        except (OSError, ValueError, TypeError):
            return None

    # ---------- the full-paper check ----------

    def paper_check(self):
        """The saved check, "waiting" or "failed", or None. It is made once, after the interview, beside the record and never in it."""
        record = self.interview.record
        if not self.interview.finished:
            return None
        key = mark(self.text, record)
        file = self.runs / f"paper-check-{key[:10]}.json"     # a new interview never overwrites an old one's
        if found := load(file, self.text, record):
            return found
        if not self.model:
            return None
        with self.checking:
            if found := load(file, self.text, record):    # it may have been finished a moment ago
                return found
            if key not in self.checks:
                self.checks[key] = "waiting"
                Thread(target=self._compare, args=(key, record, file, self.text, self.pages), daemon=True).start()
            return self.checks[key]

    def _compare(self, key: str, record, file: Path, text: str, pages):
        try:
            done = PaperReader(text, self.model, pages).check(record)
            draft = file.with_suffix(".tmp")
            draft.write_text(done.model_dump_json(indent=1), encoding="utf-8")
            os.replace(draft, file)
            self.checks.pop(key, None)
        except Exception as e:                            # the report must open whatever happens here
            print(f"The answers could not be compared with the full paper: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            self.checks[key] = "failed"

    def prepare(self):
        """Write the first questions for the graph page while the pages can already be used."""
        def write():
            try:
                self.helper.prepare()
            except Unavailable as e:
                print(f"The questions for the graph page could not be written ({e}). It shows fixed ones for now.", flush=True)
        if self.model:
            Thread(target=write, daemon=True).start()

    def _codes(self, file: Path) -> dict[str, str]:
        """Kept, so that the links still work after a restart."""
        if not file.exists():
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(json.dumps({role: secrets.token_urlsafe(12) for role in PAGES}), encoding="utf-8")
        return json.loads(file.read_text(encoding="utf-8"))

    def role(self, role: str, code: str) -> bool:
        return role in PAGES and secrets.compare_digest(self.codes[role].encode(), code.encode())

    def _report(self):
        """Nothing before the interview is over, except that there is nothing yet (R2)."""
        i = self.interview
        if i.record and not i.finished:
            raise Refused("The interview is still open. The report appears when it has ended.")
        return build_report(self.graph, i.record.author if i.record else "author not named yet", i.record, self.paper_check())

    def get(self, role: str, what: str):
        i = self.interview
        if role == "author":
            if what == "interview":
                return i.author_view()
            if not i.finished:                            # 7.5: nothing about the ranking before the end
                raise Refused("This opens when the interview has ended.")
        if what == "report":
            return report_view(self._report())
        if what == "report.md":
            return to_markdown(self._report())
        if what == "chart":
            return chart_view(self.graph, i.record, self.paper_check())
        if role == "organiser":
            if what == "graph":
                return graph_view(self.graph, self.helper)
            if what == "paper":
                status = "damaged" if i.damaged else "finished" if i.finished else "open" if i.record else "not started"
                return paper_view(self.graph, self.text) | {"status": status, "service": self.helper.service, "limit": i.limit, "author_link": f"/author/{self.codes['author']}/"}
        raise Unexpected(what)

    def post(self, role: str, what: str, body: dict):
        i = self.interview
        if role == "organiser":
            if what != "start-again":
                raise Unexpected(what)
            with i.lock:
                i.start_again()
                before = self.graph
                self._open()
            if self.graph != before:
                self.prepare()
            return {}
        try:                                              # only what the page sent. Our own faults must not look like its fault.
            number = int(body["interview"])
            if what in ("check-scope", "begin"):
                sent = str(body["name"]), ENTRIES.validate_python(body["scope"])
            elif what == "reply":
                sent = int(body["turn"]), str(body["reply"]), str(body.get("text", "")), tuple(str(r) for r in body.get("not_mine", []))
            elif what in ("pause", "resume", "stop"):
                sent = ()
            else:
                raise Unexpected(what)
        except (KeyError, TypeError, ValueError) as e:
            raise Unexpected(what) from e
        with i.lock:
            if number != i.number:
                raise Refused("This page belongs to an earlier interview. Here is the current one.")
            found = getattr(i, what.replace("-", "_"))(*sent)
            self.paper_check()                            # starts it as soon as the interview is over
            return found if what == "check-scope" else i.author_view()


class Desk:
    """All papers that are open in this program. The code in a link says which one it belongs to."""
    GET, POST = ("papers",), ("choose", "forget", "read", "go-on", "open", "alphaxiv")
    port = 0

    def __init__(self, app: App, adding: Optional[Adding] = None, model: Optional[Callable[[Path], Model]] = None, alphaxiv: Optional[AlphaXiv] = None):
        """`model` makes the model for the interviews about papers that are opened from the page. Without `adding` there is one paper only."""
        self.apps, self.adding, self.model, self.alphaxiv, self.lock, self.held = [app], adding, model, alphaxiv, Lock(), []

    def find(self, role: str, code: str) -> Optional[App]:
        return next((a for a in list(self.apps) if a.role(role, code)), None)

    def get(self, app: App) -> dict:
        getting = self.alphaxiv.getting if self.alphaxiv else ""      # before we look at the question: it may arrive just now, and then the page has to ask again soon
        found = self._get(app)
        if getting and found["alphaxiv"]["connected"]:
            found["alphaxiv"]["getting"] = getting
        return found

    def _get(self, app: App) -> dict:
        reader, asks = self.adding.model(self.adding.papers / "none"), self.model(self.adding.runs / "none")      # only to name them
        return {"adding": self.adding.view(), "largest": MAX_PDF, "papers": [p | {"here": self._is(app, p["name"])} for p in self.adding.known()],
                "reader": reader.kind.label, "asks": asks.kind.label, "read_stop": reader.stop, "stop": asks.stop,
                "alphaxiv": self.alphaxiv.view(self.adding.from_alphaxiv()) if self.alphaxiv else None}

    def _is(self, app: App, name: str) -> bool:
        return app.paper.resolve() == (self.adding.papers / name).resolve()

    def post(self, app: App, what: str, body: dict) -> dict:
        name, add = str(body.get("name", "")), self.adding
        if self.alphaxiv and what != "alphaxiv":
            self.alphaxiv.message = ""                    # the person went on with something else
        if what == "choose":
            add.choose(body["pdf"], name)
        elif what == "go-on":
            add.go_on(name)
        elif what == "forget":
            add.forget()
        elif what == "read":
            if body.get("agree") is not True:
                raise Unexpected("agree")
            runs = self.adding.runs / add.read(str(body.get("ticket", "")), body.get("anyway") is True).name
            runs.mkdir(parents=True, exist_ok=True)
            (runs / "agreed.txt").write_text(service(self.model(runs)), encoding="utf-8")       # the page named both services
        elif what == "alphaxiv":
            try:
                return self._alphaxiv(app, str(body.get("do", "")), body)
            except Trouble as e:
                raise Refused(str(e)) from None
        else:
            return self._open(name, body.get("agree") is True)
        return {}

    def _alphaxiv(self, app: App, do: str, body: dict) -> dict:
        x, id = self.alphaxiv, str(body.get("id", ""))
        if not x:
            raise Unexpected("alphaxiv")
        if do == "look":                                  # the page did this on its own, so what it says stays
            x.look()
            return {}
        x.message = ""
        if do == "look-now":
            x.look(pressed=True)
        elif do == "connect":
            return {"go": x.connect(f"http://127.0.0.1:{self.port}/{CALLBACK}", f"/organiser/{app.codes['organiser']}/#papers")}
        elif do == "disconnect":
            x.disconnect()
        elif do == "shelves" and isinstance(body.get("ids"), list):
            x.choose_shelves([str(i) for i in body["ids"]])
        elif do == "not-this":
            x.not_this(id)
        elif do == "prepare":
            ticket = self.adding.free()
            x.prepare(id, lambda text, title, id: self.adding.choose_text(text, title, id, ticket))
        else:
            raise Unexpected("alphaxiv")
        return {}

    def _open(self, name: str, yes: bool) -> dict:
        with self.lock:
            if not any(p["name"] == name and p["ready"] for p in self.adding.known()):
                raise Refused("There is no such paper.")
            app = next((a for a in self.apps if self._is(a, name)), None)
            if not app:
                runs = self.adding.runs / name
                model = self.model(runs)
                said = runs / "agreed.txt"
                if not yes and not (said.exists() and said.read_text(encoding="utf-8") == service(model)):
                    return {"ask": f"The text of this paper and the answers will be sent to {service(model)}. They are asked not to keep the text and not to train on it. This may cost up to ${model.stop:.2f}."}
                held = only_one(runs)
                if not held:
                    raise Refused("This paper is already open in another PaperViva window. Use that window, or stop it first.")
                try:
                    app = App(self.adding.papers / name, runs, model)
                except ValueError as e:
                    held.close()
                    raise Refused(str(e)) from None
                except BaseException:
                    held.close()
                    raise
                said.write_text(service(model), encoding="utf-8")
                self.held.append(held)
                self.apps.append(app)
                app.prepare()
            return {role: f"/{role}/{app.codes[role]}/" for role in PAGES}


class Handler(BaseHTTPRequestHandler):
    desk: Desk
    server_version, sys_version = "PaperViva", ""

    def do_GET(self):
        self._answer(False)

    def do_POST(self):
        self.unread = True
        self._answer(True)
        if self.unread:
            self._let_go()

    def _let_go(self):
        """Closing while the page is still sending can also drop our answer, so take in the rest, within limits."""
        try:
            self.connection.shutdown(socket.SHUT_WR)
            self.connection.settimeout(1)
            for _ in range(200):
                if not self.rfile.read1(65536):
                    break
        except OSError:
            pass

    def _answer(self, posting: bool):
        try:
            # Another website could point its own name at this computer. Its requests would carry that name.
            if (self.headers.get("Host") or "").rsplit(":", 1)[0] not in ("127.0.0.1", "localhost"):
                return self._send(403, "Not allowed.", "text/plain")
            parts = self.path.split("?")[0].strip("/").split("/")
            if parts[0] == "static" and len(parts) == 2 and not posting:
                return self._file(parts[1])
            if "/".join(parts) == CALLBACK and self.desk.alphaxiv and not posting:
                return self._returned()
            app = self.desk.find(parts[0], parts[1]) if len(parts) >= 2 else None
            if not app:
                return self._send(404, "Please open the full link that was printed when PaperViva started.", "text/plain")
            role, rest = parts[0], parts[2:]
            if not rest and not posting:
                return self._file(PAGES[role])
            if len(rest) != 2 or rest[0] != "api":
                return self._send(404, "Not found.", "text/plain")
            if role == "organiser" and self.desk.adding and rest[1] in (Desk.POST if posting else Desk.GET):
                found = self.desk.post(app, rest[1], self._pdf() if rest[1] == "choose" else self._body()) if posting else self.desk.get(app)
            else:
                found = app.post(role, rest[1], self._body()) if posting else app.get(role, rest[1])
            if isinstance(found, str):
                return self._send(200, found, "text/markdown")
            self._send(200, json.dumps(found, ensure_ascii=False), "application/json")
        except Refused as e:
            self._error(409, str(e))
        except Unexpected:
            self._error(400, "The page sent something we did not expect. Please reload it.")
        except Exception as e:                            # V18: the reason can give the ranking away, so it goes to the terminal only
            print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
            self._error(500, "Something went wrong on our side. Nothing was lost. Please try again.")

    def _returned(self):
        """alphaXiv sends the person back here. Anybody can open this address, so it says nothing about the papers. The code in it must not stay in the address bar."""
        page = self.desk.alphaxiv.returned(dict(parse_qsl(self.path.partition("?")[2], keep_blank_values=True)))
        if page:
            return self._send(303, "", "text/plain", {"Location": page})
        self._send(400, "This sign-in was not started here, or it is too old. Please go back to the PaperViva page and press “Connect alphaXiv” again. If you just signed in, look there first: it may already be connected.", "text/plain")

    def _body(self) -> dict:
        size = self.headers.get("Content-Length") or "0"
        if not (self.headers.get("Content-Type") or "").startswith("application/json") or not size.isascii() or not size.isdigit() or int(size) > MAX_BODY:
            raise Unexpected("body")
        try:
            sent = self.rfile.read(int(size))
            self.unread = False
            body = json.loads(sent or b"{}")
        except ValueError as e:
            raise Unexpected("body") from e
        if not isinstance(body, dict):
            raise Unexpected("body")
        return body

    def _pdf(self) -> dict:
        size = self.headers.get("Content-Length") or "0"
        if self.headers.get("Content-Type") != "application/pdf" or not size.isascii() or not size.isdigit():     # a form on another website cannot send this kind
            raise Unexpected("pdf")
        if int(size) > MAX_PDF:
            raise Refused(f"This file is too large. The limit is {MAX_PDF // 1_000_000} MB.")
        sent = self.rfile.read(int(size))
        self.unread = False
        return {"pdf": sent, "name": unquote(self.headers.get("X-File-Name") or "")}

    def _file(self, name: str):
        file = ROOT / "web" / name
        if file.parent != ROOT / "web" or file.suffix not in TYPES or not file.is_file():
            return self._send(404, "Not found.", "text/plain")
        self._send(200, file.read_bytes(), TYPES[file.suffix])

    def _error(self, status: int, message: str):
        self._send(status, json.dumps({"error": message}), "application/json")

    def _send(self, status: int, text: str | bytes, kind: str, more: Optional[dict] = None):
        data, kind = (text, kind) if isinstance(text, bytes) else (text.encode(), f"{kind}; charset=utf-8")
        self.send_response(status)
        for k, v in {"Content-Type": kind, "Content-Length": str(len(data)), "Cache-Control": "no-store",
                     "Content-Security-Policy": "default-src 'self'", "Referrer-Policy": "no-referrer", "X-Content-Type-Options": "nosniff", **(more or {})}.items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *_):                            # addresses hold the codes
        pass


class Server(ThreadingHTTPServer):
    allow_reuse_address = os.name != "nt"                 # on Windows this would let two programs share one port


def serve(app: App | Desk, port: int) -> ThreadingHTTPServer:
    desk = app if isinstance(app, Desk) else Desk(app)
    server = Server(("127.0.0.1", port), type("Bound", (Handler,), {"desk": desk}))
    desk.port = server.server_port
    return server


def only_one(runs: Path):
    """Holds the folder while the returned file is open. Two programs on one folder could overwrite each other's interview."""
    return hold(runs / "in-use.lock")


def service(model: Model) -> str:
    return f"{model.kind.label}, reached through OpenRouter ({model.kind.id})"


def agreed(file: Path, model: Model, stop: float, yes: bool) -> bool:
    """Asked once for each paper and service (section 15)."""
    who = service(model)
    print(f"The manuscript and the answers are sent to: {who}. They are asked not to keep the text and not to train on it. This may cost up to ${stop:.2f} for this paper.", flush=True)
    if not yes and not (file.exists() and file.read_text(encoding="utf-8") == who):
        try:
            if input("Send them? [y/N] ").strip().lower() not in ("y", "yes"):
                return False
        except EOFError:
            return False
    file.write_text(who, encoding="utf-8")
    return True


def main():
    a = argparse.ArgumentParser(description="PaperViva on this computer")
    a.add_argument("--paper", type=Path, default=ROOT.parent / "examples" / "workflow", help="a folder made by paperviva.reader")
    a.add_argument("--model", choices=[*MODELS, "none"], help=f"the AI model. Default: {DEFAULT}, or none for the invented example")
    a.add_argument("--stop", type=float, default=1.0, help="stop using the AI service after this many dollars for one paper")
    a.add_argument("--read-stop", type=float, default=0.5, help="the same for reading a PDF that is added on the page")
    a.add_argument("--runs", type=Path, help="where the interview is saved. Default: a folder for each paper in runs/")
    a.add_argument("--papers", type=Path, default=ROOT.parent / "papers", help="where papers that are added on the page are kept. Default: papers/")
    a.add_argument("--port", type=int, default=8765)
    a.add_argument("--yes", action="store_true", help="send the manuscript to the AI service without asking")
    o = a.parse_args()
    if not (o.paper / "graph.json").exists():
        sys.exit(f"There is no graph.json in {o.paper}. Read the paper first: python -m paperviva.reader paper.pdf")
    scripted = (o.paper / "script.json").exists()
    name = o.model or ("none" if scripted else DEFAULT)
    if name == "none" and not scripted:
        sys.exit("This paper needs an AI model, because it has no fixed answers.")
    # The example with fixed answers and the example with a model are different interviews.
    o.runs = o.runs or ROOT.parent / "runs" / ("example" if name == "none" else o.paper.resolve().name)
    held = only_one(o.runs)
    if not held:
        sys.exit(f"PaperViva is already running with the folder {o.runs}. Use that window, or stop it first.")
    model = None if name == "none" else Model(name, o.runs / "ai-calls.jsonl", o.stop)
    if model and not agreed(o.runs / "agreed.txt", model, o.stop, o.yes):
        sys.exit("Nothing was sent.")
    try:
        app = App(o.paper, o.runs, model)
    except ValueError as e:
        sys.exit(str(e))
    asks = name if model else DEFAULT
    adding = Adding(o.papers, ROOT.parent / "runs", lambda folder: Model(READS_PAPERS, folder / "ai-calls.jsonl", o.read_stop))
    alphaxiv = AlphaXiv(Path.home() / ".paperviva")       # not in the project, which may be shared
    try:
        server = serve(Desk(app, adding, lambda runs: Model(asks, runs / "ai-calls.jsonl", o.stop), alphaxiv), o.port)
    except OSError:
        sys.exit(f"Port {o.port} is already in use. Choose another one, for example: --port {o.port + 1}")
    for role in ("organiser", "author"):
        print(f"{role:>9}: http://127.0.0.1:{server.server_port}/{role}/{app.codes[role]}/", flush=True)
    app.prepare()
    alphaxiv.keep_looking()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    alphaxiv.finish()


if __name__ == "__main__":
    main()
