"""Shows the papers in a person's alphaXiv library and fetches the text of one they pick (docs/author_tool_plan.md, stage 4b).

    connect      the person signs in on alphaXiv's own page (OAuth 2.1 with PKCE). We never see the password.
    look         asks for the list of the library, in the background
    prepare      fetches the text of one paper to this computer. The page then asks before it goes to an AI service.
    disconnect   deletes the sign-in here and withdraws it at alphaXiv

alphaXiv has no read-only sign-in, so `_ask` is the only way out and knows two requests: list the library, and read one paper from
that list. The sign-in is kept in the person's user folder, not in the project, which may be shared. No text from alphaXiv's
answers, no address and no token ever goes into a message or the terminal.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import secrets
import sys
from contextlib import contextmanager
from datetime import datetime
from http.client import HTTPException
from pathlib import Path
from threading import Event, Lock, RLock, Thread
from time import monotonic, sleep, time
from typing import Callable, Optional
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .locks import held
from .session import Refused

HOST = "https://api.alphaxiv.org"
PROTOCOL = "2025-11-25"
SCOPE = "email profile offline_access"                    # what alphaXiv asks for, and leave to stay signed in
TIMEOUT, LARGEST = 25, 10_000_000                         # seconds for one request, bytes of one answer
SIGN_IN_TIME, SIGN_INS = 600, 5                           # how long an open sign-in page stays valid, and how many can be open
LEAVES = 8                                                # seconds for withdrawing a sign-in: a new one waits for that
EVERY, AGAIN, PRESSED = 1800, 15, 5                       # seconds between two looks: on our own, when the person comes back to the page, with the button
ID = re.compile(r"[A-Za-z0-9][\w.-]*(?:/[A-Za-z0-9][\w.-]*)?", re.ASCII)

UNREACHABLE = "We could not reach alphaXiv. Please check your internet connection and try again."
UNSURE = "alphaXiv did not answer when we renewed your sign-in. We will try again later. You may have to connect again."
BUSY = "alphaXiv is busy. Please try again in a few minutes."
BROKEN = "alphaXiv has a problem right now. Please try again in a few minutes."
OURS = "Something went wrong on our side. Please try again."
STRANGE = "alphaXiv sent an answer that we could not read. Please try again later, or add the PDF instead."
ENDED = "Your alphaXiv sign-in has ended. Please connect again."
NO_TEXT = "alphaXiv could not give us the text of this paper. Please try again later, or add the PDF instead."
LEAVING = "Disconnected. The sign-in was deleted here. We are withdrawing it at alphaXiv…"
LEFT = "Disconnected. The sign-in was deleted here and withdrawn at alphaXiv. Papers that you already prepared stay on this computer."
NOT_LEFT = "Disconnected. The sign-in was deleted here, but alphaXiv did not confirm that it was withdrawn there. Please remove PaperViva in your alphaXiv settings, under “Connected apps”."


class Trouble(Exception):
    """Something went wrong between us and alphaXiv. The text is for the person, and it is always one of ours."""


class SignedOut(Trouble):
    pass


class NoAnswer(Trouble):
    """Our request went out, but no answer came. alphaXiv may have done what we asked."""


class _NoRedirects(HTTPRedirectHandler):
    """Python would send the sign-in along to whatever address an answer names."""

    def redirect_request(self, *_):
        return None


_open = build_opener(_NoRedirects).open


def _patient(step: Callable):
    """Windows refuses to replace a file while the page is just reading it, and the other way round."""
    for left in range(40, -1, -1):
        try:
            return step()
        except PermissionError:
            if not left:
                raise
            sleep(.025)


def _number(text: Optional[str], default: float) -> float:
    return float(text) if text and text.isascii() and text.isdigit() else default


class AlphaXiv:
    def __init__(self, home: Path, host: str = HOST):
        """`home` is a folder of this person, outside the project. `host` changes only in tests."""
        self.home, self.host, self.issuer, self.mcp = home, host, host + "/auth", host + "/mcp/v1"
        self.lock = RLock()                               # for what is kept in memory. Never held while we wait for alphaXiv.
        self.renewal = Lock()                             # held while the sign-in changes at alphaXiv
        self.waiting: dict[str, dict] = {}                # sign-ins that were started and did not come back yet
        self.library: list[dict] = []
        self.key = ""                                     # the sign-in that the library and what went wrong belong to
        self.left, self.leaving, self.closing = 0, False, False       # left: how often the person disconnected
        self.looked, self.trouble, self.message = "", "", ""      # when we last looked, what went wrong then, and what to say about the person's last click
        self.looking, self.getting = False, ""            # getting: the title of the paper that is on its way
        self.last, self.pause_until = -1e9, 0.0
        self.started, self.numbers = False, 0

    # ---------- what is saved ----------

    @property
    def _sign_in_file(self) -> Path:
        return self.home / "alphaxiv-sign-in.json"        # {"clients": {address: id}, "sign_in": {...}}

    @property
    def _shelves_file(self) -> Path:
        return self.home / "alphaxiv-shelves.json"        # {"chosen": [shelf], "looked": [shelf], "cut": [shelf], "seen": [paper]}. No titles.

    @contextmanager
    def _saved(self):
        """Two PaperViva programs can share these files. Held only while we read and write them, never while we wait for alphaXiv: a button must not wait for that."""
        try:
            with held(self.home / "alphaxiv-files.lock", 5):
                yield
        except TimeoutError:
            raise Trouble(OURS) from None

    @contextmanager
    def _renewing(self):
        """Renewing a sign-in twice at the same time would end it, also when two programs do it."""
        try:
            with self.renewal, held(self.home / "alphaxiv.lock", 2 * TIMEOUT):
                if self.closing:                          # see `finish`: nothing new may begin now
                    raise Trouble(OURS)
                yield
        except TimeoutError:
            raise Trouble(UNREACHABLE) from None

    @staticmethod
    def _load(file: Path, sure: bool = False) -> dict:
        """A damaged file counts as empty. The person can connect again, and PaperViva still starts.
        `sure`: before we act on it. A file that another program blocks is not empty, and we must not take it for "disconnected"."""
        try:
            data = json.loads(_patient(lambda: file.read_text(encoding="utf-8")))
        except (OSError, ValueError) as e:
            if sure and isinstance(e, PermissionError):
                raise
            return {}
        return data if isinstance(data, dict) else {}

    def _save(self, file: Path, data: dict):
        self.home.mkdir(parents=True, exist_ok=True)
        new = file.with_suffix(".new")
        with open(os.open(new, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8") as f:
            json.dump(data, f)
        try:
            _patient(lambda: os.replace(new, file))
        except PermissionError:                           # another program, such as a backup, holds the old file. It usually still lets us write into it.
            file.write_text(json.dumps(data), encoding="utf-8")
        finally:
            new.unlink(missing_ok=True)

    def _sign_in(self, sure: bool = False) -> Optional[dict]:
        s = self._load(self._sign_in_file, sure).get("sign_in")
        good = isinstance(s, dict) and all(isinstance(s.get(k), str) for k in ("key", "client", "access", "refresh")) and isinstance(s.get("until"), (int, float))
        return s if good else None

    def _keep(self, **what):
        self._save(self._sign_in_file, self._load(self._sign_in_file, sure=True) | what)

    def _keep_sign_in(self, s: Optional[dict]):
        self._keep(sign_in=s)

    def _clients(self) -> dict[str, str]:
        clients = self._load(self._sign_in_file).get("clients")
        return clients if isinstance(clients, dict) else {}

    def _shelves(self) -> dict[str, list[str]]:
        data = self._load(self._shelves_file)
        return {k: [x for x in data.get(k) or [] if isinstance(x, str)] if isinstance(data.get(k), list) else [] for k in ("chosen", "looked", "cut", "seen")}

    @property
    def connected(self) -> bool:
        return self._sign_in() is not None

    # ---------- sending ----------

    def _send(self, path: str, body: bytes, headers: dict, find: Optional[Callable] = None, limit: Optional[float] = None) -> tuple[int, dict]:
        """One POST. Returns the status and the JSON in the answer, {} if there is none. `find` picks the right message from a stream."""
        limit = limit or TIMEOUT
        end = monotonic() + limit
        request = Request(self.host + path, body, {"User-Agent": "python-client", "Accept": "application/json", **headers}, method="POST")
        try:
            try:
                answer = _open(request, timeout=limit)
            except HTTPError as e:                        # also every redirect, because we do not follow them
                answer = e
            with answer:
                if answer.status in (429, 503):
                    wait = _number(answer.headers.get("Retry-After") or answer.headers.get("X-Retry-After"), 120)
                    self.pause_until = monotonic() + min(max(wait, 30), 3600)
                    raise Trouble(BUSY)
                if answer.status >= 500:
                    self.pause_until = monotonic() + 120
                    raise Trouble(BROKEN)
                if find and answer.headers.get_content_type() == "text/event-stream":
                    return answer.status, self._from_stream(answer, end, find)
                data = b"".join(self._parts(answer, end))
                try:
                    found = json.loads(data)
                except ValueError:
                    found = {}
                return answer.status, found if isinstance(found, dict) else {}
        except Trouble:
            raise
        except URLError:                                  # no connection: nothing was sent
            raise Trouble(UNREACHABLE) from None
        except (OSError, HTTPException, ValueError):      # too slow, or broken off
            raise NoAnswer(UNREACHABLE) from None

    @staticmethod
    def _parts(answer, end: float):
        size = 0
        while part := answer.read1(65536):                # small signs of life must not keep us waiting for ever
            size += len(part)
            if size > LARGEST or monotonic() > end:
                raise Trouble(STRANGE) if size > LARGEST else NoAnswer(UNREACHABLE)
            yield part

    def _from_stream(self, answer, end: float, find: Callable) -> dict:
        """Server-sent events. Other messages may come before ours, and a line may start or end anywhere in what arrives."""
        rest, data = b"", []
        for part in self._parts(answer, end):
            *lines, rest = (rest + part).split(b"\n")
            for line in lines:
                line = line.removesuffix(b"\r")
                if line.startswith(b"data:"):
                    data.append(line[5:].removeprefix(b" "))
                elif not line:
                    message, data = b"\n".join(data), []
                    try:
                        found = json.loads(message) if message else None
                    except ValueError:
                        continue
                    if find(found):
                        return found
        return {}

    def _form(self, path: str, limit: Optional[float] = None, /, **fields) -> tuple[int, dict]:
        return self._send("/auth/oauth2/" + path, urlencode(fields).encode(), {"Content-Type": "application/x-www-form-urlencoded"}, limit=limit)

    def _withdraw(self, s: dict, limit: Optional[float] = None) -> bool:
        """Asks alphaXiv to end a sign-in. True: it confirmed."""
        try:
            return self._form("revoke", limit, token=s["refresh"] or s["access"], token_type_hint="refresh_token" if s["refresh"] else "access_token", client_id=s["client"])[0] == 200
        except Trouble:
            return False

    # ---------- signing in ----------

    def connect(self, address: str, back: str) -> str:
        """The address of alphaXiv's sign-in page. alphaXiv sends the person to `address`. `back` is the page they came from. It is a secret link, so it stays here."""
        client = self._clients().get(address)
        with self.lock:
            stuck = any(w["address"] == address for w in self.waiting.values())           # alphaXiv may not know our number any more. It would show an error there and never come back.
        if stuck or not isinstance(client, str):
            status, found = self._send("/auth/oauth2/register", json.dumps({
                "client_name": "PaperViva", "redirect_uris": [address], "token_endpoint_auth_method": "none", "application_type": "native",
                "grant_types": ["authorization_code", "refresh_token"], "response_types": ["code"]}).encode(), {"Content-Type": "application/json"})
            client = found.get("client_id")
            if status not in (200, 201) or not isinstance(client, str):
                raise Trouble("alphaXiv did not let PaperViva start the sign-in. Please try again later, or add the PDF instead.")
            with self._saved():
                self._keep(clients=self._clients() | {address: client})
        state, proof = secrets.token_urlsafe(32), secrets.token_urlsafe(48)
        with self.lock:
            self.waiting = {k: w for k, w in list(self.waiting.items())[1 - SIGN_INS:] if monotonic() < w["end"]}
            self.waiting[state] = {"proof": proof, "client": client, "address": address, "back": back, "end": monotonic() + SIGN_IN_TIME}
        return f"{self.issuer}/oauth2/authorize?" + urlencode({
            "response_type": "code", "client_id": client, "redirect_uri": address, "scope": SCOPE, "state": state, "resource": self.mcp, "prompt": "consent",
            "code_challenge": base64.urlsafe_b64encode(hashlib.sha256(proof.encode()).digest()).rstrip(b"=").decode(), "code_challenge_method": "S256"})

    def returned(self, sent: dict[str, str]) -> Optional[str]:
        """The person came back from alphaXiv. Returns the page to show them, or None if this sign-in was not started here or is too old."""
        with self.lock:
            w = self.waiting.pop(sent.get("state", ""), None)                             # first, so that the same address never works twice
        if not w or monotonic() > w["end"]:
            return None
        try:
            if sent.get("iss") != self.issuer:
                raise Trouble("This answer did not come from alphaXiv, so we did not use it. Please connect again.")
            if "code" not in sent:
                raise Trouble("You did not allow the connection, so nothing was connected." if sent.get("error") == "access_denied" else "alphaXiv could not finish the sign-in. Please try again.")
            end = monotonic() + LEAVES + 1
            while self.leaving and monotonic() < end:     # the last sign-in is still being withdrawn. If that comes late, it can end the new one too.
                sleep(.05)
            with self._renewing():
                if old := self._sign_in():                # two sign-in pages were open. Before the new one: withdrawing an old one later could end both.
                    self._withdraw(old, LEAVES)
                    with self._saved():
                        self._keep_sign_in(None)
                status, found = self._form("token", grant_type="authorization_code", code=sent["code"], redirect_uri=w["address"], client_id=w["client"], code_verifier=w["proof"], resource=self.mcp)
                if status != 200:
                    raise Trouble("alphaXiv could not finish the sign-in. Please try again.")
                s = self._from_answer(found, {"key": secrets.token_urlsafe(12), "client": w["client"], "refresh": ""})
                try:
                    with self._saved():
                        self._keep_sign_in(s)
                except (OSError, Trouble):
                    self._withdraw(s, LEAVES)
                    raise Trouble("We could not save the sign-in on this computer. Please connect again.") from None
            with self.lock:
                self.library, self.looked, self.trouble, self.message, self.last, self.pause_until, self.key = [], "", "", "", -1e9, 0.0, s["key"]
            self.look()
        except Trouble as e:
            self.message = str(e)
        except OSError as e:
            print(f"error while signing in to alphaXiv: {type(e).__name__}", file=sys.stderr)
            self.message = OURS
        return w["back"]

    @staticmethod
    def _from_answer(found: dict, before: dict) -> dict:
        access, refresh, lasts = found.get("access_token"), found.get("refresh_token") or before["refresh"], found.get("expires_in")
        if not all(isinstance(t, str) and re.fullmatch(r"[!-~]*", t) for t in (access, refresh)) or not access or str(found.get("token_type", "bearer")).lower() != "bearer":
            raise Trouble(STRANGE)                        # such a token could break a header, and Python would then print it
        return before | {"access": access, "refresh": refresh, "until": time() + (lasts if isinstance(lasts, (int, float)) and lasts > 0 else 3600)}

    def _token(self, refused: str = "") -> tuple[str, str]:
        """The key of this sign-in and a token that should work. `refused`: a token that alphaXiv did not take."""
        with self._renewing():
            with self._saved():
                s = self._sign_in(sure=True)              # always from the file: another PaperViva may have renewed or deleted it
            if not s:
                raise SignedOut(ENDED)
            if s["access"] != refused and time() < s["until"] - 60:
                return s["key"], s["access"]
            try:
                status, found = self._form("token", grant_type="refresh_token", refresh_token=s["refresh"], client_id=s["client"], resource=self.mcp) if s["refresh"] else (400, {"error": "none"})
            except NoAnswer:                              # if alphaXiv did renew it, ours is worth nothing now
                raise Trouble(UNSURE) from None
            if status != 200:
                if status in (400, 401) and found.get("error") not in (None, "temporarily_unavailable", "server_error"):
                    with self._saved():
                        if self._still(s):
                            clients = self._clients()
                            if found["error"] == "invalid_client":                       # alphaXiv does not know us any more, so the next sign-in needs a new number
                                clients = {a: c for a, c in clients.items() if c != s["client"]}
                            self._save(self._sign_in_file, {"clients": clients, "sign_in": None})     # what was already seen stays, for the next sign-in
                    raise SignedOut(ENDED)
                raise Trouble(BROKEN)
            s = self._from_answer(found, s)
            for left in range(9, -1, -1):
                try:
                    with self._saved():
                        if still := self._still(s):
                            self._keep_sign_in(s)         # before we use it: the old one is worth nothing now
                    break
                except (PermissionError, Trouble):        # another program blocks the file, and nobody else has the new one. We wait outside of `_saved`, so that the buttons still work.
                    if not left:
                        raise
                    sleep(.3)
            if not still:                                 # the person disconnected while we were asking
                self._withdraw(s)
                raise SignedOut(ENDED)
            return s["key"], s["access"]

    def _still(self, s: dict) -> bool:
        now = self._sign_in(sure=True)
        return now is not None and now["key"] == s["key"]

    def disconnect(self):
        """The sign-in is gone here at once, however slow alphaXiv is. Withdrawing it there goes on in the background."""
        try:
            with self._saved():
                s = self._sign_in(sure=True)
                self._keep_sign_in(None)
                self.left += 1
                try:
                    _patient(lambda: self._shelves_file.unlink(missing_ok=True))
                except OSError:                           # another program holds it. That must not stop the rest.
                    try:
                        self._save(self._shelves_file, {})
                    except OSError:
                        pass
        except (OSError, Trouble):
            raise Trouble("Something went wrong on our side, so you are still connected. Please press “Disconnect” again.") from None
        with self.lock:
            self.library, self.looked, self.trouble = [], "", ""
        if s:
            self.leaving, self.message = True, LEAVING
            Thread(target=self._leave, args=(s,), daemon=True).start()

    def _leave(self, s: dict):
        try:
            done = self._withdraw(s, LEAVES)
            if self.message == LEAVING or not done and not self.connected:
                self.message = LEFT if done else NOT_LEFT
        finally:
            self.leaving = False

    def finish(self, wait: float = 10):
        """Before PaperViva ends. A renewal that is under way must still be saved, or the sign-in would be lost."""
        self.closing, end, said = True, monotonic() + wait, False
        while (self.renewal.locked() or self.leaving) and monotonic() < end:
            try:
                if not said:
                    said = True
                    print("Finishing the exchange with alphaXiv. This can take a few seconds…", flush=True)
                sleep(.05)
            except KeyboardInterrupt:                     # Ctrl+C again. A few seconds more save the person a new sign-in.
                pass

    # ---------- the two things we ask for ----------

    def _ask(self, tool: str, paper: str = "") -> tuple[str, dict]:
        """The key of the sign-in that was used, and the answer. Nothing else can be asked for, whatever a page or a mistake of ours sends."""
        if tool == "list_library" and not paper:
            sent = {"include_papers": True}
        elif tool == "get_paper_content" and ID.fullmatch(paper) and any(p["id"] == paper for shelf in self.library for p in shelf["papers"]):
            sent = {"url": f"https://www.alphaxiv.org/abs/{paper}", "fullText": True}     # without fullText an AI model's report comes back
        else:
            raise ValueError("not one of the two allowed requests")
        key, token = self._token()
        for last in (False, True):
            if not self.started:
                status, _ = self._message(token, "initialize", {"protocolVersion": PROTOCOL, "capabilities": {}, "clientInfo": {"name": "PaperViva", "version": "1"}})
                if status == 200:
                    self._message(token, "notifications/initialized")
                    self.started = True
            if self.started:
                status, found = self._message(token, "tools/call", {"name": tool, "arguments": sent})
            if status != 401 or last:
                break
            key, token = self._token(refused=token)
        if status in (401, 403):
            raise Trouble("alphaXiv did not accept our request. Please try again later. If it stays like this, disconnect and connect again.")
        result = found.get("result") if status == 200 and self.started else None
        if not isinstance(result, dict):
            self.started = False
            raise Trouble(STRANGE)
        return key, result

    def _message(self, token: str, method: str, params: Optional[dict] = None) -> tuple[int, dict]:
        body = {"jsonrpc": "2.0", "method": method} | ({} if params is None else {"params": params})
        if params is not None:
            with self.lock:
                self.numbers += 1
                body["id"] = self.numbers
        ours = lambda m: isinstance(m, dict) and "method" not in m and m.get("id") == body.get("id") and ("result" in m or "error" in m)
        headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
        return self._send("/mcp/v1", json.dumps(body).encode(), headers | ({} if method == "initialize" else {"MCP-Protocol-Version": PROTOCOL}), ours)

    @staticmethod
    def _text(result: dict) -> str:
        parts = result.get("content")
        if result.get("isError") or not isinstance(parts, list):
            return ""
        return "\n\n".join(p["text"] for p in parts if isinstance(p, dict) and p.get("type") == "text" and isinstance(p.get("text"), str))

    def _list(self) -> tuple[str, list[dict]]:
        key, result = self._ask("list_library")
        try:
            data = result.get("structuredContent")
            folders = (data if isinstance(data, dict) and "folders" in data else json.loads(self._text(result)))["folders"]
            shelves = []
            for f in folders:
                papers = {p["universal_paper_id"]: {"id": p["universal_paper_id"], "title": " ".join(str(p.get("title") or "").split())[:300] or "a paper without a title", "private": p.get("type") == "private"}
                          for p in f.get("papers") or [] if isinstance(p.get("universal_paper_id"), str) and ID.fullmatch(p["universal_paper_id"])}
                shelves.append({"id": str(f["folder_id"]), "name": str(f["name"])[:100], "private": f.get("type") == "private-papers", "cut": f.get("papers_truncated") is True, "papers": list(papers.values())})
        except (ValueError, KeyError, TypeError, AttributeError):
            raise Trouble(STRANGE) from None              # and nothing counts as seen
        return key, shelves

    # ---------- looking and fetching, in the background ----------

    def look(self, pressed: bool = False):
        """Starts a look, unless one is running or the last one is too fresh."""
        with self.lock:
            if self.looking or self.closing or not self.connected:
                return
            if monotonic() < self.pause_until:
                self.trouble = BUSY
                return
            if monotonic() - self.last < (PRESSED if pressed else AGAIN):
                return
            self.looking, self.last = True, monotonic()
        Thread(target=self._look, args=(self.left,), daemon=True).start()

    def _look(self, left: int):
        other = False
        try:
            key, library = self._list()
            with self._saved():
                mine = self._sign_in(sure=True)
                if not mine or mine["key"] != key:        # disconnected, or somebody else signed in, while we were asking
                    other = mine is not None
                    return
                kept = self._shelves()
                new = self._sorted_out(library, kept)
                if new != kept:
                    self._save(self._shelves_file, new)
                with self.lock:
                    self.library, self.looked, self.trouble, self.key = library, datetime.now().strftime("%H:%M"), "", key
        except Trouble as e:
            with self.lock:
                if left == self.left:                     # otherwise the page already says that they disconnected
                    self.trouble = str(e)
                    if isinstance(e, SignedOut):
                        self.library, self.looked, self.message = [], "", ""
                else:
                    other = True                          # they may have connected again, and that sign-in waits for its first look
        except Exception as e:                            # only the kind: the text could hold a title
            print(f"error while looking at alphaXiv: {type(e).__name__}", file=sys.stderr)
            self.trouble = OURS
        finally:
            self.looking = False
            if other:
                self.last = -1e9
                self.look()

    def _sorted_out(self, library: list[dict], kept: dict) -> dict:
        """Which papers are not news. On a shelf that we see for the first time: all of them. alphaXiv lists the newest first and stops after 50,
        so on such a long shelf an old paper moves into the list when another one is deleted. It then stands below one that we know."""
        chosen, seen = self._chosen(library, kept), {*kept["seen"]}
        cut = {*kept["cut"], *(s["id"] for s in library if s["cut"])}
        for s in library:
            ids = [p["id"] for p in s["papers"]]
            if s["id"] in chosen and s["id"] not in kept["looked"]:
                seen |= {*ids}
            elif s["id"] in cut and s["id"] in kept["looked"]:
                known = [i for i, id in enumerate(ids) if id in kept["seen"]]
                seen |= {*ids[known[-1] + 1:]} if known else set()
        return kept | {"looked": kept["looked"] + [id for id in chosen if id not in kept["looked"]], "cut": sorted(cut), "seen": sorted(seen)}

    @staticmethod
    def _chosen(library: list[dict], kept: dict) -> list[str]:
        """The shelves the person picked. At first, and if those are gone: their private papers."""
        return [s["id"] for s in library if s["id"] in kept["chosen"]] or [s["id"] for s in library if s["private"]]

    def choose_shelves(self, ids: list[str]):
        with self.lock:
            known = [s["id"] for s in self.library]
        if not ids or not set(ids) <= set(known):
            raise Refused("Please pick at least one shelf.")
        with self._saved():
            self._save(self._shelves_file, self._shelves() | {"chosen": ids})
        with self.lock:
            self.last = -1e9                              # look at once: a shelf that was added must be seen for the first time
        self.look()

    def not_this(self, id: str):
        with self._saved():
            kept = self._shelves()
            if ID.fullmatch(id) and id not in kept["seen"]:
                self._save(self._shelves_file, kept | {"seen": sorted({*kept["seen"], id})})

    def prepare(self, id: str, take: Callable[[bytes, str, str], None]):
        """Fetches the text. `take` gets it with the title and the id, and may refuse it."""
        with self.lock:
            paper = next((p for s in self.library for p in s["papers"] if p["id"] == id), None)
            if not paper:
                raise Refused("This paper is not in the list any more. Please look again.")
            if self.getting:
                raise Refused("Another paper is on its way from alphaXiv. Please wait a moment.")
            self.getting = paper["title"]
        Thread(target=self._prepare, args=(paper, take, self.left), daemon=True).start()

    def _prepare(self, paper: dict, take: Callable, left: int):
        said = ""
        try:
            text = self._text(self._ask("get_paper_content", paper["id"])[1])
            if not text.strip():
                raise Trouble(NO_TEXT)
            if left == self.left:                         # after "Disconnect" nothing more arrives, and the page keeps saying how that went
                take(text.encode("utf-8", "replace"), paper["title"], paper["id"])
        except (Trouble, Refused) as e:
            said = str(e)
        except Exception as e:
            print(f"error while getting a paper from alphaXiv: {type(e).__name__}", file=sys.stderr)
            said = OURS
        finally:
            if said and left == self.left:
                self.message = said
            self.getting = ""

    def keep_looking(self, stop: Optional[Event] = None):
        """Looks now and then for as long as PaperViva runs."""
        stop = stop or Event()

        def run():
            while True:
                self.look()
                if stop.wait(EVERY):
                    return
        Thread(target=run, daemon=True).start()

    # ---------- for the page ----------

    def view(self, here: dict[str, dict]) -> dict:
        """`here`: papers from alphaXiv that are on this computer, by id (Adding.from_alphaxiv)."""
        s = self._sign_in()
        if s and s["key"] != self.key:                    # we were just started, or somebody signed in from another window
            with self.lock:
                self.library, self.looked, self.trouble, self.message, self.last, self.key = [], "", "", "", -1e9, s["key"]
            self.look()
        with self.lock:
            library, looked, message, looking, getting = self.library, self.looked, self.message or self.trouble, self.looking, self.getting
        if not s:
            return {"connected": False, "message": message, "looking": self.leaving or looking or bool(getting), "getting": "", "new": [], "papers": [], "shelves": [], "looked": "", "elsewhere": 0}
        kept = self._shelves()
        chosen, papers = self._chosen(library, kept), {}
        for shelf in library:
            if shelf["id"] in chosen:
                for p in shelf["papers"]:
                    papers.setdefault(p["id"], p | {"here": here.get(p["id"]), "new": shelf["id"] in kept["looked"] and p["id"] not in kept["seen"] and p["id"] not in here})
        others = {p["id"] for s in library for p in s["papers"] if p["private"]} - set(papers)
        return {"connected": True, "message": message, "looking": looking, "getting": getting, "looked": looked, "elsewhere": len(others),
                "new": [p for p in papers.values() if p["new"]], "papers": list(papers.values()),
                "shelves": [{"id": s["id"], "name": s["name"], "chosen": s["id"] in chosen, "cut": s["cut"]} for s in library]}
