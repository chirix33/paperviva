"""A stand-in for alphaXiv on this computer. It is as strict as the software alphaXiv uses for its sign-in, so that our mistakes show here."""
import base64
import hashlib
import json
import secrets
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock, Thread
from urllib.parse import parse_qs, parse_qsl, urlencode, urlsplit

TOOLS = ("list_library", "get_paper_content")


class FakeAlphaXiv:
    def __init__(self):
        self.clients, self.codes, self.access, self.refresh, self.used = {}, {}, set(), {}, set()
        self.shelves = [{"folder_id": "f1", "name": "Private Papers", "type": "private-papers", "papers": []}, {"folder_id": "f2", "name": "My publications", "type": "default-publications", "papers": []}]
        self.texts, self.calls, self.lock = {}, [], Lock()
        self.fail, self.lasts, self.hold = {}, 3600, None         # fail: path or tool -> a function that answers instead
        self.late = {}                                           # path -> an event: we do what was asked at once, but answer only after it
        self.stream = "sse"
        fake = self

        class Answers(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_):
                pass

            def do_GET(self):
                fake.page(self)

            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                fake.answer(self, self.path, body)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Answers)
        self.host = f"http://127.0.0.1:{self.server.server_port}"
        Thread(target=self.server.serve_forever, args=(.02,), daemon=True).start()

    def close(self):
        for waits in (self.hold, *self.late.values()):
            if waits:
                waits.set()
        self.server.shutdown()
        self.server.server_close()

    def upload(self, id, title, text="", shelf=0, private=True):
        self.shelves[shelf]["papers"].insert(0, {"universal_paper_id": id, "title": title, "type": "private" if private else "public", "publication_date": "2026-12-24"})
        self.texts[id] = text

    @staticmethod
    def send(to, status, body=b"", kind="application/json", **headers):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        to.send_response(status)
        for k, v in {"Content-Type": kind, "Content-Length": str(len(data)), **{k.replace("_", "-"): v for k, v in headers.items()}}.items():
            to.send_header(k, v)
        to.end_headers()
        to.wfile.write(data)

    # ---------- the pages a person sees ----------

    def page(self, to):
        at, q = urlsplit(to.path), dict(parse_qsl(urlsplit(to.path).query))
        c = self.clients.get(q.get("client_id"))
        if at.path not in ("/auth/oauth2/authorize", "/allow", "/deny") or not c or q["redirect_uri"] not in c["redirect_uris"]:
            return self.send(to, 400, b"alphaXiv shows its own error page here", "text/plain")
        assert q["code_challenge_method"] == "S256" and q["resource"] == self.host + "/mcp/v1" and "offline_access" in q["scope"].split()
        if at.path == "/auth/oauth2/authorize":
            links = "".join(f'<p><a href="/{x}?{at.query.replace("&", "&amp;")}">{x.title()}</a></p>' for x in ("allow", "deny"))
            return self.send(to, 200, f"<!doctype html><title>alphaXiv (stand-in)</title><h1>{c['client_name']} would like access</h1>{links}".encode(), "text/html")
        to_send = {"state": q["state"], "iss": self.host + "/auth"}
        if at.path == "/allow":
            code = secrets.token_urlsafe(8)
            self.codes[code] = q
            to_send["code"] = code
        else:
            to_send["error"] = "access_denied"
        self.send(to, 302, Location=q["redirect_uri"] + "?" + urlencode(to_send))

    # ---------- the programs' side ----------

    def answer(self, to, path, body):
        if path in self.fail:
            return self.fail[path](to)
        if path == "/mcp/v1":
            return self.mcp(to, json.loads(body))
        assert "Authorization" not in to.headers
        if path == "/auth/oauth2/register":
            d = json.loads(body)
            if d["application_type"] != "native" or d["token_endpoint_auth_method"] != "none":
                return self.send(to, 400, {"error": "invalid_redirect_uri"})
            id = secrets.token_urlsafe(8)
            self.clients[id] = d
            return self.send(to, 201, {"client_id": id, **d})
        assert to.headers["Content-Type"] == "application/x-www-form-urlencoded"
        d = {k: v[0] for k, v in parse_qs(body.decode()).items()}
        answer = self.sign_in(path, d)
        if path in self.late:
            self.late[path].wait(10)
        self.send(to, *answer)

    def sign_in(self, path, d):
        with self.lock:
            if d["client_id"] not in self.clients:
                return 400, {"error": "invalid_client"}
            if d.get("token", d.get("refresh_token")) in self.used:           # looks like theft: everything ends
                self.refresh.clear()
            if path == "/auth/oauth2/revoke":
                self.refresh.pop(d["token"], None)
                return 200, None
            assert d["resource"] == self.host + "/mcp/v1"
            if d["grant_type"] == "authorization_code":
                q = self.codes.pop(d["code"], None)
                proof = base64.urlsafe_b64encode(hashlib.sha256(d["code_verifier"].encode()).digest()).rstrip(b"=").decode()
                if not q or q["code_challenge"] != proof or q["redirect_uri"] != d["redirect_uri"] or q["client_id"] != d["client_id"]:
                    return 400, {"error": "invalid_grant"}
            else:
                if self.refresh.pop(d["refresh_token"], None) != d["client_id"]:
                    return 400, {"error": "invalid_grant"}
                self.used.add(d["refresh_token"])
            access, refresh = "secret-access-" + secrets.token_hex(8), "secret-refresh-" + secrets.token_hex(8)
            self.access.add(access)
            self.refresh[refresh] = d["client_id"]
            return 200, {"access_token": access, "refresh_token": refresh, "expires_in": self.lasts, "token_type": "Bearer"}

    def mcp(self, to, m):
        assert "text/event-stream" in to.headers["Accept"] and "application/json" in to.headers["Accept"]
        if to.headers["Authorization"].removeprefix("Bearer ") not in self.access:
            return self.send(to, 401, {"error": "invalid_token"}, WWW_Authenticate='Bearer realm="mcp", scope="email profile"')
        if m["method"] == "notifications/initialized":
            return self.send(to, 202)
        if m["method"] == "initialize":
            return self.reply(to, m, {"protocolVersion": "2025-11-25", "capabilities": {}, "serverInfo": {"name": "alphaxiv", "version": "1"}})
        assert m["method"] == "tools/call" and to.headers["MCP-Protocol-Version"] == "2025-11-25"
        tool, sent = m["params"]["name"], m["params"]["arguments"]
        self.calls.append((tool, sent))
        if self.hold:
            self.hold.wait(10)
        if tool in self.fail:
            return self.fail[tool](to)
        assert tool in TOOLS
        if tool == "list_library":
            assert sent == {"include_papers": True}
            text = json.dumps({"folders": [f | {"parent_id": None, "sharing_status": "private", "paper_count": len(f["papers"]), "papers": f["papers"][:50], "papers_truncated": len(f["papers"]) > 50} for f in self.shelves]}, ensure_ascii=False)
        else:
            assert sent["fullText"] is True
            text = self.texts.get(sent["url"].removeprefix("https://www.alphaxiv.org/abs/")) or "No text was found for this paper."
        self.reply(to, m, {"content": [{"type": "text", "text": text}]})

    def reply(self, to, m, result):
        ours = json.dumps({"jsonrpc": "2.0", "id": m["id"], "result": result}, ensure_ascii=False).encode()
        if self.stream == "json":
            return self.send(to, 200, ours)
        noise = json.dumps({"jsonrpc": "2.0", "id": m["id"], "method": "ping"}).encode()             # the server's own message, with the same number
        self.send(to, 200, b"id: 1\ndata: \n\n: keepalive\n\nevent: message\ndata: " + noise + b"\n\nevent: message\r\ndata: " + ours + b"\r\n\r\n", "text/event-stream; charset=utf-8")
