"""Adding a paper from the page: choose a PDF or a paper on alphaXiv, agree, watch it being read (docs/author_tool_plan.md, stages 1 and 4b).

    choose    opens the PDF, or the text that alphaXiv sent, on this computer. Nothing is sent, and nothing is saved.
    read      after a yes: saves it in papers/<name> and starts the reader in the background
    view      what the page shows now. The page asks again every few seconds.

One paper is read at a time. Finished steps are saved by the reader, so trying again goes on from there and pays for nothing twice.
"""
from __future__ import annotations

import json
import re
import secrets
import sys
from pathlib import Path
from threading import Lock, Thread
from time import monotonic
from typing import Callable, Optional

from .document import CannotRead, Document, read_pdf, read_text
from .llm import LimitReached, Model, NoUsableReply, Unavailable
from .reader import NotSuitable, Protected, read_paper
from .session import Refused

PDF, TEXT, REFUSED, ORIGIN = "paper.pdf", "alphaxiv.txt", "not-suitable.txt", "alphaxiv.json"      # ORIGIN: which paper on alphaXiv this is
OPENS = {PDF: read_pdf, TEXT: read_text}
STAGES = ["Checking what kind of paper it is", "Finding its claims, evidence and decisions, and how they connect",
          "Looking for reasons, and for other ways it could have been done", "Checking every statement a second time"]
STAGE = {"1": 0, "2": 1, "3": 1, "4": 2, "5": 2, "6": 3, "7": 3, "8": 3, "9": 3}         # first figure of a reader step
RESERVED = re.compile(r"(?i)(?:con|prn|aux|nul|com\d|lpt\d)")                             # Windows cannot make folders with these names


def folder_name(file_name: str) -> str:
    """A safe folder name. Letters of every language stay."""
    stem = re.sub(r"(?i)\.pdf$", "", re.split(r"[\\/]", file_name)[-1])
    name = re.sub(r"[^\w-]+", " ", stem).strip(" -_")[:60].strip(" -_")
    return f"paper {name}".strip() if not name or RESERVED.fullmatch(name) else name


def _runs(text: str, size: int = 8) -> set[int]:
    """Every run of 8 words. Two copies of one paper share nearly all of them, two different papers almost none (experiments/alphaxiv_test)."""
    words = re.findall(r"[^\W_]+", text.lower())
    return {hash(tuple(words[i:i + size])) for i in range(len(words) - size + 1)}


class Adding:
    def __init__(self, papers: Path, runs: Path, model: Callable[[Path], Model]):
        """`model` makes the model that reads papers, with its log in the folder it is given."""
        self.papers, self.runs, self.model, self.lock = papers, runs, model, Lock()
        self._clear()

    def _clear(self):
        self.step = "none"                                # none, chosen, reading, unsure, failed, refused, done
        self.document: Optional[Document] = None
        self.content, self.kind, self.origin, self.like = b"", PDF, "", None
        self.file_name, self.folder, self.message = "", None, ""
        self.ticket = secrets.token_urlsafe(8)            # a yes on the page counts only for the paper it was shown with
        self.stage, self.began = 0, 0.0

    # ---------- the papers on this computer ----------

    def folders(self) -> dict[str, Path]:
        return {p.name: p for p in sorted(self.papers.iterdir()) if p.is_dir()} if self.papers.is_dir() else {}

    def known(self) -> list[dict]:
        """Papers that were read, and papers whose reading stopped half way."""
        found = []
        for name, folder in self.folders().items():
            if (folder / "graph.json").exists():
                try:
                    title = str(json.loads((folder / "graph.json").read_text(encoding="utf-8"))["title"])
                except (OSError, ValueError, KeyError, TypeError):
                    continue
                found.append({"name": name, "title": title, "ready": True})
            elif self._kept(folder) and not (folder / REFUSED).exists() and not (self.step == "reading" and folder == self.folder):
                found.append({"name": name, "title": name, "ready": False})
        return found

    @staticmethod
    def _kept(folder: Path) -> Optional[Path]:
        return next((folder / name for name in OPENS if (folder / name).exists()), None)

    def from_alphaxiv(self) -> dict[str, dict]:
        """For each paper on alphaXiv that is here: its folder, and whether it was read, is being read, stopped half way or was refused."""
        found = {}
        for name, folder in self.folders().items():
            for id in self._ids(folder):
                found[id] = {"name": name, "ready": (folder / "graph.json").exists(), "refused": (folder / REFUSED).exists(), "reading": self.step == "reading" and folder == self.folder}
        return found

    def _alike(self, text: str) -> Optional[dict]:
        """A paper that is here and shares most of this text: probably another copy or version of it."""
        mine, best = _runs(text), None
        for name, folder in self.folders().items():
            if mine and (folder / "graph.json").exists() and (folder / "manuscript.txt").exists():
                share = len(mine & _runs((folder / "manuscript.txt").read_text(encoding="utf-8"))) / len(mine)
                if share >= .5 and (not best or share > best["share"]):
                    best = {"name": name, "share": share}
        return best

    def _same(self, content: bytes, text: str) -> Optional[Path]:
        words = text.split()                              # spacing can differ between versions of PaperViva
        for folder in self.folders().values():
            kept, read = self._kept(folder), folder / "manuscript.txt"
            if kept and kept.read_bytes() == content or read.exists() and read.read_text(encoding="utf-8").split() == words:
                return folder
        return None

    # ---------- what the page can do ----------

    def _idle(self):
        if self.step == "reading":
            raise Refused("Another paper is being read. Please wait until it is done.")

    def free(self) -> str:
        """Before a text is fetched, which takes a moment. When it arrives, it must not take the place of a paper that waits for a yes: a click meant for that one could send this one. Returns the ticket for `choose_text`."""
        with self.lock:
            self._idle()
            if self.step in ("chosen", "unsure", "failed"):
                raise Refused(f"“{self.file_name}” still waits for your answer at the top of this page. Please answer that first.")
            return self.ticket

    def choose(self, pdf: bytes, file_name: str):
        with self.lock:
            self._idle()
            self._take(pdf, PDF, file_name, None)

    def choose_text(self, text: bytes, title: str, id: str, ticket: str):
        """A paper on alphaXiv. Its text takes a moment to arrive: `ticket` is from before that."""
        with self.lock:
            self._idle()
            if ticket != self.ticket:
                raise Refused(f"You chose another paper in the meantime, so we left “{title}” for now.")
            self._take(text, TEXT, title, None, id)

    def go_on(self, name: str):
        """A paper whose reading stopped, for example because PaperViva was closed."""
        with self.lock:
            self._idle()
            folder = self.folders().get(name)
            kept = folder and self._kept(folder)
            if not kept or (folder / "graph.json").exists():
                raise Refused("This paper is not waiting to be read.")
            self._take(kept.read_bytes(), kept.name, name, folder)

    def _take(self, content: bytes, kind: str, file_name: str, folder: Optional[Path], origin: str = ""):
        self._clear()
        try:
            document = OPENS[kind](content)
        except CannotRead as e:
            raise Refused(str(e)) from None
        folder = folder or self._same(content, document.text)
        if folder and (folder / "graph.json").exists():
            if origin:
                self._link(folder, origin, file_name)     # so that it is not offered again
            raise Refused(f"This paper was already read. It is in the list as “{folder.name}”.")
        self.document, self.content, self.kind, self.origin, self.like = document, content, kind, origin, self._alike(document.text)
        self.file_name, self.folder, self.step = file_name, folder, "chosen"

    def forget(self):
        with self.lock:
            self._idle()
            self._clear()

    def read(self, ticket: str, anyway: bool = False) -> Path:
        """Only after the person agreed. `anyway`: also if we are not sure that we support this kind of paper."""
        with self.lock:
            self._idle()
            if not self.document or self.step not in ("chosen", "unsure", "failed"):
                raise Refused("Please choose a paper first.")
            if ticket != self.ticket:
                raise Refused("The paper on this page has changed, so nothing was sent. Please look again.")
            if anyway and self.step == "chosen":
                raise Refused("Please let us check the paper first.")
            folder = self.folder or self._new_folder()
            folder.mkdir(parents=True, exist_ok=True)
            if not self._kept(folder):
                (folder / self.kind).write_bytes(self.content)
            if self.origin:
                self._link(folder, self.origin, self.file_name)
            (folder / REFUSED).unlink(missing_ok=True)
            self.folder, self.step, self.message, self.stage, self.began = folder, "reading", "", 0, monotonic()
            Thread(target=self._run, args=(self.document, folder, anyway), daemon=True).start()
            return folder

    @staticmethod
    def _ids(folder: Path) -> list[str]:
        try:
            return [str(id) for id in json.loads((folder / ORIGIN).read_text(encoding="utf-8"))["ids"]]
        except (OSError, ValueError, KeyError, TypeError):
            return []

    def _link(self, folder: Path, id: str, title: str):
        """The same paper can stand on alphaXiv more than once, for example when somebody uploads a file again."""
        ids = [*(x for x in self._ids(folder) if x != id), id]
        (folder / ORIGIN).write_text(json.dumps({"ids": ids, "title": title}, ensure_ascii=False), encoding="utf-8")

    def _new_folder(self) -> Path:
        name, n = folder_name(self.file_name if self.kind == PDF else re.sub(r"[\\/]", " ", self.file_name)), 1      # a title may hold a slash
        taken = {p.name.lower() for d in (self.papers, self.runs) if d.is_dir() for p in d.iterdir()}
        while (found := name if n == 1 else f"{name}-{n}").lower() in taken:
            n += 1
        return self.papers / found

    def _begin(self, step: str):
        self.stage = max(self.stage, STAGE.get(step[:1], 0))

    def _run(self, document: Document, folder: Path, anyway: bool):
        doubts = []
        try:
            read_paper(document, self.model(folder), folder, log=lambda line: print(line, flush=True), unsure=lambda why: doubts.append(why) or anyway, begin=self._begin)
            step, message = "done", ""
        except NotSuitable as e:
            step, message = ("unsure", doubts[0]) if doubts and not anyway else ("refused", str(e))
            if step == "refused":
                (folder / REFUSED).write_text(message, encoding="utf-8")
        except LimitReached:
            step, message = "failed", "The spending limit for reading this paper is reached. Stop PaperViva and start it again with a higher limit, for example: --read-stop 1. What was read so far is saved."
        except Unavailable as e:
            print(f"the AI service cannot be used: {e}", file=sys.stderr, flush=True)
            step, message = "failed", "PaperViva has no key for the AI service. Put OPENROUTER_API_KEY into the file .env, then try again." if "OPENROUTER_API_KEY" in str(e) \
                else "We cannot use the AI service right now. What was read so far is saved. Please wait a few minutes, then try again."
        except NoUsableReply as e:
            print(f"the reading stopped: {e}", file=sys.stderr, flush=True)
            step, message = "failed", "The AI model gave no reply that we could use. What was read so far is saved. Please try again."
        except Protected as e:
            step, message = "refused", str(e)
        except Exception as e:
            print(f"the reading stopped: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            step, message = "failed", "Something went wrong on our side. What was read so far is saved. Please try again."
        with self.lock:
            self.step, self.message = step, message

    def view(self) -> dict:
        with self.lock:
            d = {"step": self.step, "message": self.message}
            if self.document:
                d |= {"ticket": self.ticket, "file": self.file_name, "from": "pdf" if self.kind == PDF else "alphaxiv", "id": self.origin, "sent": bool(self.folder and (self.folder / "ai-calls.jsonl").exists()), "like": self.like, "pages": len(self.document.pages) if self.document.paged else None, "words": self.document.words, "opening": self.document.paragraph(0)[:200]}
            if self.step == "reading":
                d |= {"stages": STAGES, "stage": self.stage, "seconds": round(monotonic() - self.began)}
            if self.step == "done":
                made = json.loads((self.folder / "reading.json").read_text(encoding="utf-8"))
                d |= {"name": self.folder.name, "statements": made["statements"], "topics": made["topics"], "cost": made["cost"]}
            return d
