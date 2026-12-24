"""Adding a paper from the page: choose a PDF, agree, watch it being read (docs/author_tool_plan.md, stage 1).

    choose    opens the PDF on this computer. Nothing is sent, and nothing is saved.
    read      after a yes: saves the PDF in papers/<name> and starts the reader in the background
    view      what the page shows now. The page asks again every few seconds.

One paper is read at a time. Finished steps are saved by the reader, so trying again goes on from there and pays for nothing twice.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from threading import Lock, Thread
from time import monotonic
from typing import Callable, Optional

from .document import CannotRead, Document, read_pdf
from .llm import LimitReached, Model, NoUsableReply, Unavailable
from .reader import NotSuitable, Protected, read_paper
from .session import Refused

PDF, REFUSED = "paper.pdf", "not-suitable.txt"
STAGES = ["Checking what kind of paper it is", "Finding its claims, evidence and decisions, and how they connect",
          "Looking for reasons, and for other ways it could have been done", "Checking every statement a second time"]
STAGE = {"1": 0, "2": 1, "3": 1, "4": 2, "5": 2, "6": 3, "7": 3, "8": 3, "9": 3}         # first figure of a reader step
RESERVED = re.compile(r"(?i)(?:con|prn|aux|nul|com\d|lpt\d)")                             # Windows cannot make folders with these names


def folder_name(file_name: str) -> str:
    """A safe folder name. Letters of every language stay."""
    stem = re.sub(r"(?i)\.pdf$", "", re.split(r"[\\/]", file_name)[-1])
    name = re.sub(r"[^\w-]+", " ", stem).strip(" -_")[:60].strip(" -_")
    return f"paper {name}".strip() if not name or RESERVED.fullmatch(name) else name


class Adding:
    def __init__(self, papers: Path, runs: Path, model: Callable[[Path], Model]):
        """`model` makes the model that reads papers, with its log in the folder it is given."""
        self.papers, self.runs, self.model, self.lock = papers, runs, model, Lock()
        self._clear()

    def _clear(self):
        self.step = "none"                                # none, chosen, reading, unsure, failed, refused, done
        self.document: Optional[Document] = None
        self.pdf, self.file_name, self.folder, self.message = b"", "", None, ""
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
            elif (folder / PDF).exists() and not (folder / REFUSED).exists() and not (self.step == "reading" and folder == self.folder):
                found.append({"name": name, "title": name, "ready": False})
        return found

    def _same(self, pdf: bytes, text: str) -> Optional[Path]:
        words = text.split()                              # spacing can differ between versions of PaperViva
        for folder in self.folders().values():
            kept, read = folder / PDF, folder / "manuscript.txt"
            if kept.exists() and kept.read_bytes() == pdf or read.exists() and read.read_text(encoding="utf-8").split() == words:
                return folder
        return None

    # ---------- what the page can do ----------

    def _idle(self):
        if self.step == "reading":
            raise Refused("Another paper is being read. Please wait until it is done.")

    def choose(self, pdf: bytes, file_name: str):
        with self.lock:
            self._idle()
            self._take(pdf, file_name, None)

    def go_on(self, name: str):
        """A paper whose reading stopped, for example because PaperViva was closed."""
        with self.lock:
            self._idle()
            folder = self.folders().get(name)
            if not folder or not (folder / PDF).exists() or (folder / "graph.json").exists():
                raise Refused("This paper is not waiting to be read.")
            self._take((folder / PDF).read_bytes(), name, folder)

    def _take(self, pdf: bytes, file_name: str, folder: Optional[Path]):
        self._clear()
        try:
            document = read_pdf(pdf)
        except CannotRead as e:
            raise Refused(str(e)) from None
        folder = folder or self._same(pdf, document.text)
        if folder and (folder / "graph.json").exists():
            raise Refused(f"This paper was already read. It is in the list as “{folder.name}”.")
        self.document, self.pdf, self.file_name, self.folder, self.step = document, pdf, file_name, folder, "chosen"

    def forget(self):
        with self.lock:
            self._idle()
            self._clear()

    def read(self, anyway: bool = False) -> Path:
        """Only after the person agreed. `anyway`: also if we are not sure that we support this kind of paper."""
        with self.lock:
            self._idle()
            if not self.document or self.step not in ("chosen", "unsure", "failed"):
                raise Refused("Please choose a PDF first.")
            if anyway and self.step == "chosen":
                raise Refused("Please let us check the paper first.")
            folder = self.folder or self._new_folder()
            folder.mkdir(parents=True, exist_ok=True)
            if not (folder / PDF).exists():
                (folder / PDF).write_bytes(self.pdf)
            (folder / REFUSED).unlink(missing_ok=True)
            self.folder, self.step, self.message, self.stage, self.began = folder, "reading", "", 0, monotonic()
            Thread(target=self._run, args=(self.document, folder, anyway), daemon=True).start()
            return folder

    def _new_folder(self) -> Path:
        name, n = folder_name(self.file_name), 1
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
                d |= {"file": self.file_name, "pages": len(self.document.pages), "words": self.document.words, "opening": self.document.paragraph(0)[:200]}
            if self.step == "reading":
                d |= {"stages": STAGES, "stage": self.stage, "seconds": round(monotonic() - self.began)}
            if self.step == "done":
                made = json.loads((self.folder / "reading.json").read_text(encoding="utf-8"))
                d |= {"name": self.folder.name, "statements": made["statements"], "topics": made["topics"], "cost": made["cost"]}
            return d
