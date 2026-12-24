"""After the interview: is what the author said written anywhere in the paper? (design spec 12.4)

The interview compares an answer with a few statements of the graph, so it can only say "we could not confirm it". This
reads the whole text for every point. A paper that is long is read in parts, one after the other, and nothing is skipped:
"we did not find this" is only said when every part was read.

    split    an answer into single points, each with the author's own words
    search   every part of the paper for the passages that come nearest. It proposes passages and decides nothing.
    compare  the point with those passages, in a call that must copy the paper's words. Code checks that they are there.
    again    if it is not there: search once more, for single sentences, and compare with these

Nothing here changes a reading, a move or an outcome.
"""
from __future__ import annotations

import hashlib
import json
from bisect import bisect_right
from pathlib import Path
from typing import Optional

from .interviewer import STRAIGHT, flat, sentence
from .llm import Model, NoUsableReply, data, together
from .model import PaperCheck, PaperWords, Point, Record
from .transcript import facts

PART = 40_000                                             # characters read at once, about 10,000 tokens. The models accept far more, but overlook more in long texts.
NEAREST = 4                                               # passages from each part


def copied(quote, source: str) -> Optional[str]:
    """The source's own characters, or None if these words are not in it."""
    q, plain = flat(str(quote)).translate(STRAIGHT), source.translate(STRAIGHT)
    return source[plain.index(q):plain.index(q) + len(q)] if q and q in plain else None


class PaperReader:
    def __init__(self, text: str, model: Model, starts: Optional[list[int]] = None):
        """`starts`: where each page begins in the text."""
        self.model, self.text, self.passages, at = model, text, [], 0
        for block in text.split("\n\n"):
            if block.strip():
                self.passages.append((flat(block), bisect_right(starts, at) if starts else None))
            at += len(block) + 2

    def parts(self) -> list[list[int]]:
        """Passage numbers, in order. Every passage is in exactly one part."""
        found, size = [[]], 0
        for n, (passage, _) in enumerate(self.passages):
            if found[-1] and size + len(passage) > PART:
                found.append([])
                size = 0
            found[-1].append(n)
            size += len(passage)
        return found

    def _show(self, numbers: list[int]) -> str:
        return "\n\n".join(f"[{n}] {self.passages[n][0]}" for n in numbers)

    # ---------- the three steps ----------

    def split(self, question: str, answer: str) -> Optional[list[tuple[str, str]]]:
        """(the author's words, the same point as a full sentence). None if nothing usable came back."""
        whole, tries = flat(answer), []
        task = f"""An author was interviewed about their own research paper. List the points that this answer makes about the study.
{data("question", question)}
{data("answer", answer)}
A point is something a reader could look for in the paper: a fact about how the work was done, a reason, a limit or doubt, another option, a cost, an expected result.
- One entry for each point. Split a sentence that makes two separate points. Keep together what belongs together: a fact and its reason, or a claim and its example.
- "quote": the author's words for it, copied exactly from the answer as one unbroken passage.
- "point": the same thing as one full sentence that can be understood without the question. Replace words like "it" or "that" by what they stand for. Add nothing the author did not say.
- Leave out what only repeats the question, "I don't know", feelings, politeness, and remarks that no reader would look for in the paper. The list may be empty.
Reply with {{"points": [{{"quote": "...", "point": "..."}}, ...]}}."""

        def check(d):
            wrong = [f"these words are not in the answer, letter for letter: {x['quote']!r}" for x in d["points"] if not copied(x["quote"], whole) or not str(x["point"]).strip()]
            tries.append(wrong)
            return wrong if len(tries) < 3 else []        # then only the bad entry is lost
        try:
            d = self.model.ask("points", task, check, most=4000)
        except NoUsableReply:
            return None
        found = [(q, flat(str(x["point"]))) for x in d["points"] if (q := copied(x["quote"], whole)) and str(x["point"]).strip()]
        return None if d["points"] and not found else found

    def search(self, point: str, numbers: list[int]) -> list[int]:
        task = f"""Find where a research paper comes nearest to saying something.
{data("passages of the paper", self._show(numbers))}
{data("what to look for", point)}
Go through all passages, including tables, captions, footnotes, limitations and appendices. The paper may use quite different words, or say it in passing.
List up to {NEAREST} passages that say this, say a part of it, or say something that does not fit with it. The nearest comes first. If none says it, still give the one or two on the same subject. Someone else decides whether they really say it.
Reply with {{"passages": [numbers]}}."""

        def check(d):
            wrong = [n for n in d["passages"] if n not in numbers]
            return [f"there is no passage {wrong}"] if wrong else []
        return self.model.ask("searching", task, check, most=1000)["passages"][:NEAREST]

    def again(self, point: str, numbers: list[int]) -> list[tuple[int, str]]:
        """A second look before we say that something is not there: single sentences this time, because one sentence is easily overlooked in a long passage."""
        task = f"""Somebody says that this research paper does tell its readers the following, at least in part. Find the places they could mean.
{data("passages of the paper", self._show(numbers))}
{data("what they say it tells", point)}
Copy up to 3 sentences that could be meant, exactly, each from one passage. The wording may be quite different, the point may stand in half a sentence, or it may follow directly from what a sentence says is done and for what purpose. If there is really nothing, give an empty list.
Reply with {{"sentences": [{{"passage": number, "quote": "..."}}, ...]}}."""
        tries = []

        def words(x):
            return x["passage"] in numbers and copied(x["quote"], self.passages[x["passage"]][0])

        def check(d):
            wrong = [f"these words are not in passage {x['passage']}, letter for letter: {x['quote']!r}" for x in d["sentences"] if not words(x)]
            tries.append(wrong)
            return wrong if len(tries) < 3 else []
        return [(x["passage"], sentence(q, self.passages[x["passage"]][0]).strip()) for x in self.model.ask("second search", task, check, most=1500)["sentences"][:3] if (q := words(x))]

    def compare(self, question: str, answer: str, quote: str, point: str, shown: list[tuple[int, str]]) -> tuple[str, Optional[PaperWords]]:
        task = f"""Does a research paper already say what its author said in an interview?
{data("question", question)}
{data("whole answer, for context", answer)}
{data("the author's words", quote)}
{data("the point they make", point)}
{data("passages of the paper", chr(10).join(f"[{n}] {x}" for n, x in shown))}
Choose one "result":
- "same": somebody who reads only these passages learns this point, in any wording.
- "part": they learn a definite part of it, but something that matters in the point is not there: the reason, the limit, the cause, the comparison or the consequence.
- "different": the passages state something that cannot be true together with the point.
- "not_there": the passages are only about the same subject. Naming the subject, or fitting with the point, is not saying it.
Do not fill in what an expert would conclude. Judge what is written.
For "same", "part" and "different", copy the paper's words that show it, exactly, as one unbroken piece of one passage, at most 40 words, and give the number of the passage.
Reply with {{"why": "at most 25 words", "result": "...", "passage": number or null, "quote": "..." or null}}."""

        def words(d):
            return next((q for n, x in shown if n == d["passage"] and (q := copied(d["quote"] or "", x))), None)

        def check(d):
            if d["result"] not in ("same", "part", "different", "not_there"):
                return ["unknown result"]
            return [] if d["result"] == "not_there" or words(d) else [f"these words are not in passage {d['passage']}, letter for letter: {d['quote']!r}"]
        d = self.model.ask("comparing", task, check, most=2000)
        return d["result"], None if d["result"] == "not_there" else PaperWords(page=self.passages[d["passage"]][1], quote=words(d))

    def _really_different(self, question: str, answer: str, quote: str, found: PaperWords) -> bool:
        """A second opinion, because this is the hardest thing to say about an author's paper."""
        passage = next(p for p, _ in self.passages if found.quote in p)
        task = f"""Does an author's answer contradict their paper?
{data("question", question)}
{data("said by the author", quote)}
{data("their whole answer, for context", answer)}
{data("words of the paper", found.quote)}
{data("the passage around them", passage)}
Read the author's words in their plain sense. Choose "contradicts" only if, read this way, they cannot be true together with the paper. Choose "both_possible" if the author adds something, speaks about another case, gives an opinion, or only rounds a number.
Reply with {{"why": "at most 20 words", "result": "contradicts" or "both_possible"}}."""
        return self.model.ask("contradiction", task, lambda d: [] if d["result"] in ("contradicts", "both_possible") else ["unknown result"], effort="low")["result"] == "contradicts"

    # ---------- all together ----------

    def one(self, turn: int, question: str, answer: str, quote: str, point: str) -> Point:
        try:
            near = sorted({n for part in self.parts() for n in self.search(point, part)})
            result, found = self.compare(question, answer, quote, point, [(n, self.passages[n][0]) for n in near]) if near else ("not_there", None)
            if result == "not_there" and (near := [x for part in self.parts() for x in self.again(point, part)]):
                result, found = self.compare(question, answer, quote, point, near)
            if result == "different" and not self._really_different(question, answer, quote, found):
                result = "unclear"
        except NoUsableReply:                             # one part that was not read is enough: we may not say that it is not there
            result = "unclear"
        return Point(turn=turn, quote=quote, result="not_found" if result == "not_there" else result, paper=found if result in ("same", "part", "different") else None)

    def check(self, record: Record) -> PaperCheck:
        """Raises Unavailable if the service cannot be used. Then nothing is kept, and it can be tried again."""
        answers = said(record)
        split = together(lambda a=a: self.split(a[1], a[2]) for a in answers)
        jobs = [(n, q, a, *p) for (n, q, a), points in zip(answers, split) for p in points or []]
        lost = [Point(turn=n, quote=flat(a), result="unclear") for (n, _, a), points in zip(answers, split) if points is None]
        points = sorted(together(lambda j=j: self.one(*j) for j in jobs) + lost, key=lambda p: p.turn)
        return PaperCheck(mark=mark(self.text, record), model=self.model.name, points=points)


def said(record: Record) -> list[tuple[int, str, str]]:
    """(turn, question, answer) for every reply in the author's own words. Optional questions are left out, as in the report."""
    return [(t.asked.turn, t.asked.text, t.reply.text) for t in facts(record).turns
            if t.reply and t.asked.topic and t.kind in ("answer", "wrong_question") and t.reply.text.strip()]


def mark(text: str, record: Record) -> str:
    return hashlib.sha256(json.dumps([text, said(record)]).encode()).hexdigest()


def load(file: Path, text: str, record: Record) -> Optional[PaperCheck]:
    """A saved check, if it belongs to this paper and these answers and all its quotations are real."""
    try:
        c = PaperCheck.model_validate_json(file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    answers, paper = {n: flat(a) for n, _, a in said(record)}, [flat(x) for x in text.split("\n\n")]
    real = all(flat(p.quote) in answers.get(p.turn, "") and (any(p.paper.quote in x for x in paper) if p.paper else p.result in ("not_found", "unclear")) for p in c.points)
    return c if c.mark == mark(text, record) and real else None
