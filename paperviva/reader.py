"""Reads a manuscript: a PDF goes in, a checked graph comes out (spec 4-6, 7.2, 7.6).

    .venv/Scripts/python -m paperviva.reader paper.pdf [--to papers/<name>] [--model deepseek|qwen] [--stop dollars] [--yes]

Models only propose. Code finds every quotation, works out every calculation again and drops what fails; held.json says what
was dropped and why. Each finished step is saved under the exact task it answers, so a second run pays only for what is new.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path
from time import monotonic
from types import SimpleNamespace as Plain
from typing import Callable, Optional

from .document import CannotRead, Document, _bare, calculate, figure, has_symbols, numbers, read_pdf
from .importance import claim_weights, rank_topics
from .llm import MODELS, READS_PAPERS, Model, NoUsableReply, Unavailable, data, together
from .model import NEVER_IN_GROUPS, Graph, _loop

LETTER = {"Claim": "C", "Evidence": "E", "Decision": "D", "Procedure": "T", "Condition": "K", "Limitation": "L", "Question": "P", "Concept": "N"}
FACETS = {"Question": ["framed"], "Claim": ["framed", "analysed"], "Decision": ["designed"], "Procedure": ["carried_out"], "Concept": ["framed"],   # 5.2
          "Evidence": ["carried_out", "analysed"], "Condition": ["designed"], "Limitation": ["designed", "analysed"]}
ANALYSIS = {"Decision": ("metric", "exclusion", "adjustment", "model", "coding"), "Procedure": ("analysis",), "Condition": ("assumption",)}
ATTACHED = {"Limitation": "qualifies", "Concept": "uses", "Question": "answers", "Evidence": "contradicts", "Claim": "contradicts"}
EFFECTS = ("reverses", "removes", "weakens", "strengthens", "unchanged", "unknown")
STATUS = ("reported", "calculated", "inferred", "hypothetical", "unresolved")
JUDGING = re.compile(r"(?i)\b(weak\w*|strong\w*|poor\w*|flaw\w*|wrong\w*|bad|good|better|best|worse|worst|superior\w*|inferior\w*|critical\w*|crucial\w*|key|important\w*|main"
                     r"|unjustified|questionable|missing|lack\w*|fail(?:s|ed|ures?)?|problem\w*|unfair\w*|improv\w+|outperform\w*|success\w*|doubt\w*|only|too)\b")
TEXTS = set("id type subtype text quote operator target check name claim node link why verdict better reason title choice topic phrase_to phrase_ing reason_quote effect basis status".split())
LISTS = set("statements groups topics choices items names swaps new_statements inconsistencies inputs terms quotes attached_to against produced_by not_needed facets".split())
ROOM = {"qwen": 10000}                                     # longest reply. This model sometimes thinks in circles: it gets less room and less effort, and then has to answer at once
WRONG = (ValueError, KeyError, TypeError, AttributeError)   # what a badly formed reply can raise


class Protected(Exception):
    """A person worked on the graph in this folder. Reading again would throw that away."""


class NotSuitable(Exception):
    """The paper was read, but no interview can be built on it. The message is for the organiser."""


# ---------- what the models are asked ----------

CHECK = """Is this a research paper that reports the authors' own empirical, quantitative study: measurements, experiments, surveys or data analysis with numbers as results?
Use "yes", "no" (for example only theory, only interviews without numbers, a review, an opinion, a manual, a form) or "unsure". You see the opening, the headings and the closing.
"authors": the names of this paper's own authors as printed under or near its title, in that order, one name per entry, without the numbers, marks, degrees or affiliations beside it. Copy each name as printed: keep its words in the printed order, also where the family name comes first. People only, no group or collaboration.
Put accents right that the PDF tore off: Garc´ıa is García. Leave out names that are only cited, and editors, reviewers and supervisors. An empty list if none are printed, for example "Anonymous Authors".
Reply: {"verdict": "yes", "reason": "one sentence", "title": "the paper's title exactly as printed", "authors": ["First name Last name"]}
"""
OPENING = 1500                                             # words from the start of the paper that this question sees
PROPOSE = """List the choices that this paper's conclusions depend on most: a design choice, an assumption, a definition, a measure, a comparison or a sample.
Give up to 10, the one the conclusions depend on most first. Give at least 5 if the paper has that many.

A choice counts if the conclusions travel through it: reverse it and a main claim weakens, a comparison stops being fair, or a measure stops measuring what it is said to
measure. Choices about convenience, cost or presentation do not count, however much the paper discusses them. Also look for choices that the paper does not defend, for
example when one side of a comparison got more information, or when some cases were left out or counted in a certain way.
Reply: {"choices": [{"choice": "one plain sentence naming what was chosen", "fails_without": "one sentence"}]}
"""
TYPES = """Each statement is one plain sentence with one of these types, by the job it does in the paper's argument:
- Claim: what this paper asserts for itself. subtype: finding or contribution. A hypothesis or an expectation is a Question, not a Claim.
- Evidence: a result that backs a claim, normally with its numbers. subtype: measurement, test, or citation for a result taken from another paper.
- Decision: a choice the researchers made. subtype: design, sampling, baseline, definition, metric, exclusion, adjustment, model or coding.
- Procedure: something carried out. subtype: experiment, collection, implementation or analysis.
- Condition: what must hold for a claim to be true, such as equal treatment of both sides. subtype: scope, or assumption (of an analysis).
- Limitation: what narrows a claim: a weakness, or a restriction to one place, group or period, also when the paper only mentions it. subtype: stated.
- Concept: an idea the reader must already know. Question: what the paper sets out to answer.
"quote" is 4 to 20 words copied exactly, character by character, from one paragraph or one table row of the paper. Pick words that by themselves show what the statement
says. Never join two places and never leave words out. Do not put a number in "text" that the paper does not print.
"""
GRAPH = """Turn this research paper into a graph of statements and of what each claim needs.

""" + TYPES + """
Extra fields, only where they apply:
- Evidence: "produced_by", the id of the Procedure that produced it.
- Limitation, Concept and Question: "attached_to", the ids of the statements they belong to. They are never in a group.
- Evidence or a Claim that speaks AGAINST a claim: "against", the ids of those claims. It is not in a group.
- Claim: "places", exact words from each part where the paper states this same claim, for example {"abstract": "...", "conclusion": "..."}. Allowed parts: title, abstract,
  contributions (a list of contributions in the introduction), conclusion. Leave a part out if this claim is not stated there. "passing_mention": true if the paper mentions
  the claim only in passing.
- "status", only if it is not a plain report: calculated, inferred (we read it between the lines), hypothetical (only supposed) or unresolved (the paper itself says that it leaves this open).

Groups say how a claim is supported. Each claim has one top group with the inputs its argument really uses.
- AND: without any one of the inputs the claim would have no support. Put the results that are compared there, and a Decision or Condition only if the claim could not be
  made without it.
- OR: any one input is enough on its own. The inputs must be independent of each other.
- JOINT: the inputs build support together and none settles it alone, for example several studies, datasets or subgroups that point the same way.
Do not put something in an AND group merely because the paper mentions it. Groups can be nested: the inner group has the outer group's id as "target" and is listed in the
outer group's "inputs". The target of a top group is a Claim. A claim may support another claim, but never in a circle. "check": "confirmed" if the paper clearly supports
the combination, otherwise "unclear".

Topics: put every statement in exactly one topic. A long paper has 5 to 12 topics, a very short text at least 3. Keep a choice and the results it produced in different
topics when they are different things to ask about. Authors see the names before an interview, so a name says only what the topic is about: "How the baseline year was set",
"What the yearly counts show". Never a judgement or a result ("Weak baseline", "Counts fell"). "terms": 1 to 4 short phrases exactly as the paper writes them that name it.

Inconsistencies: only where the paper contradicts itself, for example two different values for the same thing. Give the exact words of both places. Usually there are none.

A full paper needs about 25 to 45 statements, a one-page text perhaps 8 to 12. Record the choices about what was counted, compared, left out and assumed, not just the
results. Do not say what is important; keep the order of the paper.

Reply (this example is from another study):
{"statements": [
  {"id": "C1", "type": "Claim", "subtype": "finding", "text": "Yearly thefts fell after the new lamps were installed.", "quote": "thefts fell after the lamps were installed",
   "places": {"abstract": "we find that thefts fell after installation"}},
  {"id": "E1", "type": "Evidence", "subtype": "measurement", "text": "There were 40 thefts in 2023.", "quote": "40 thefts were recorded in 2023", "produced_by": "T1"},
  {"id": "E2", "type": "Evidence", "subtype": "measurement", "text": "There were 50 thefts in 2022.", "quote": "compared with 50 in 2022", "produced_by": "T1"},
  {"id": "T1", "type": "Procedure", "subtype": "collection", "text": "Count thefts in the police register.", "quote": "we counted all thefts in the police register"},
  {"id": "D1", "type": "Decision", "subtype": "baseline", "text": "Use 2022 as the year before the change.", "quote": "taking 2022 as the baseline year"},
  {"id": "L1", "type": "Limitation", "subtype": "stated", "text": "Unreported thefts are not in the register.", "quote": "unreported thefts are not included", "attached_to": ["C1"]}],
 "groups": [{"id": "G1", "target": "C1", "operator": "AND", "inputs": ["E1", "E2", "D1"], "check": "confirmed"}],
 "topics": [{"id": "W1", "name": "How the baseline year was set", "statements": ["D1"], "terms": ["baseline year"]}],
 "inconsistencies": [{"text": "one sentence", "statements": ["E1"], "quotes": ["exact words", "exact words from the other place"]}]}
"""
LINK = """Below are a paper, statements taken from it, and choices that another reader proposed. Tie each choice to the statements.

For each choice:
1. "node": the id of the one statement that is this choice. Prefer a Decision, Condition or Procedure. If there is none, add it to "new_statements" with a new id, type,
   subtype, text, quote and "topic" (the id of the topic where it belongs).
2. "claim": the id of the Claim that would be affected.
3. "link": "stated" if the paper itself says or plainly shows that the claim relies on this choice; then "quote" holds its exact words. "open" if the paper contains the
   choice and the claim but is silent about whether one depends on the other. "rejected" if the choice misdescribes the paper, if it is only something the paper does not
   mention (silence is not a choice), or if no claim could depend on it. If you hesitate between stated and open, use open.

""" + TYPES + """
Give one entry for every proposed choice, with "order" as numbered below.
Reply: {"new_statements": [{"id": "D99", "type": "Decision", "subtype": "baseline", "text": "...", "quote": "...", "topic": "W1"}],
 "choices": [{"order": 1, "node": "D1", "claim": "C1", "link": "open", "quote": null, "why": "one sentence"}]}
"""
DETAILS = """Below are a paper, its claims, and choices or conditions (called items) taken from it. For every item give:
- "phrase_to": the choice in words that fit after "Why did you choose to ...", for example "use 2022 as the baseline year".
- "phrase_ing": the same, to fit after "What would change without ...", for example "using 2022 as the baseline year". No final full stop.
- "reason_quote": exact words in which the paper says WHY this was chosen or why it holds, up to 30 words from one paragraph. Look through the whole paper. null if the paper
  gives no reason. Words that only repeat what was done are not a reason.
- "swaps": what a claim would look like if the authors had chosen differently: another exclusion or counting rule, baseline, measure, threshold, subset or time window. At most
  2 for an item; an empty list is fine. Leave out silly alternatives.

A swap has "text" (the alternative, one plain sentence), "claim" (the id of the claim it acts on), "effect" on that claim (reverses, removes, weakens, strengthens, unchanged or
unknown), "defensible" {"value": "yes, no or disputed", "why": "one sentence: is it a reasonable alternative?"}, and "basis":
- "calculated": the numbers printed in the paper settle it by simple arithmetic. Search for these with care, above all for how cases were counted or left out, and for which
  numbers were compared. The claim stays the same, only the choice changes. Give "quotes": exact words or table rows that hold EVERY number you use, and "calculation". The claim
  compares two "sides", such as two groups, two methods or two years. For each side give its "name", "study" (its value as the authors worked it out, from the very numbers that
  this claim rests on) and "swapped" (its value under the alternative). "claim_says_larger" is the name of the side that the claim of the paper says has the larger value, also
  when the alternative turns this around. Values hold only printed numbers (also 0, 1 and 100), + - * / and brackets. Write a share as 100*a/b with unit "%". If a number is not
  printed but follows from printed ones, write how, for example (60-15). If the claim is about one figure alone, name it as the first side, and let the second be "nothing" with 0.
  Example: the paper says thefts fell from 50 in 2022 to 40 in 2023, and that there were 38 in 2018. Item: use 2022 as the baseline. Swap: use 2018.
  "calculation": {"sides": [{"name": "before", "study": "50", "swapped": "38"}, {"name": "after", "study": "40", "swapped": "40"}], "claim_says_larger": "before", "unit": "thefts"}
- "reported": the paper itself tried the alternative and says what happened to this claim. Give "quotes" with its exact words.
- "reasoned": neither of these; plausible, but the paper does not show it. First check whether the printed numbers already give both sides; then it is "calculated".
Never guess a number, and never use a number for something other than what the paper says it is.
Reply: {"items": [{"id": "D1", "phrase_to": "...", "phrase_ing": "...", "reason_quote": null, "swaps": [{"text": "...", "claim": "C1", "effect": "removes",
 "basis": "calculated", "quotes": ["...", "..."], "calculation": {...}, "defensible": {"value": "yes", "why": "..."}}]}]}
"""
REASONS = """Below are a paper and choices or conditions taken from it. Another reader found no place where the paper says why they were chosen or why they hold. Look again, above all in the
words right before and after the place where each one is mentioned, for example after "because", "thereby", "in order to", "to avoid" or "which allows".
"reason_quote": exact words that give the reason, up to 30 words from one paragraph, or null if there really is none. A weakness, a limit, a result, or words that only repeat what
was done are not a reason.
Reply with one entry for every item: {"items": [{"id": "D1", "reason_quote": null}]}
"""
MEANING = """Below are a paper and statements about it, each with a quotation. Does the paper say what the statement says, at the place of the quotation?
- "confirmed": yes. The statement may be shorter or in plainer words, and a detail may come from another place in the paper.
- "unclear": the text is garbled there, it could also mean something else, or the quotation leaves out a "not" or "no evidence that" and so seems to say the opposite.
- "rejected": the quotation is about something else, or the paper does not say this, or a number, a direction, a group or a comparison is not as in the paper.
For ids with a colon, such as "C1:abstract" or "D1:reason", judge from the quotation alone: does it state this claim, or give this reason, by itself? A weakness, a limit or a mere description of what was done is not a reason.
The question is whether the paper SAYS it, not whether it is true.
Reply with one entry for every item: {"items": [{"id": "...", "why": "a few words", "verdict": "confirmed"}]}
"""
GROUPS = """Below are a paper and a reader's notes on what each claim (the target) needs. Check every group against the paper's argument.
AND says that the target would have no support without any one of the inputs. OR says that each input is enough on its own and that they are independent. JOINT says that they
build support together and none settles it alone.
- "verdict": "confirmed" if the inputs support this target and the operator fits, "unclear" if the paper leaves it open, "rejected" if the inputs do not support the target.
- "not_needed": ids of inputs of an AND group without which the target would still have its support, or that have nothing to do with it. Usually empty.
Reply with one entry for every group: {"groups": [{"id": "G1", "why": "a few words", "verdict": "confirmed", "not_needed": []}]}
"""
SWAPS = """Below are a paper and items that another reader wrote about it. Try to prove each one wrong. A wrong one does real harm; a dropped one does not.
For a "calculation" answer these, in this order: (1) Does every number mean in the paper what the calculation uses it for: right group, right measure, right unit? (2) Does
"with_the_authors_choice" give the figures behind this claim? (3) Is "with_the_alternative" really what the alternative would give? (4) Are the two sides what the claim compares,
and does the claim itself say that "claim_says_larger" is the larger side? The alternative may turn this around; that is what "effect_on_claim" records. (5) Are both
sides still about the same things as in the claim? To count, measure, leave out or set a baseline differently is what an alternative does, so that alone is never a reason for
"no". But if the alternative replaces one of the things that the claim compares, or looks at the years before an event when the claim is about the years after it, it says nothing
about this claim, and the answer is no. The arithmetic was done by a program, so do not repeat it.
For a "reported" item: does the quotation itself show both that the paper tried this alternative and what then came out for this claim? Is the effect as given?
For a "contradiction": do the two quotations really disagree about the same thing? Different groups, measures, dates or rounding are no contradiction.
"verdict" is "yes" only if everything holds, otherwise "no".
Reply with one entry for every item. "about" says in the claim's own words what the claim compares or states; a calculation with other sides fails:
{"items": [{"id": "...", "about": "...", "why": "one or two sentences", "verdict": "yes"}]}
"""
NAMES = """Authors of a research paper see these topic names before an interview about it. A name must say only what the topic is about. It must not reveal a result, judge the work,
or hint that something is important or doubtful. Neutral: "How the baseline year was set". Not neutral: "Weak baseline", "Thefts fell after the change", "Why the baseline matters".
Reply with one entry for every name: {"names": [{"id": "...", "neutral": true, "better": "a neutral name, only if it is not neutral"}]}
"""


# ---------- the steps ----------

class _Steps:
    """Asks for one step and saves the reply under a fingerprint of the task, which holds the paper and every earlier result."""

    def __init__(self, model: Model, folder: Path, log: Callable, begin: Callable):
        self.model, self.folder, self.log, self.begin, self.reused, self.room = model, folder, log, begin, 0, ROOM.get(model.name, 48000)

    def ask(self, name: str, task: str, must: Callable, should: Callable = lambda r: [], empty: Optional[dict] = None, effort: str = "medium") -> dict:
        """`must` finds what makes a reply useless, `should` what is worth one repair but can also be dropped by code. `empty` is for a step
        that the reader can do without (spec 14). No connection still stops the run: nothing is lost by waiting."""
        self.begin(name)
        file, effort = self.folder / "steps" / f"{name}.json", "low" if self.model.name in ROOM and effort == "medium" else effort
        mark = hashlib.sha256(f"{self.model.kind.id}\n{effort}\n{task}".encode()).hexdigest()
        if file.exists() and (saved := json.loads(file.read_text(encoding="utf-8")))["task"] == mark:
            self.reused += 1
            return saved["reply"]
        check = lambda r: must(_shaped(r))

        def wrong(r) -> list[str]:
            try:
                return should(_shaped(r))
            except (*WRONG, IndexError) as e:
                return [f"the reply does not follow the format: {e!r}"]
        began, more = monotonic(), {"most": self.room if name[0] in "345" else min(self.room, 12000), "seconds": 600}      # checks run side by side, and each reserves its room
        try:
            try:
                reply = self.model.ask(name, task, check, repairs=0, effort=effort, **more)
            except NoUsableReply:                          # answer again without long thinking: that never runs out of room
                reply = self.model.ask(name + "-again", task, check, repairs=1, effort="none", **more)
            if errors := wrong(reply):
                fix = f"{task}{data('your reply', json.dumps(reply, ensure_ascii=False))}\nOur checks found these problems in your reply:\n- " + "\n- ".join(errors[:40]) \
                    + "\n\nFix them and change nothing else. Reply with the complete corrected JSON object only."
                try:
                    reply = min(reply, self.model.ask(name + "-fix", fix, check, repairs=0, effort="none", **more), key=lambda r: len(wrong(r)))
                except NoUsableReply:
                    pass                                   # code drops what stays wrong
        except NoUsableReply as e:
            if empty is None:
                raise
            self.log(f"  {name}: no usable reply, so we go on without it ({str(e)[:150]})")
            return empty
        reply = _shaped(reply)
        _save(file, {"task": mark, "reply": reply})
        self.log(f"  {name}: {monotonic() - began:.0f} s")
        return reply


def _shaped(x, key: str = ""):
    """A reply with the kinds of values that we expect: models sometimes send a list for a text, or a text for a list."""
    if key in TEXTS:
        x = next((y for y in x if isinstance(y, str)), None) if isinstance(x, list) else x
        return x if isinstance(x, str) or x is None else str(x) if type(x) in (int, float) else None
    if key == "places":
        return {p: _shaped(q, "quote") for p, q in x.items()} if isinstance(x, dict) else {}
    if key in LISTS:
        return [_shaped(y) for y in _list(x) if isinstance(y, (dict, str))]
    return {k: _shaped(v, k) for k, v in x.items()} if isinstance(x, dict) else x


def _save(file: Path, content) -> None:
    file.parent.mkdir(parents=True, exist_ok=True)
    new = file.with_suffix(".new")
    new.write_text(content if isinstance(content, str) else json.dumps(content, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    new.replace(file)


def _mark(file: Path) -> str:
    return hashlib.sha256(file.read_bytes()).hexdigest()


def _protect(folder: Path) -> None:
    graph, made = folder / "graph.json", folder / "reading.json"
    if graph.exists() and not (made.exists() and json.loads(made.read_text(encoding="utf-8")).get("graph") == _mark(graph)):
        raise Protected(f"{graph} was changed after it was made, so it is not replaced. To read the paper again, choose another folder with --to, or move that file away first.")


def _each(key: str, ids, verdicts: tuple = ()) -> Callable:
    """The reply must have one entry for every id, with an allowed verdict."""
    return lambda r: [f'"{key}" has no entry for {i}' for i in sorted(set(ids) - {x["id"] for x in r[key]})] + [
        f"{x['id']}: verdict must be one of {', '.join(verdicts)}" for x in r[key] if verdicts and x["verdict"] not in verdicts]


def _list(x) -> list:
    return x if isinstance(x, list) else [x] if x else []


def _letters(text: str) -> list[tuple[str, int]]:
    """The letters of a name and where each stands. Accents, spaces, hyphens and points do not count: many PDFs tear them off ("Garc´ıa")."""
    return [(x, i) for i, c in enumerate(text.translate(PLAIN)) for x in unicodedata.normalize("NFKD", c).lower()
            if not (x.isspace() or unicodedata.category(x) in ("Mn", "Sk", "Pd", "Cf") or x in ".'’‘ʼˆˇ()\"“”")]


PLAIN = str.maketrans("ıłŁđĐøØ", "ilLdDoO")                       # many PDFs lose the stroke of "Łukasz"
NICKNAME = re.compile(r"""(?<=[^\W\d_])\s?[("“‘'][^\W\d_][\w.-]*(?: [\w.-]+)?[)"”’']\s?(?=[^\W\d_])""")      # "Wei (Wendy) Chen"
BESIDE = " *∗⁎⋆†‡§¶‖♠♣♥♦✉#,;¹²³⁰⁴⁵⁶⁷⁸⁹"                       # marks that belong to a footnote or an affiliation
NO_NAME = re.compile(r"(?i:anonym|\bet al\b|\bauthors?\b|\bunder review\b|\b(?:collaborations?|consortium|group|team|committee|network|initiative|project|university|institute)\b)|(?:^|\s)(?:and|AND)\s|\s(?:and|AND)$|\s·|·\s|[ˆˇ]")      # nobody, a group, or two people in one entry
TORN = re.compile("[´`ˆ˜¨ˇ˘˙˚¸˝˛¯]")                            # accents beside their letter: the PDF tore them off
INTRODUCTION = re.compile(r"(?i)(?:general )?introduction(?:[.:]|\s(?:and|&)\s.*)?")
SUFFIX = re.compile(r",(?=\s+(?:Jr|Sr|II|III|IV)\b)")            # "John Smith, Jr." is one person
ANONYMOUS = re.compile(r"(?i)\banonymous\s+(?:author|(?:\S+\s+){0,3}submission)")


def _odd(name: str) -> bool:
    """A name holds letters, accents, spaces, hyphens, points and apostrophes. Figures, footnote marks and loose accents do not belong to it."""
    return any(unicodedata.category(c)[0] not in "LM" and c not in " -‐‑–.'’‘·" or unicodedata.decomposition(c).startswith("<super>")
               for c in re.sub(r"\bM\.?ª(?=\s)", "M", NICKNAME.sub(" ", name)))                 # "Mª José" is María José


def _point(name: str) -> bool:
    """An accent below its letter comes out of some PDFs as a point: "Pha.m", "Thi . Hoa", "Ngo. c". Initials and short forms ("J.R.", "Md. Rahman") are no sign of it."""
    return bool(re.search(r"\s\.(?!\S)|[^\W\d_]{2}\.\s(?:ch?|n[gh]?|[mptiyua])(?![^\W\d_])", name)) or any(m[1].islower() for m in re.finditer(r"[^\W\d_]\.([^\W\d_ª])", name))


def _spelling(text: str) -> str:
    return re.sub(r"[\W_]", "", unicodedata.normalize("NFKC", text).casefold())


def printed_authors(doc: Document, names) -> list[str]:
    """The names that really stand above the introduction, in the paper's order. An author picks theirs from this list, or types it.
    A name that is lost costs a moment of typing. A wrong one would put somebody else on a report, so in doubt we leave it out."""
    opening = re.match(rf"\s*(?:\S+\s+){{0,{OPENING}}}", doc.text).end()
    start, end = doc.part("abstract")[0]                                 # it starts at 0 if we do not know where it begins
    text = doc.text[:min([opening, end if start else opening, *(a for a, h in doc.headings
                                                                   if INTRODUCTION.fullmatch(_bare(h)) and (a or h != _bare(h) or " " not in h))])]      # at 0, more than one word is a title
    if ANONYMOUS.search(text[:start or None]):
        return []
    text = SUFFIX.sub("", unicodedata.normalize("NFC", text))
    letters, found = _letters(text), {}
    flat = "".join(x for x, _ in letters)
    for name in (SUFFIX.sub("", " ".join(n.split())).strip(BESIDE) for n in _list(names) if isinstance(n, str) and "\n" not in n.strip()):
        if not _letters(name) or not (3 if name.isascii() else 2) <= len(name) <= 100 or NO_NAME.search(name) or _odd(name) or _point(name):
            continue
        words = name.split()
        for k in range(len(words)):                                      # as given, or with the family name first: "Doe Jane", "Doe, Jane"
            key = ",?".join(re.escape("".join(x for x, _ in _letters(" ".join(part)))) for part in (words[k:], words[:k]) if part)
            if places := [(a, b) for m in re.finditer(key, flat) for a, b in [(letters[m.start()][1], letters[m.end() - 1][1] + 1)]
                          if not k or not (re.search(r"[^\W\d_]\s$", text[:a][-2:]) and re.match(r"\s[^\W\d_]", text[b:b + 2]))]:      # not the halves of two people
                break
        for a, b in sorted(places, key=lambda p: " ".join(text[p[0]:p[1]].split()) != name):      # first where it is printed just like this, then in order
            # a whole name: no letter beside it, except one small letter of an affiliation ("Noor Examplea,b")
            if not text[max(0, a - 1):a].isalpha() and (not text[b:b + 1].isalpha() or re.match(r"[a-z](?![^\W\d_])", text[b:])):
                # shown as the paper prints it, unless the PDF damaged it there: then the model's spelling is the better one
                printed = " ".join(text[a:b].split())
                damaged = (TORN.search(text[max(0, a - 2):b + 2]) or _point(text[a:b + 2]) or _odd(printed) or re.search(r"[-‐]\s", text[a:b])
                           # torn off and put down elsewhere on the page. A PDF loses accents and never adds them, so the reply must have more of them
                           or TORN.search(text) and len(unicodedata.normalize("NFD", name)) > len(unicodedata.normalize("NFD", printed))
                           or re.search("[łŁđĐ]", name) and printed.translate(PLAIN) == printed      # "Lukasz" for "Łukasz"
                           or name[-1] in "șțȘȚ" and text[b:b + 1] == "," or not 2 <= len(printed) <= 100)      # Romanian: the comma below comes out after the letter
                shown = name if damaged or _spelling(name) == _spelling(printed) else printed
                found.setdefault("".join(x for x, _ in _letters(shown)), (a, shown))
                break
    return [name for _, name in sorted(found.values())]


def read_paper(document: Document, model: Model, folder, log: Callable = print, unsure: Callable[[str], bool] = lambda reason: False,
               begin: Callable[[str], None] = lambda step: None) -> Graph:
    """Reads one paper and fills the folder. `unsure` is asked when the model cannot tell whether we support this kind of paper. `begin` hears of every step as it starts."""
    began, folder, doc = monotonic(), Path(folder), document
    _protect(folder)
    steps, paper = _Steps(model, folder, log, begin), data("paper", doc.for_model())
    log(f"Reading {len(doc.pages)} pages, {doc.words} words of main text, with {model.kind.id} on {model.kind.host}.")

    words, headings = doc.text[:doc.main_end].split(), " | ".join(h for _, h in doc.headings)[:3000]
    kind = steps.ask("1-check", CHECK + data("paper", f"{' '.join(words[:OPENING])}\n[...]\nHEADINGS: {headings}\n[...]\n{' '.join(words[-300:])}"),
                     lambda r: [] if r["verdict"] in ("yes", "no", "unsure") and r["reason"] else ["verdict must be yes, no or unsure, with a reason"], effort="none")
    if kind["verdict"] == "no" or kind["verdict"] == "unsure" and not unsure(kind["reason"]):
        raise NotSuitable(f"This does not look like an empirical, quantitative research paper, the only kind we can read so far. {kind['reason']}")
    title = doc.locate(str(kind.get("title") or "")) or (0, min(len(doc.paragraph(0)), 200))

    proposed, raw = together([
        lambda: steps.ask("2-choices", PROPOSE + paper, lambda r: [] if r["choices"] and all(c["choice"].strip() for c in r["choices"]) else ["give at least one choice"], empty={"choices": []}),
        lambda: steps.ask("3-graph", GRAPH + paper, _graph_format, should=lambda r: _graph_errors(doc, r))])
    draft = _Draft(doc, title, raw)
    draft.authors = printed_authors(doc, kind.get("authors"))
    listed = lambda *kinds: "\n".join(f"{n['id']} ({n['type']}, topic {draft.topic_of.get(n['id'], '?')}): {n['text']}" for n in draft.nodes.values() if n["type"] in (kinds or LETTER))
    topics = data("topics", "\n".join(f"{t['id']}: {t['name']}" for t in draft.topics))
    if choices := [c["choice"].strip() for c in proposed["choices"]][:10]:
        task = LINK + paper + data("statements", listed()) + topics + data("proposed choices", "\n".join(f"{i}. {c}" for i, c in enumerate(choices, 1)))
        orders = set(range(1, len(choices) + 1))
        draft.add_choices(choices, steps.ask("4-link", task, lambda r: [] if orders <= {c["order"] for c in r["choices"]} and all(s["id"] and s["text"] for s in _list(r.get("new_statements"))) else [f'"choices" needs one entry for each order from 1 to {len(choices)}'],
                                             should=lambda r: _statement_errors(doc, _list(r.get("new_statements"))), empty={"choices": []}))
    if items := [n["id"] for n in draft.nodes.values() if n["type"] in ("Decision", "Condition")]:
        draft.add_details(steps.ask("5-details", DETAILS + paper + data("claims", listed("Claim")) + data("items", listed("Decision", "Condition")),
                                    _each("items", items), should=lambda r: _detail_errors(doc, draft, r), empty={"items": []}))
    if silent := [n["id"] for n in draft.nodes.values() if n["reason"] and not n["reason"]["stated"]]:      # a report repeats "we did not find a stated reason", so two readers must agree
        draft.add_reasons(silent, steps.ask("5-reasons", REASONS + paper + data("items", "\n".join(f"{i}: {draft.nodes[i]['text']} (mentioned here: “{draft._quote(draft.nodes[i]['at'])}”)" for i in silent)),
                                            _each("items", silent), empty={"items": []}))

    # A second reader checks. It sees the statements and the paper, never the first reader's reasons (S5, S6).
    show = lambda name, x: data(name, json.dumps(x, ensure_ascii=False, indent=1))
    quotes, swaps, three = draft.quotes_to_check(), draft.swaps_to_check(), ("confirmed", "unclear", "rejected")
    jobs = [lambda p=quotes[i:i + 15], k=i // 15 + 1: steps.ask(f"6-meaning-{k}", MEANING + paper + show("items", p), _each("items", [x["id"] for x in p], three), empty={}, effort="low")
            for i in range(0, len(quotes), 15)] + [lambda: steps.ask("9-names", NAMES + topics, _each("names", [t["id"] for t in draft.topics]), empty={}, effort="none")]
    if draft.groups:
        groups = "\n".join(f"{g['id']}: target {g['target']}, {g['operator']} of {', '.join(g['inputs'])}" for g in draft.groups.values())
        jobs.append(lambda: steps.ask("7-groups", GROUPS + paper + data("statements", listed()) + data("groups", groups), _each("groups", draft.groups, three), empty={}, effort="low"))
    if swaps:
        jobs.append(lambda: steps.ask("8-swaps", SWAPS + paper + show("items", swaps), _each("items", [x["id"] for x in swaps], ("yes", "no")), empty={}))
    draft.apply({x["id"]: x for r in together(jobs) for key in ("items", "groups", "names") for x in r.get(key, [])})

    graph = draft.graph()
    _save(folder / "held.json", draft.held)
    if not any(n.type == "Claim" for n in graph.nodes) or not (ranking := rank_topics(graph)):
        raise NotSuitable("The manuscript could not be read well enough: no claim with a usable topic was left after the checks. See held.json for what was dropped.")
    _save(folder / "manuscript.txt", doc.text)            # only now, together with its graph: a run that stops half way must not mix two papers
    (folder / "pages.json").unlink(missing_ok=True)
    if doc.paged:
        _save(folder / "pages.json", doc.starts)          # where each page begins in that text
    _save(folder / "graph.json", graph.model_dump_json(indent=1))
    _save(folder / "check-this.md", _for_the_organiser(graph, draft))
    count = {b: sum(a.basis == b for n in graph.nodes for a in n.alternatives) for b in ("calculated", "reported", "reasoned")}
    _save(folder / "reading.json", {"graph": _mark(folder / "graph.json"), "model": model.kind.id, "host": model.kind.host, "cost": round(model.spent, 4), "seconds": round(monotonic() - began), "steps_reused": steps.reused,
                                    "pages": len(doc.pages), "words": doc.words, "statements": len(graph.nodes), "groups": len(graph.groups), "topics": len(graph.topics), "choices": len(graph.choices),
                                    "swaps": count, "held": len(draft.held), "kind_check": kind, "first_topic": graph.topic(ranking[0].topic).name})
    log(f"Done: {len(graph.nodes)} statements, {len(graph.topics)} topics, {count['calculated']} calculated swaps, {len(draft.held)} things held, ${model.spent:.3f}. Now read {folder / 'check-this.md'}.")
    return graph


# ---------- what is worth asking the model to repair ----------

def name_errors(name: str) -> list[str]:
    """R7: authors see the names before the interview."""
    found = [m[0] for m in JUDGING.finditer(name)] + re.findall(r"\d+(?:\.\d+)?%?", name)
    return [f'the topic name "{name}" must be neutral, without {", ".join(found)}: name the subject, not a result or a judgement'] if found else \
        [] if 2 <= len(name.split()) <= 12 else [f'the topic name "{name}" must have 2 to 12 words']


def _statement_errors(doc: Document, statements: list[dict]) -> list[str]:
    E = [f"{s['id']}: this quote is not in one paragraph of the paper, word for word: {s.get('quote')!r}" for s in statements if not doc.find(s.get("quote") or "")]
    return E + [f"{s['id']}: the paper does not print {', '.join(map(figure, sorted(new)))}" for s in statements if (new := numbers(s["text"]) - doc.numbers)]


def _graph_format(r: dict) -> list[str]:
    """Without these fields nothing can be done with the reply."""
    _ = [s["id"] + s["type"] + s["text"] for s in r["statements"]], [g["id"] + g["target"] + "".join(g["inputs"]) for g in r["groups"]], [t["name"] + "".join(t["statements"]) for t in r["topics"]]
    ids = [x["id"] for x in r["statements"] + r["groups"]]
    return ([] if any(s["type"] == "Claim" for s in r["statements"]) else ["there are no Claims"]) + ([] if 1 <= len(r["topics"]) <= 15 else ["there must be 3 to 15 topics"]) \
        + ([] if len(ids) == len(set(ids)) else ["every statement and group needs its own id"])


def _graph_errors(doc: Document, r: dict) -> list[str]:
    N, G, E = {s["id"]: s for s in r["statements"]}, {g["id"]: g for g in r["groups"]}, _statement_errors(doc, r["statements"])
    for s in N.values():
        E += [f"{s['id']}: type must be one of {', '.join(LETTER)}"] if s["type"] not in LETTER else []
        E += [f"{s['id']} refers to the unknown id {i}" for i in [*_list(s.get("attached_to")), *_list(s.get("against")), *_list(s.get("produced_by"))] if i not in N]
        E += [f"{s['id']}: the words for {p!r} are not in the paper" for p, q in (s.get("places") or {}).items() if q and not doc.find(q)]
    for g in G.values():
        E += [f"{g['id']} has the unknown target {g['target']}"] if g["target"] not in {**N, **G} else []
        E += [f"{g['id']} supports a {N[g['target']]['type']}; the target of a top group is a Claim"] if g["target"] in N and N[g["target"]]["type"] != "Claim" else []
        E += [f"{g['id']} has the unknown input {i}" for i in g["inputs"] if i not in N and i not in G]
        E += [f"{g['id']}: {i} is a {N[i]['type']}, which cannot be in a group; use attached_to" for i in g["inputs"] if i in N and N[i]["type"] in NEVER_IN_GROUPS]
    tops, placed = [g["target"] for g in G.values()], [i for t in r["topics"] for i in t["statements"]]
    E += [f"{c} has more than one top group; join them in one" for c in sorted({t for t in tops if t in N and tops.count(t) > 1})]
    E += [f"{s['id']} is a claim without a group: say what supports it, if the paper does" for s in N.values() if s["type"] == "Claim" and s["id"] not in tops and not s.get("against")]
    E += [f"{i} is in {placed.count(i)} topics and must be in exactly one" for i in N if placed.count(i) != 1] + [f"a topic lists the unknown id {i}" for i in placed if i not in N]
    return E + [e for t in r["topics"] for e in name_errors(t["name"])] \
        + (["there must be 3 to 15 topics"] if len(r["topics"]) < 3 else []) + ([f"{len(N)} statements are too many: keep the 45 that the claims depend on most"] if len(N) > 60 else [])


def _detail_errors(doc: Document, draft: "_Draft", r: dict) -> list[str]:
    E = []
    for x in r["items"]:
        E += [f"{x['id']}: reason_quote is not in one paragraph of the paper, word for word: {x['reason_quote']!r}"] if x.get("reason_quote") and not doc.find(x["reason_quote"]) else []
        E += [f"{x['id']}: phrase_ing must start with a verb in -ing"] if not str(x.get("phrase_ing") or "").split(" ")[0].endswith("ing") else []
        for k, s in enumerate(_list(x.get("swaps")), 1):
            try:
                draft.work_out(s)
            except WRONG as e:
                E.append(f"{x['id']}, swap {k}: {e if type(e) is ValueError else 'the calculation does not follow the format'}. Correct it, or use the basis \"reasoned\".")
    return E


# ---------- a swap, worked out by code (7.2) ----------

def _side(label: str, expression: str, unit: str, other: str) -> tuple[str, str]:
    """"A 80/98 = 81.6%" and "81.6%". Sums of whole numbers in brackets are shown worked out. Close values get the digits that tell them from the other side."""
    if re.fullmatch(r"\s*-?[\d.,]+\s*", expression):       # a printed number stays as printed
        return f"{label} {expression.strip()}{unit}", expression.strip() + unit
    x, y = calculate(expression)[0], calculate(other)[0]
    result = (figure(x) if figure(x) != figure(y) or x == y else next((r for n in range(2, 7) if (r := f"{x:,.{n}f}") != f"{y:,.{n}f}"), figure(x))) + unit
    shown = re.sub(r"^\s*100\s*\*\s*|\s*\*\s*100\s*$", "", expression) if unit == "%" else expression
    shown = re.sub(r"\s*([*/])\s*", r"\1", re.sub(r"\((\s*\d+\s*(?:[+-]\s*\d+\s*)+)\)", lambda m: str(int(calculate(m[1])[0])), shown).strip())
    return f"{label} {result}" if re.fullmatch(r"-?[\d.,]+", shown) else f"{label} {shown} = {result}", result


def recompute(c: dict, printed: set[float], behind: set[float]) -> dict:
    """The effect of a swap from its numbers. Raises ValueError, in words the model can act on, if it does not hold.
    `printed`: the numbers in the quotations given. `behind`: those of the claim and its evidence, so that nobody can compare something else."""
    sides, study, swapped = ([str(s[key]).strip() for s in c["sides"]] for key in ("name", "study", "swapped"))
    larger = str(c["claim_says_larger"]).strip()
    if len(sides) != 2 or sides[0] == sides[1] or larger not in sides:
        raise ValueError('a calculation needs two "sides" with different names, and "claim_says_larger" must repeat one of these names')
    worked = [calculate(e) for e in study + swapped]
    if strange := {n for _, used in worked for n in used} - printed - {0.0, 1.0, 100.0}:
        raise ValueError(f"these numbers are not in the quotations you gave for the calculation: {', '.join(map(figure, sorted(strange)))}")
    if other := {n for _, used in worked[:2] for n in used} - behind - {0.0, 1.0, 100.0}:
        raise ValueError(f"{', '.join(map(figure, sorted(other)))} in \"study\" is not a number of this claim or of the evidence recorded for it, so this does not work out the claim")
    values = [v for v, _ in worked]
    if values[:2] == values[2:]:
        raise ValueError("the alternative gives the same numbers as the study, so nothing was worked out")
    a, b, a2, b2 = values if larger == sides[0] else [-v for v in values]
    k = sides.index(larger)
    alone = values[1 - k] == values[3 - k] == 0            # one figure, compared with nothing
    if any(not (used & printed) - {0.0, 1.0} for i, (_, used) in enumerate(worked) if not alone or i % 2 == k):
        raise ValueError("a side of the comparison uses no number that the paper prints, so there is nothing to compare")
    size = lambda x, y: (max(abs(a), abs(b)) if alone else max(abs(x), abs(y))) or 1.0       # else relative gaps, so counts and shares can be compared
    before, after = (a - b) / size(a, b), (a2 - b2) / size(a2, b2)
    if before <= 0:
        raise ValueError(f"with the study's own numbers {larger} is not the larger side, so the calculation does not match the claim")
    effect = ("reverses" if after < -0.1 * before else "removes" if after <= 0.1 * before else "weakens" if after < 0.9 * before else "strengthens" if after > 1.1 * before else "unchanged")
    unit = str(c.get("unit") or "").strip()
    unit = "%" if "%" in unit or "percent" in unit.lower() else f" {unit}" if re.fullmatch(r"[A-Za-z° ]{1,20}", unit) else ""
    (one, x), (two, y) = (_side(s, e, unit, o) for s, e, o in zip(sides, swapped, swapped[::-1]))
    (old_one, w), (old_two, z) = (_side(s, e, unit, o) for s, e, o in zip(sides, study, study[::-1]))
    if alone:
        return {"effect": effect, "working": f"{(one, two)[k]} instead of {(w, z)[k]}", "figures": f"{(x, y)[k]} instead of {(w, z)[k]}", "before": (old_one, old_two)[k]}
    return {"effect": effect, "working": f"{one}; {two}", "figures": f"{x} and {y}", "before": f"{old_one}; {old_two}"}


# ---------- from proposals to a graph ----------

class _Draft:
    """The graph while it is checked. Whatever leaves it goes to `held` with a reason, and what depended on it is repaired.

    Statements get their ids in the order of the paper: file order settles ties later, so it must not depend on the model.
    """

    def __init__(self, doc: Document, title: tuple[int, int], raw: dict):
        self.doc, self.title, self.held, self.unsure, self.nodes, self.choices = doc, title, [], [], {}, []      # unsure: what is marked unclear, and why
        self.parts = {"title": [title], **{p: doc.part(p) for p in ("abstract", "contributions", "conclusion")}}
        self.topics = [{"id": f"W{i}", "name": str(t["name"]).strip(), "terms": [q[1].lower() for x in _list(t.get("terms")) if (q := doc.find(str(x)))]} for i, t in enumerate(raw["topics"], 1)]
        place = lambda s: doc.locate(str(s.get("quote") or "")) or (0, 0)
        new = {s["id"]: self._add(s) for s in sorted(raw["statements"], key=place)}
        self.topic_of = {new[s]: f"W{i}" for i, t in reversed(list(enumerate(raw["topics"], 1))) for s in t["statements"] if new.get(s)}      # reversed: the first topic wins
        for n in self.nodes.values():
            for key in ("produced_by", "attached_to"):
                good = [new[i] for i in n[key] if new.get(i) not in (None, n["id"]) and (key == "attached_to" or self.nodes[new[i]]["type"] == "Procedure")]
                if len(good) < len(n[key]):
                    self.hold("link", "invalid_link", n["text"], f"{key} named {n[key]}: one was held, is not in the graph or has the wrong type")
                n[key] = good
        ids = {g["id"]: f"G{k}" for k, g in enumerate(raw["groups"], 1)}
        name = lambda i: ids.get(i) or new.get(i) or f"?{i}"       # an id we do not know stays: _clean_groups() finds it and writes it down
        known = lambda g: g.get("operator") in ("AND", "OR", "JOINT")
        self.groups = {ids[g["id"]]: {"id": ids[g["id"]], "target": name(g["target"]), "operator": g["operator"] if known(g) else "JOINT", "inputs": [name(i) for i in g["inputs"]],
                                      "check": "confirmed" if known(g) and g.get("check") == "confirmed" else "unclear"} for g in raw["groups"]}
        self.odd = [{"text": str(x["text"]), "nodes": [new[i] for i in _list(x.get("statements")) if new.get(i)], "quotes": [q[1] for y in _list(x.get("quotes")) if (q := doc.find(str(y)))]}
                    for x in _list(raw.get("inconsistencies")) if isinstance(x, dict) and x.get("text")]
        self._clean_groups()
        # Links stay as first proposed: a claim whose group fails keeps them, so what stands under it is Unknown and not unimportant (spec 14).
        relation = {"Evidence": "supports", "Claim": "supports", "Condition": "sets_scope_of"}
        self.links = {(i, t): relation.get(self.nodes[i]["type"], "required_by") for g in self.groups.values() for t in [self._top(g["id"])] for i in g["inputs"] if i in self.nodes}

    def hold(self, what: str, reason: str, text: str, detail: str = "", quote: str = "") -> None:
        self.held.append({"what": what, "reason": reason, "text": text, "detail": detail} | ({"quote": quote} if quote else {}))

    def _add(self, s: dict, by_choice: bool = False) -> Optional[str]:
        """One proposed statement. Gives its id, the id of the same statement if we have it, or None if it is held."""
        text, quote, kind = str(s.get("text") or "").strip(), str(s.get("quote") or ""), s.get("type")
        at, plain = self.doc.locate(quote), lambda t: re.sub(r"\W+", "", t).lower()
        same = next((n for n in self.nodes.values() if n["type"] == kind and (plain(n["text"]) == plain(text) or by_choice and n["at"] == at)), None)
        problem = ("invalid_link", f"unknown type {kind!r}") if kind not in LETTER or not text else ("quote_not_found", "its quotation is not in the paper word for word") if not at else \
            ("number_mismatch", f"the paper does not print {', '.join(map(figure, sorted(new)))}") if (new := numbers(text) - self.doc.numbers) else ("duplicate", f"the same as: {same['text']}") if same else None
        if problem:
            self.hold("statement", problem[0], text, problem[1], quote)
            return same["id"] if problem[0] == "duplicate" else None
        id = LETTER[kind] + str(1 + max([0, *(int(i[1:]) for i in self.nodes if i[0] == LETTER[kind])]))
        against = kind in ("Evidence", "Claim") and _list(s.get("against"))
        self.nodes[id] = {"id": id, "type": kind, "subtype": s.get("subtype") or None, "text": text, "at": at, "status": s.get("status") if s.get("status") in STATUS else "reported",
                          "produced_by": _list(s.get("produced_by"))[:1] if kind == "Evidence" else [], "attached_to": against or (_list(s.get("attached_to")) if kind in NEVER_IN_GROUPS else []),
                          "facets": [f for f in _list(s.get("facets")) if f in ("framed", "designed", "carried_out", "analysed")], "places": self._places(s) if kind == "Claim" else {},
                          "passing": kind == "Claim" and s.get("passing_mention") is True, "meaning": "confirmed", "swaps": [], "reason": None, "phrase_to": None, "phrase_ing": None}
        return id

    def _places(self, s: dict) -> dict[str, tuple[int, int]]:
        """Only where the words really stand in that part of the paper (7.3)."""
        found = {p: at for p, stretch in self.parts.items() if (at := self.doc.locate(s["quote"], stretch))}
        for p, q in (s["places"] if isinstance(s.get("places"), dict) else {}).items():
            if q and p not in found:
                if at := self.doc.locate(str(q), self.parts.get(p, [])):
                    found[p] = at
                else:
                    self.hold("place", "quote_not_found", s["text"], f"said to be in the {p}, but these words are not there", str(q))
        return found

    # ---------- what the next steps add ----------

    def add_choices(self, choices: list[str], reply: dict) -> None:
        new, topics = {}, {t["id"] for t in self.topics}
        for s in _list(reply.get("new_statements")):
            if s.get("type") not in ("Decision", "Condition", "Procedure"):
                self.hold("statement", "invalid_link", str(s.get("text")), "a choice is something the researchers did or relied on, not this type", str(s.get("quote") or ""))
            elif i := self._add(s, by_choice=True):
                new[s["id"]] = i
                self.topic_of.setdefault(i, s["topic"] if s.get("topic") in topics else self._nearest(i))
        answers = {c["order"]: c for c in reply["choices"]}
        for k, text in enumerate(choices, 1):
            c = answers.get(k) or {"link": "rejected", "why": "it could not be tied to the paper"}
            quote = self.doc.find(str(c.get("quote") or "")) if c.get("link") == "stated" else None
            self.choices.append({"id": f"Q{k}", "order": k, "choice": text, "node": new.get(c.get("node"), c.get("node")), "claim": c.get("claim"), "why": c.get("why"),
                                 "link": "rejected" if c.get("link") == "rejected" else "stated" if quote else "open", "quote": quote and quote[1]})

    def work_out(self, s: dict) -> dict:
        """What code can establish about a swap. Raises ValueError if it is not what it says it is."""
        if self.nodes.get(s.get("claim"), {}).get("type") != "Claim":
            raise ValueError(f"\"claim\" must be the id of a Claim, not {s.get('claim')!r}")
        effect = s.get("effect") if s.get("effect") in EFFECTS else "unknown"
        if s.get("basis") not in ("calculated", "reported"):
            return {"basis": "reasoned", "effect": effect}
        quotes = [(str(q), self.doc.find(str(q))) for q in _list(s.get("quotes"))]
        if lost := [q for q, found in quotes if not found] or (["(none given)"] if not quotes else []):
            raise ValueError(f"these quotes are not in one paragraph of the paper, word for word: {lost}")
        quotes = [found[1] for _, found in quotes]
        if s["basis"] == "reported":
            return {"basis": "reported", "effect": effect, "quotes": quotes, "working": f"The paper reports: “{quotes[0]}”"}
        return {"basis": "calculated", "quotes": quotes, "larger": s["calculation"]["claim_says_larger"], **recompute(s["calculation"], set().union(*(numbers(q, words=True) for q in quotes)), self._behind(s["claim"]))}

    def _behind(self, claim: str) -> set[float]:
        """The numbers of a claim and of everything under it, as the statements and their quotations give them."""
        todo, seen = [claim], set()
        while todo:
            if (i := todo.pop()) not in seen:
                seen.add(i)
                todo += [a for a, t in self.links if t == i]
        return set().union(*(numbers(f"{self.nodes[i]['text']} {self._quote(self.nodes[i]['at'])}", words=True) for i in seen if i in self.nodes))

    def add_details(self, reply: dict) -> None:
        for x in reply["items"]:
            if not (n := self.nodes.get(x["id"])):
                continue
            n["phrase_to"], n["phrase_ing"] = (str(x[k]).strip().rstrip(".") if x.get(k) else None for k in ("phrase_to", "phrase_ing"))
            quote = str(x.get("reason_quote") or "")
            at = self.doc.locate(quote)
            n["reason"] = {"stated": bool(at), "at": at} if at or not quote else None         # None: we cannot tell
            if quote and not at:
                self.hold("reason", "quote_not_found", n["text"], "the reason was not found in the paper word for word", quote)
            for s in _list(x.get("swaps"))[:3]:
                if not (isinstance(s, dict) and s.get("text") and self.nodes.get(s.get("claim"), {}).get("type") == "Claim"):
                    self.hold("swap", "invalid_link", f"{n['text']} Instead: {s}", "dropped: it has no text, or it does not name a claim that we have")
                    continue
                try:
                    worked = self.work_out(s)
                except WRONG as e:
                    self.hold("swap", "quote_not_found" if "quotes are not" in str(e) else "number_mismatch", f"{n['text']} Instead: {s['text']}", f"kept only as an idea: {e}")
                    worked = {"basis": "reasoned", "effect": "unknown"}
                fair = s.get("defensible") if isinstance(s.get("defensible"), dict) and s["defensible"].get("value") in ("yes", "no", "disputed") else None
                n["swaps"].append(worked | {"text": str(s["text"]), "claim": s["claim"], "defensible": fair and {"value": fair["value"], "by": "reader", "why": str(fair.get("why") or "")}})

    def add_reasons(self, asked: list[str], reply: dict) -> None:
        found = {x["id"]: x.get("reason_quote") for x in reply["items"]}
        for i in asked:
            at = self.doc.locate(str(found.get(i) or ""))
            if i not in found or found[i]:                 # no reply, a reason, or a reason that is not in the paper word for word
                self.nodes[i]["reason"] = {"stated": True, "at": at} if at else None

    # ---------- the second reader ----------

    def quotes_to_check(self) -> list[dict]:
        out = []
        for n in self.nodes.values():
            out += [(n["id"], n["text"], n["at"])] + [(f"{n['id']}:{p}", n["text"], at) for p, at in n["places"].items() if at != n["at"]]
            out += [(f"{n['id']}:reason", f"The paper says why this was chosen, or why it holds: {n['text']}", n["reason"]["at"])] if n["reason"] and n["reason"]["stated"] else []
        return [{"id": id, "statement": text, "page": self.doc.page(at[0]), "quotation": self._quote(at)} for id, text, at in out]

    def swaps_to_check(self) -> list[dict]:
        out = [{"id": f"{n['id']}#{k}", "kind": "calculation" if s["basis"] == "calculated" else "reported", "choice": n["text"], "alternative": s["text"], "claim": self.nodes[s["claim"]]["text"],
                "effect_on_claim": s["effect"], "quotations": s["quotes"]}
               | ({"with_the_authors_choice": s["before"], "with_the_alternative": s["working"], "claim_says_larger": s["larger"]} if s["basis"] == "calculated" else {})
               for n in self.nodes.values() for k, s in enumerate(n["swaps"]) if s["basis"] != "reasoned"]
        return out + [{"id": f"X{k}", "kind": "contradiction", "text": x["text"], "quotations": x["quotes"]} for k, x in enumerate(self.odd) if len(x["quotes"]) > 1 and x["nodes"]]

    def apply(self, found: dict[str, dict]) -> None:
        """Takes over the second reader's verdicts. No verdict means that we do not know."""
        said, why = lambda id: found.get(id, {}).get("verdict", "unclear"), lambda id: str(found.get(id, {}).get("why") or "the check gave no answer")
        for n in list(self.nodes.values()):
            id, quote = n["id"], self._quote(n["at"])
            if said(id) == "rejected":
                self.hold("statement", "meaning_not_supported", n["text"], why(id), quote)
                del self.nodes[id]
                continue
            if doubts := [why(id)] * (said(id) == "unclear") + ["its quotation holds symbols, which PDF text can garble"] * has_symbols(quote):
                n["meaning"] = "unclear"
                self.unsure.append(f"{n['text']} (“{quote}”): {'; '.join(doubts)}")
            if said(id) == "confirmed" and n["status"] == "inferred":
                n["status"] = "reported"                    # the second reader found that the paper says it after all
            for p in [p for p, at in n["places"].items() if at != n["at"] and said(f"{id}:{p}") != "confirmed"]:
                self.hold("place", "meaning_not_supported", n["text"], f"in the {p}: {why(f'{id}:{p}')}", self._quote(n["places"].pop(p)))
            if n["reason"] and n["reason"]["stated"] and said(f"{id}:reason") != "confirmed":
                self.hold("reason", "meaning_not_supported", n["text"], why(f"{id}:reason"), self._quote(n["reason"]["at"]))
                n["reason"] = None
            for k, s in enumerate(n["swaps"]):
                if s["basis"] != "reasoned" and said(f"{id}#{k}") != "yes":
                    self.hold("swap", "meaning_not_supported", f"{n['text']} Instead: {s['text']}", f"kept only as an idea ({s['working']}): {why(f'{id}#{k}')}")
                    s.update(basis="reasoned", effect="unknown", working=None, figures=None)
        for id, g in self.groups.items():
            if said(id) == "rejected":
                self.hold("group", "meaning_not_supported", self._say(id), why(id))
                g["inputs"] = []
            elif said(id) == "unclear" or g["check"] == "unclear":
                g["check"] = "unclear"
                self.unsure.append(f"How a claim is supported: {self._say(id)}: {why(id)}")
            extra = {i for i in _list(found.get(id, {}).get("not_needed")) if i in g["inputs"]} if g["operator"] == "AND" else set()
            for i in extra if len(extra) < len(g["inputs"]) else ():
                g["inputs"].remove(i)
                self.links.pop((i, self._top(id)), None)
                self.hold("link", "meaning_not_supported", f"{self._say(i)} -> {self._say(self._top(id))}", f"not needed: {why(id)}")
        for t in self.topics:
            if found.get(t["id"], {}).get("neutral") is False or name_errors(t["name"]):
                old, options = t["name"], [str(found.get(t["id"], {}).get("better") or "").strip(), *(f"What the paper says about {x}" for x in t["terms"])]
                t["name"] = next((x for x in options if x and not name_errors(x)), "Another part of the study")
                self.hold("topic", "meaning_not_supported", old, f"the name was not neutral; it is now: {t['name']}")
        for k, x in enumerate(self.odd):
            if len(x["quotes"]) < 2 or not x["nodes"] or said(f"X{k}") != "yes":
                self.hold("inconsistency", "quote_not_found" if len(x["quotes"]) < 2 else "meaning_not_supported", x["text"], why(f"X{k}"))
                x["nodes"] = []
        self._clean_groups()

    # ---------- groups and loops ----------

    def _quote(self, at: tuple[int, int]) -> str:
        return self.doc.text[slice(*at)]

    def _say(self, i: str) -> str:
        g = self.groups.get(i)
        return self.nodes[i]["text"] if i in self.nodes else f"{g['operator']} of ({'; '.join(self.nodes[j]['text'] if j in self.nodes else 'an inner group' for j in g['inputs'])})" if g \
            else "a statement that was held or is not in the graph"

    def _top(self, g: str) -> str:
        for _ in self.groups:
            g = self.groups[g]["target"] if g in self.groups else g
        return g

    def _clean_groups(self) -> None:
        """Leaves only links that the format allows (6.1). Safe to run again after statements have left."""
        G, parent = self.groups, {}
        for id, g in G.items():
            keep = []
            for i in dict.fromkeys(g["inputs"]):
                n = self.nodes.get(i)
                bad = ("a group has one parent" if i in parent or i == id else "") if i in G else "it was held or is not in the graph" if not n else "it cannot support a claim" \
                    if n["type"] in NEVER_IN_GROUPS else "it speaks against another claim, and the format allows only one of the two" if n["attached_to"] else f"it is {n['status']}" if n["status"] in STATUS[3:] else "a statement cannot support itself" if i == g["target"] else ""
                if bad:
                    self.hold("link", "invalid_link", f"{self._say(i) if n else i.strip('?')} -> {self._say(g['target']) if g['target'] in self.nodes else 'an inner group'}", bad)
                    continue
                keep.append(i)
                parent |= {i: id} if i in G else {}
            g["inputs"] = keep
        for id, g in G.items():
            if id in parent:
                g["target"] = parent[id]
            elif g["target"] in G:
                G[g["target"]]["inputs"].append(id)        # its parent forgot to list it
        for lost in [i for i in G if self._top(i) not in self.nodes and G[i]["target"] in G]:
            G[lost]["target"] = "?"                        # inner groups that only have each other
        while gone := [i for i, g in G.items() if not g["inputs"] or g["target"] not in {**self.nodes, **G}]:
            for i in gone:
                if G[i]["inputs"]:
                    self.hold("group", "invalid_link", self._say(i), "what it supports was held or is not in the graph")
                del G[i]
            for g in G.values():
                g["inputs"] = [i for i in g["inputs"] if i not in gone]
        for target in self.nodes:
            if len(tops := [i for i, g in G.items() if g["target"] == target]) > 1:
                self.hold("group", "duplicate", self._say(target), "it had more than one top group; they are now joined, marked unclear, because we do not know how they combine")
                id = f"G{1 + max(int(i[1:]) for i in G)}"
                G[id] = {"id": id, "target": target, "operator": "JOINT", "inputs": tops, "check": "unclear"}
                for i in tops:
                    G[i]["target"] = id
        self._break_loop()

    def _break_loop(self) -> None:
        """Takes the weakest link out of a circle: one in an unclear group first, else the last one (6.1). Then looks again."""
        loop = _loop(Plain(groups=[Plain(**g) for g in self.groups.values()], nodes=[Plain(id=i, produced_by=(n["produced_by"] or [None])[0], attached_to=n["attached_to"]) for i, n in self.nodes.items()]))
        if not loop:
            return
        pairs = [(a, b) for a, b in zip(loop, loop[1:]) if a in self.groups or b in self.nodes]                # not a claim and its own group
        a, b = next((p for p in pairs if p[0] in self.groups and self.groups[p[0]]["check"] == "unclear"), pairs[-1])
        self.hold("link", "cycle", f"{self._say(b)} -> {self._say(self._top(a))}", "they support each other in a circle, so this link was taken out")
        for x in [self.groups[a]["inputs"]] if a in self.groups else [self.nodes[a]["produced_by"], self.nodes[a]["attached_to"]]:
            if b in x:
                x.remove(b)
        self._clean_groups()

    def _nearest(self, i: str) -> str:
        """The topic of the statement that stands closest in the paper."""
        others = [j for j in self.nodes if j in self.topic_of and j != i]
        return self.topic_of[min(others, key=lambda j: abs(self.nodes[j]["at"][0] - self.nodes[i]["at"][0]))] if others else self.topics[0]["id"]

    # ---------- the finished graph ----------

    def graph(self) -> Graph:
        N, quote = self.nodes, self._quote
        nodes = sorted(N.values(), key=lambda n: (list(LETTER).index(n["type"]), n["at"]))
        edges = {(i, r, t): 0 for (i, t), r in self.links.items() if i in N and t in N}
        for n in nodes:
            n["attached_to"], n["produced_by"] = [t for t in n["attached_to"] if t in N], [t for t in n["produced_by"] if t in N]
            edges |= {(p, "produces", n["id"]): 0 for p in n["produced_by"]}
            edges |= {((t, r, n["id"]) if (r := ATTACHED[n["type"]]) in ("uses", "answers") else (n["id"], r, t)): 0 for t in n["attached_to"]}
            for s in [s for s in n["swaps"] if s["claim"] not in N]:
                self.hold("swap", "invalid_link", f"{n['text']} Instead: {s['text']}", "the claim it acts on was held")
                n["swaps"].remove(s)
        for c in self.choices:
            if c["link"] != "rejected" and (c["node"] not in N or N.get(c["claim"], {}).get("type") != "Claim"):
                c |= {"link": "rejected", "why": "the statement or claim it was tied to was held"}
            if c["link"] == "rejected":
                self.hold("choice", "meaning_not_supported", c["choice"], c["why"] or "")
                c |= {"node": None, "claim": None}
            elif shown := [s["basis"] for s in N[c["node"]]["swaps"] if s["claim"] == c["claim"] and s["basis"] != "reasoned" and s["effect"] != "unknown"]:
                c["link"] = min(shown)                     # "calculated" before "reported"
        return Graph.model_validate({
            "title": quote(self.title), "authors": self.authors, "words": self.doc.words, "choices": self.choices, "topics": self._topics(sorted(nodes, key=lambda n: n["at"])), "groups": list(self.groups.values()),
            "edges": [{"source": s, "relation": r, "target": t} for s, r, t in edges],
            "inconsistencies": [{"text": x["text"], "nodes": found} for x in self.odd if (found := [i for i in x["nodes"] if i in N])],
            "nodes": [{**{k: n[k] for k in ("id", "type", "subtype", "text", "status", "attached_to", "phrase_to", "phrase_ing")}, "facets": self._facets(n), "places": list(n["places"]),
                       "anchors": [{"page": self.doc.page(n["at"][0]), "quote": quote(n["at"])}], "checks": {"quote_found": True, "meaning": n["meaning"]}, "passing_mention": n["passing"],
                       "alternatives": [{"effect_on": s["claim"], **{k: s.get(k) for k in ("text", "basis", "effect", "working", "figures", "defensible")}} for s in n["swaps"]],
                       "produced_by": (n["produced_by"] or [None])[0], "reason": n["reason"] and {"stated": n["reason"]["stated"], "quote": n["reason"]["at"] and quote(n["reason"]["at"])}} for n in nodes]})

    def _facets(self, n: dict) -> list[str]:
        """The table in 5.2. The model may add one, never take one away. A Concept takes those of the statements that use it."""
        base = [f for t in n["attached_to"] for f in self._facets(self.nodes[t])] if n["type"] == "Concept" else []
        return list(dict.fromkeys([*(base or FACETS[n["type"]]), *(["analysed"] if n["subtype"] in ANALYSIS.get(n["type"], ()) else []), *n["facets"]]))

    def _topics(self, by_place: list[dict]) -> list[dict]:
        members: dict[str, list[dict]] = {}
        for n in by_place:                                 # so topics and their statements follow the paper too
            members.setdefault(self.topic_of.get(n["id"]) or self._nearest(n["id"]), []).append(n)
        front, out = [x for p in ("title", "abstract", "contributions") for x in self.parts[p]], []
        main, headings = self.doc.text[:self.doc.main_end].lower(), " | ".join(h for _, h in self.doc.headings).lower()
        for k, (id, found) in enumerate(members.items(), 1):
            name, terms = next((t["name"], list(dict.fromkeys(t["terms"]))) for t in self.topics if t["id"] == id)
            early = any(self.doc.locate(x, front) for x in terms) or any(a <= n["at"][0] < b for n in found for a, b in front)
            out.append({"id": f"W{k}", "name": name, "pages": sorted({p for n in found if (p := self.doc.page(n["at"][0]))}), "nodes": [n["id"] for n in found], "mentions": sum(main.count(x) for x in terms),
                        "prominence": "front" if early else "heading" if any(x in headings for x in terms) else "body"})
        return out


# ---------- the page for the organiser, and the command ----------

def _for_the_organiser(graph: Graph, draft: _Draft) -> str:
    node, page = graph.node, lambda n: f"{f'page {p}' if (p := n.anchors[0].page) else 'page not known'}: “{n.anchors[0].quote}”"
    heads = [f"- **{c}** {node(c).text} (found in: {', '.join(node(c).places)}; {page(node(c))})" for c, w in claim_weights(graph).items() if w == "headline"]
    swaps = [f"- **{n.id}** {n.text} ({page(n)})\n  - Instead: {a.text}\n  - {'In the paper: ' + s['before'] + '. After the change, worked out by code' if a.basis == 'calculated' else 'Quotation'}: {a.working}\n"
             f"  - Effect: **{a.effect}**, on {a.effect_on}: {node(a.effect_on).text}" for n in graph.nodes
             for a, s in zip(n.alternatives, draft.nodes[n.id]["swaps"]) if a.basis != "reasoned"]
    odd = [f"- {x['text']} " + " / ".join(f"“{q}”" for q in x["quotes"]) for x in draft.odd if x["nodes"]] \
        + [f"- **{n.id}** {n.text} ({page(n)}). The reader found something in the paper that does not fit this." for n in graph.nodes if n.status == "unresolved"]
    lines = lambda found, none: "\n".join(found) or f"- {none}"
    return f"""# Check this before any interview

**{graph.title}**

An AI model read the paper. Code checked the quotations and the arithmetic, but not whether the reading is right. Please look at these points. They decide which question comes first.

## 1. Are these the main claims?

{lines(heads, "We found no main claim in the title, abstract, contributions or conclusion. Please name them.")}

## 2. Is every calculation right?

Each one says what a claim would look like after another choice. A wrong one is the error that does most harm.

{lines(swaps, "There are none.")}

## 3. What we are not sure the paper says

No question is built on these unless nothing else is left.

{lines([f"- {x}" for x in draft.unsure], "Nothing.")}

## 4. Places where the paper may contradict itself

{lines(odd, "None found.")}

## 5. What was dropped

{len(draft.held)} things. See `held.json` for each one and the reason.

## How to correct the graph

Edit `graph.json` in this folder. If this paper is already open in PaperViva, stop PaperViva and start it again afterwards. An interview that has begun keeps the old version.

- Wrong main claims: set `"claim_weights"`, for example `{{"C1": "headline", "C2": "secondary"}}`. Name every claim.
- Wrong calculation: change its `"basis"` to `"reasoned"`. It then no longer affects the order of the questions.
- A statement the paper does make: change `"meaning": "unclear"` to `"confirmed"`.
- Names missing or wrong in the list on the start page: change `"authors"`, for example `["First Last", "First Last"]`. If it is empty, authors type their name.
- When you are done: set `"reviewed_by_person"` to `true`. Reports then say that a person checked the graph.
"""


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(prog="python -m paperviva.reader", description="Read a paper (PDF) and make its graph.")
    p.add_argument("pdf", type=Path)
    p.add_argument("--to", type=Path, help="folder for the result (default: papers/<name of the file>)")
    p.add_argument("--model", choices=MODELS, default=READS_PAPERS, help=f"the AI model that reads the paper. Default: {READS_PAPERS}")
    p.add_argument("--stop", type=float, default=0.5, help="most dollars to spend on this folder, earlier runs included")
    p.add_argument("--yes", action="store_true", help="send the text without asking, and go on if the kind of paper is unclear")
    a = p.parse_args()
    folder, kind = a.to or Path("papers") / a.pdf.stem, MODELS[a.model]

    def agree(question: str) -> bool:
        try:
            return a.yes or input(f"{question} [y/N] ").strip().lower() in ("y", "yes")
        except EOFError:
            return False
    try:
        document = read_pdf(a.pdf)
        print(f"The full text of this paper will go to the company OpenRouter, which passes it to the host {kind.host}.\nThere the model {kind.id} reads it. "
              "Both are asked not to keep the text and not to train on it.")
        if not agree("Send it?"):
            print("Nothing was sent.")
            return 1
        read_paper(document, Model(a.model, log=folder / "ai-calls.jsonl", stop=a.stop), folder,
                   log=lambda line: print(line, flush=True),
                   unsure=lambda reason: agree(f"We are not sure that this is an empirical, quantitative research paper. {reason} Go on?"))
        return 0
    except (CannotRead, NotSuitable, Protected) as e:
        print(e)
    except (Unavailable, NoUsableReply) as e:
        print(f"The reading stopped: {e}\nFinished steps are saved in {folder}. Run the same command again to go on from there.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
