"""Stands in for the AI in the invented example: questions, checklists and the reading of answers come from a file.

Interviewer offers the same methods. This one can read only the example answers. Any other text counts as "the system
could not read this" (R6), which is true: no model is connected.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Optional

from .model import Asked, Checklist, Graph, Item, Move, QType, Reading, Record, Replied, ScopeEntry
from .transcript import Facts, facts

# For statements the example has no wording for. Nothing here states a fact about the paper (9.3).
PLAIN = {
    "explain": {"ask": 'In your own words, what happens in this part: "{topic}"?', "rephrase": 'How would you describe "{topic}" to a colleague?',
                "other": 'What should a reader know about "{topic}"?'},
    "justify": {"ask": 'Why was "{topic}" done the way it was?', "rephrase": 'What speaks for doing "{topic}" this way?', "other": 'What reasons were there for "{topic}"?'},
    "critique": {"ask": 'Where could "{topic}" go wrong, or what would change it?', "rephrase": 'What would you watch out for in "{topic}"?',
                 "other": 'What is the weakest point of "{topic}"?'},
}
PLAIN_PROBE = "Can you tell me more about that?"
PLAIN_ITEM = {"explain": ("Describes this part in their own words", "a description in the author's own words"),
              "justify": ("Gives a reason", "a reason"), "critique": ("Names something that could go wrong", "something that could go wrong")}


class Scripted:
    service = None                                        # nothing leaves this computer

    def __init__(self, graph: Graph, script: dict, saved: Record):
        self.graph, self.script = graph, script
        self.items = {(c.topic, c.focus): c.items for c in saved.checklists}
        self.saved = {e.turn: e.readings for e in saved.events if e.event == "replied"}

    @classmethod
    def load(cls, folder: Path) -> "Scripted":
        read = lambda name: (folder / name).read_text(encoding="utf-8")
        return cls(Graph.model_validate_json(read("graph.json")), json.loads(read("script.json")), Record.model_validate_json(read("record.json")))

    def checklists(self, wanted: list[tuple[str, str, list[QType], Iterable[Item]]], scope: list[ScopeEntry]) -> list[Checklist]:
        """One sealed checklist for each (topic, focus, types, items to keep)."""
        return [self.checklist(*w) for w in wanted]

    def checklist(self, topic: str, focus: str, types: list[QType], keep: Iterable[Item] = ()) -> Checklist:
        """Only items for the types this author may be asked, plus items they already met (V15)."""
        written = self.items.get((topic, focus)) or [
            Item(id=f"{topic}-{focus}-{y}", type=y, kind="open", text=text, label=label) for y, (text, label) in PLAIN_ITEM.items()]
        keep = {i.id: i for i in keep}
        items = [i for i in written if i.type in types or i.id in keep]
        return Checklist(topic=topic, focus=focus, items=items + [i for i in keep.values() if i not in items]).seal()

    def _entry(self, topic: str, focus: str, type: str) -> dict:
        return self.script["topics"].get(f"{topic}.{focus}", {}).get(type, {})

    def question(self, move: Move, f: Facts) -> str:
        general = self.script["general"]
        if move.topic is None:
            return general[move.move]
        if move.move == "ask_again":
            return general["ask_again"]
        if move.neutral:
            return general["neutral"]
        kind = "rephrase" if move.move == "re_ask" else move.move
        follow_up = kind == "rephrase" and f.turns[-1].asked.move == "probe"
        written = self._entry(move.topic, f.checklists[move.topic].focus, move.type)
        if kind == "probe" or follow_up:
            return general["neutral"] if follow_up else written.get("probe", PLAIN_PROBE)
        # Other words than before, also when a question is first rephrased and then disputed.
        plain, name = PLAIN[move.type], self.graph.topic(move.topic).name
        options = [x for x in (written.get(kind), *(plain[k].format(topic=name) for k in (kind, "ask", "rephrase", "other"))) if x]
        return next((x for x in options if x not in [t.asked.text for t in f.turns]), options[0])

    def first_questions(self, topic: str, focus: str, types: list[QType]) -> list[dict]:
        """For the organiser: what each type would ask first."""
        ask = lambda y: self._entry(topic, focus, y).get("ask") or PLAIN[y]["ask"].format(topic=self.graph.topic(topic).name)
        return [{"type": y, "text": ask(y)} for y in types]

    def example(self, record: Record) -> Optional[dict]:
        """An example reply to the question on the screen, if there is one."""
        f = facts(record)
        found = self._example(f.waiting, f) if f.waiting else None
        return {"text": found["text"], "reply": found.get("kind", "answer")} if found else None

    def _example(self, asked: Asked, f: Facts) -> Optional[dict]:
        if asked.topic is None:
            return None
        kind = "rephrase" if asked.move == "re_ask" else asked.move
        return self._entry(asked.topic, f.checklists[asked.topic].focus, asked.type).get("examples", {}).get(kind)

    def read(self, record: Record, text: str, as_answer: bool = False) -> Optional[Replied]:
        """The reply with its readings. None: it could not be read."""
        f = facts(record)
        asked, flat = f.waiting, lambda s: " ".join(s.split())
        if asked.topic is None:
            return Replied(turn=asked.turn, reply="answer", text=text)
        examples = self._entry(asked.topic, f.checklists[asked.topic].focus, asked.type).get("examples", {})
        found = next((e for e in [self._example(asked, f), *examples.values()] if e and flat(e["text"]) == flat(text)), None)
        if found is None or found.get("unreadable") or "kind" in found:
            return None
        readings = self.saved[found["from_record"]] if "from_record" in found else [Reading.model_validate(r) for r in found["readings"]]
        return Replied(turn=asked.turn, reply="answer", text=text, readings=readings)
