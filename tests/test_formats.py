"""Step 1: the shared formats, the worked example, and the plain facts read from it."""
import copy
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from paperviva.model import Checklist, Graph, Record
from paperviva.transcript import facts

EX = Path(__file__).parent.parent / "examples" / "workflow"
RAW = json.loads((EX / "graph.json").read_text(encoding="utf-8"))


def load_graph():
    return Graph.model_validate_json((EX / "graph.json").read_text(encoding="utf-8"))


def load_record():
    return Record.model_validate_json((EX / "record.json").read_text(encoding="utf-8"))


def test_example_loads_and_survives_a_round_trip():
    for o in (load_graph(), load_record()):
        assert type(o).model_validate_json(o.model_dump_json()) == o


def test_every_quotation_is_in_the_manuscript():
    text = " ".join((EX / "manuscript.txt").read_text(encoding="utf-8").split())
    for n in load_graph().nodes:
        assert n.anchors and all(a.quote in text for a in n.anchors), n.id


def test_every_answer_quotation_is_in_the_answer():
    for e in load_record().events:
        for r in getattr(e, "readings", []):
            assert r.quote is None or r.quote in e.text


def broken(change):
    d = copy.deepcopy(RAW)
    change(d)
    return d


@pytest.mark.parametrize("change, message", [
    (lambda d: d["groups"][0]["inputs"].append("NOPE"), "unknown input"),
    (lambda d: d["groups"][0]["inputs"].append("L1"), "cannot be in a group"),
    (lambda d: d["groups"].append({"id": "G9", "target": "C1", "operator": "OR", "inputs": ["E1"]}), "more than one top group"),
    (lambda d: (d["groups"][0]["inputs"].append("C2"), d["groups"][1]["inputs"].append("C1")), "loop"),
    (lambda d: d["nodes"][0].update(id="C2"), "used twice"),
    (lambda d: d["topics"][0]["nodes"].append("E1"), "more than one topic"),
    (lambda d: d["topics"][2]["nodes"].remove("E1"), "in no topic"),
    (lambda d: d["nodes"][2]["alternatives"][0].update(effect_on="E1"), "must act on a Claim"),
    (lambda d: d["nodes"][0].update(produced_by="T1"), "produced_by"),
    (lambda d: d["nodes"][0]["checks"].update(meaning="rejected"), "held"),
    (lambda d: d["nodes"][0].update(colour="red"), "Extra inputs"),
])
def test_a_broken_graph_is_refused(change, message):
    with pytest.raises(ValidationError, match=message):
        Graph.model_validate(broken(change))


def test_a_sealed_checklist_shows_any_change():
    c = load_record().checklists[0]
    assert c.intact()
    d = c.model_dump()
    d["items"][0]["text"] = "Something easier"
    assert not Checklist.model_validate(d).intact()


def test_facts_of_the_example():
    f = facts(load_record())
    assert [t.counted for t in f.turns] == [True, True, False, True, True, True, True, False]
    assert f.used == 6 and set(f.scope) == {"W1", "W3"} and f.left == {"W4": 8}
    assert f.missing("W3", "explain") == ["V5"] and f.missing("W1", "justify") == []
    assert f.closed.reason == "nothing_left" and f.waiting is None
