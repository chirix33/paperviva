"""Importance (spec 6, 7, 8.2, 9.1) and rulings I1-I12."""
import itertools
import json
import random
import time
from pathlib import Path

import pytest

from paperviva.importance import claim_weights, explain, rank_topics, statement_importance
from paperviva.model import Graph, Record, ScopeEntry, Settings

EX = Path(__file__).parent.parent / "examples" / "workflow"
OFF = {"max_questions": 15}


# ---------- small graphs ----------

def example(change=None):
    d = json.loads((EX / "graph.json").read_text(encoding="utf-8"))
    if change:
        change({n["id"]: n for n in d["nodes"]}, d)
    return Graph.model_validate(d)


def noor():
    return Record.model_validate_json((EX / "record.json").read_text(encoding="utf-8"))


TYPE = {"C": "Claim", "D": "Decision", "E": "Evidence", "T": "Procedure", "K": "Condition", "L": "Limitation",
        "N": "Concept", "Q": "Question"}


def node(id, **more):
    if more.pop("unclear", False):
        more["checks"] = {"meaning": "unclear"}
    return {"id": id, "type": TYPE[id[0]], "facets": ["analysed"], "text": f"Statement {id}.", **more}


def swap(effect="reverses", on="C1", basis="calculated", defensible=None, **more):
    judged = {"value": defensible, "by": "reader", "why": "-"} if defensible else None
    return {"text": "The other way.", "basis": basis, "effect_on": on, "effect": effect, "defensible": judged, **more}


def top(id, operator, *inputs, target="C1", **more):
    return {"id": id, "target": target, "operator": operator, "inputs": list(inputs), **more}


def make(nodes, groups=(), topics=None, weights=None, **more):
    """One topic for each statement unless topics says otherwise. C1 is the headline unless weights says otherwise."""
    nodes = [node(n) if isinstance(n, str) else n for n in nodes]
    ids = [n["id"] for n in nodes]
    topics = topics or {f"W{i}": [i] for i in ids}
    topics = [{"id": k, "name": k, **(v if isinstance(v, dict) else {"nodes": v})} for k, v in topics.items()]
    if weights is None:
        weights = {i: "headline" if i == "C1" else "secondary" for i in ids if i[0] == "C"}
    return Graph.model_validate({"title": "t", "words": 1000, "nodes": nodes, "groups": list(groups), "topics": topics,
                                 "claim_weights": weights, **more})


def effects(g, claim="C1"):
    return {k: v.effects[claim] for k, v in statement_importance(g).items()}


def tiers(g):
    return {k: v.tier for k, v in statement_importance(g).items()}


def scope(**roles):
    return [ScopeEntry(topic=t, roles=r.split()) for t, r in roles.items()]


def by_topic(g, *args):
    return {t.topic: t for t in rank_topics(g, *args)}


# ---------- the worked example ----------

def test_the_tiers_of_7_4_and_their_reasons():
    g = example()
    assert {t.topic: t.tier for t in rank_topics(g)} == {"W1": "P1", "W2": "P1", "W3": "P1", "W4": "P2"}
    s = statement_importance(g)
    assert s["D1"].effects == {"C1": "Critical", "C2": "Contextual"} and s["D1"].flips
    assert s["K1"].effects == s["T1"].effects == {"C1": "Critical", "C2": "Critical"}
    assert (s["E3"].tier, s["C2"].tier, s["L1"].tier) == ("P2", "P2", "P2")
    assert explain(g, "D1") == ["Without this, the headline claim C1 has no support.",
                                "Changing it reverses C1: A 80/98 = 81.6%; B 72/80 = 90%.", "Its tier is P1."]


def test_noors_ranking_is_exactly_the_stored_one():
    r = noor()
    assert rank_topics(example(), r.scope, r.settings) == r.ranking


def test_noors_ranking_after_not_my_part():
    r = noor()
    changed = next(e for e in r.events if e.event == "scope_changed")
    now = [e for e in r.scope if e.topic != "W4"] + [changed.entry]
    assert rank_topics(example(), now, r.settings) == changed.ranking


def test_swapping_d1_reverses_c1_even_when_no_group_contains_it():
    g = example(lambda n, d: d["groups"][0]["inputs"].remove("D1"))
    s = statement_importance(g)["D1"]
    assert (s.effects["C1"], s.tier, s.flips) == ("Critical", "P1", True)
    assert explain(g, "D1")[0].startswith("Changing it reverses C1")


# ---------- groups (6.1, 6.3) ----------

@pytest.mark.parametrize("operator, expected", [("AND", "Critical"), ("OR", "Supporting"), ("JOINT", "Supporting")])
def test_operators(operator, expected):
    got = effects(make(["C1", "E1", "E2", "E9"], [top("G1", operator, "E1", "E2")]))
    assert got == {"C1": "Critical", "E1": expected, "E2": expected, "E9": "Contextual"}


@pytest.mark.parametrize("operator", ["AND", "OR", "JOINT"])
def test_a_group_with_one_input_needs_it(operator):
    assert effects(make(["C1", "E1"], [top("G1", operator, "E1")]))["E1"] == "Critical"


def test_an_independent_audit_makes_e1_supporting():
    """7.1: with an audit as a second route, E1 becomes supporting. The counting rule is still critical."""
    def add_audit(n, d):
        d["nodes"].append(node("E5", text="An audit of the same tasks."))
        d["topics"][2]["nodes"].append("E5")
        d["groups"][0]["inputs"] = ["D1", "K1", "G1a"]
        d["groups"].append(top("G1a", "OR", "G1b", "E5", target="G1"))
        d["groups"].append(top("G1b", "AND", "E1", "E2", target="G1a"))
    got = effects(example(add_audit))
    assert (got["E1"], got["E2"], got["E5"], got["D1"], got["T1"]) == (*["Supporting"] * 3, "Critical", "Supporting")


def test_two_routes_from_one_procedure_are_one_route():
    """Either result is enough, but both are lost with the Procedure."""
    g = make(["C1", "T1", *[node(e, produced_by="T1") for e in ("E1", "E2")]], [top("G1", "OR", "E1", "E2")])
    assert effects(g) == {"C1": "Critical", "T1": "Critical", "E1": "Supporting", "E2": "Supporting"}


def test_wards_are_supporting_and_the_fieldwork_is_critical():
    """Section 13, interview study."""
    wards = [node(f"E{i}", produced_by="T1") for i in (1, 2, 3)]
    g = make(["C1", "D1", "T1", *wards], [top("G1", "AND", "D1", "G2"), top("G2", "JOINT", "E1", "E2", "E3", target="G1")])
    assert tiers(g) == {"C1": "P1", "D1": "P1", "T1": "P1", "E1": "P2", "E2": "P2", "E3": "P2"}


def test_importance_passes_through_a_claim_in_the_middle():
    g = make(["C1", "C2", "K1", "E1"], [top("G1", "AND", "C2", "K1"), top("G2", "AND", "E1", target="C2")])
    assert effects(g) == {"C1": "Critical", "C2": "Critical", "K1": "Critical", "E1": "Critical"}


# ---------- uncertain items (6.3, 7.1) ----------

def test_one_uncertain_input_changes_only_its_own_tier():
    sure = make(["C1", *[f"E{i}" for i in range(1, 7)], "K1"], [top("G1", "AND", *[f"E{i}" for i in range(1, 7)], "K1")])
    unsure = make(["C1", *[f"E{i}" for i in range(1, 7)], node("K1", unclear=True)], sure.model_dump()["groups"])
    assert tiers(unsure) == {**tiers(sure), "K1": "Unknown"}


@pytest.mark.parametrize("more", [{"unclear": True}, {"status": "inferred"}])
def test_both_kinds_of_doubtful_statement(more):
    assert effects(make(["C1", node("E1", **more), "E2"], [top("G1", "AND", "E1", "E2")]))["E1"] == "Unknown"


def test_critical_only_in_some_cases_is_unknown():
    g = make(["C1", "E1", node("E2", unclear=True)], [top("G1", "OR", "E1", "E2")])
    assert effects(g)["E1"] == "Unknown"        # needed if E2 is not there, not needed if it is


def test_an_unclear_group_hides_what_is_under_it_and_nothing_else():
    g = make(["C1", "E1", "E2"], [top("G1", "AND", "E1", "G2"), top("G2", "AND", "E2", target="G1", check="unclear")])
    assert effects(g) == {"C1": "Critical", "E1": "Critical", "E2": "Unknown"}


def test_a_claim_without_recorded_support_is_uncertain_only_for_claims_that_rely_on_it():
    g = make(["C1", "C2", "E1"], [top("G1", "AND", "C2", "E1")])
    s = statement_importance(g)
    assert s["C2"].effects == {"C1": "Unknown", "C2": "Critical"} and s["C2"].tier == "P2"
    assert s["E1"].effects["C1"] == "Critical"


def test_a_claim_with_no_group_leaves_linked_statements_unknown():
    edges = [{"source": "E1", "relation": "supports", "target": "C1"}]
    g = make(["C1", node("E1", produced_by="T1"), "T1", "E2"], edges=edges)
    assert tiers(g) == {"C1": "P1", "E1": "Unknown", "T1": "Unknown", "E2": "P4"}
    grouped = make(["C1", "E1", "E2"], [top("G1", "AND", "E2")], edges=edges)
    assert effects(grouped)["E1"] == "Contextual"           # the group says what C1 needs


def test_supporting_must_hold_whether_or_not_the_uncertain_item_needs_its_inputs():
    """T1 is behind the doubtful E1 (needed) and the sure E2 (one of two). Is C1 lost without T1? Only if E1 is real."""
    nodes = ["C1", "T1", node("E1", unclear=True, produced_by="T1"), node("E2", produced_by="T1"), "E3"]
    g = make(nodes, [top("G1", "AND", "E1", "G2"), top("G2", "JOINT", "E2", "E3", target="G1")])
    assert effects(g)["T1"] == "Unknown" and effects(g)["E3"] == "Supporting"


@pytest.mark.parametrize("count, expected", [(15, "Critical"), (16, "Unknown")])
def test_more_than_15_uncertain_items(count, expected):
    doubtful = [node(f"E{i}", unclear=True) for i in range(1, count + 1)]
    g = make(["C1", "D1", "D2", *doubtful], [top("G1", "AND", "D1", *[n["id"] for n in doubtful])])
    got = effects(g)
    assert (got["D1"], got["C1"], got["D2"]) == (expected, "Critical", "Contextual")


# ---------- rulings ----------

def test_i1_an_uncertain_statement_stays_unknown_whatever_its_swap_does():
    g = make(["C1", "E1", node("D1", unclear=True, alternatives=[swap()], removal_results=[
        {"claim": "C1", "effect": "Critical", "basis": "reported"}])], [top("G1", "AND", "D1", "E1")])
    s = statement_importance(g)["D1"]
    assert (s.tier, s.effects["C1"]) == ("Unknown", "Unknown")


def test_i2_a_removal_result_replaces_the_rule_and_a_swap_only_raises_it():
    def one(effect, *swaps):
        result = {"claim": "C1", "effect": effect, "basis": "reported"}
        g = make(["C1", "E1", node("D1", removal_results=[result], alternatives=list(swaps))], [top("G1", "AND", "D1", "E1")])
        return effects(g)["D1"]
    assert [one("Contextual"), one("Supporting"), one("Critical")] == ["Contextual", "Supporting", "Critical"]
    assert one("Supporting", swap("reverses")) == "Critical"
    assert one("Contextual", swap("weakens")) == "Supporting"
    assert one("Critical", swap("weakens")) == one("Critical", swap("unchanged")) == "Critical"


def test_i2_a_known_loss_of_evidence_passes_to_its_procedure():
    strongest = node("E1", produced_by="T1", removal_results=[{"claim": "C1", "effect": "Critical", "basis": "reported"}])
    g = make(["C1", "T1", strongest, "E2", "E3"], [top("G1", "JOINT", "E1", "E2", "E3")])
    assert effects(g) == {"C1": "Critical", "T1": "Critical", "E1": "Critical", "E2": "Supporting", "E3": "Supporting"}
    unsure = make(["C1", "T1", {**strongest, "checks": {"meaning": "unclear"}}, "E2", "E3"], [top("G1", "JOINT", "E1", "E2", "E3")])
    assert effects(unsure)["T1"] == "Unknown"


@pytest.mark.parametrize("a, effect, tier", [
    (swap("reverses"), "Critical", "P1"), (swap("removes", basis="reported"), "Critical", "P1"),
    (swap("reverses", defensible="disputed"), "Critical", "P1"), (swap("weakens"), "Supporting", "P2"),
    (swap("reverses", defensible="no"), "Contextual", "P4"), (swap("reverses", basis="reasoned"), "Contextual", "P4"),
    (swap("strengthens"), "Contextual", "P4"), (swap("unchanged"), "Contextual", "P4"), (swap("unknown"), "Contextual", "P4"),
])
def test_i3_swaps_that_count(a, effect, tier):
    g = make(["C1", "E1", node("D1", alternatives=[a])], [top("G1", "AND", "E1")])
    s = statement_importance(g)["D1"]
    assert (s.effects["C1"], s.tier, s.flips) == (effect, tier, tier == "P1")


def test_i3_weakens_raises_unknown_but_does_not_lower_critical():
    g = make(["C1", node("D1", alternatives=[swap("weakens")]), node("D2", alternatives=[swap("weakens")])],
             [top("G1", "AND", "D1", "G2"), top("G2", "AND", "D2", target="G1", check="unclear")])
    assert effects(g) == {"C1": "Critical", "D1": "Critical", "D2": "Supporting"}


@pytest.mark.parametrize("status", ["hypothetical", "unresolved"])
def test_i4_statements_that_never_count(status):
    d2 = node("D2", status=status, alternatives=[swap()])
    choice = {"id": "X1", "order": 1, "choice": "-", "link": "open", "node": "D2", "claim": "C1"}
    g = make(["C1", "E1", "E2", d2, node("C2", status=status, places=["title"])], [top("G1", "AND", "E1")],
             {"W1": ["C1", "E1"], "W2": ["D2", "E2"], "W3": ["C2"]}, choices=[choice])
    assert tiers(g)["D2"] == "P4"
    assert [(t.topic, t.tier, t.focus) for t in rank_topics(g)] == [("W1", "P1", "C1"), ("W2", "P4", "E2")]
    assert "C2" not in claim_weights(g.model_copy(update={"claim_weights": None}))


def test_i5_attached_statements():
    nodes = ["C1", "C2", "D9", node("E1", unclear=True), node("L1", attached_to=["C1", "C2"]), node("L2", attached_to=["C2"]),
             node("L3", attached_to=["D9"]), node("L4", attached_to=["E1"]), "L5", node("N1", attached_to=["L2"]),
             node("E2", attached_to=["C1"])]
    g = make(nodes, [top("G1", "AND", "E1")])
    got = tiers(g)
    assert {k: got[k] for k in ("L1", "L2", "L3", "L4", "L5", "N1", "E2")} == {
        "L1": "P2", "L2": "P3", "L3": "P4", "L4": "Unknown", "L5": "P4", "N1": "P4", "E2": "P2"}
    assert set(statement_importance(g)["L1"].effects.values()) == {"Contextual"}


def test_i5_an_attached_statement_is_not_critical_even_with_a_swap():
    g = make(["C1", node("K1", attached_to=["C1"], alternatives=[swap()])])
    s = statement_importance(g)["K1"]
    assert (s.tier, s.effects["C1"]) == ("P2", "Contextual")


def test_i6_headline_claims():
    def weights(**more):
        places = {"C1": ["abstract"], "C2": ["title", "abstract"], "C3": [], "C4": ["abstract", "abstract"],
                  "C5": ["conclusion"], "C6": ["abstract", "abstract"]}
        nodes = [node(c, places=p, passing_mention=c in ("C5", "C6")) for c, p in places.items()]
        return claim_weights(make(nodes).model_copy(update={"claim_weights": None, **more}))
    assert weights() == {"C1": "headline", "C2": "headline", "C3": "secondary", "C4": "headline", "C5": "minor", "C6": "minor"}
    assert weights(claim_weights={"C3": "headline"}) == {"C3": "headline"}


def test_a_hypothetical_claim_gives_no_tier_even_if_it_was_given_a_weight():
    g = make([node("C1", status="hypothetical"), node("D1", alternatives=[swap()])])
    assert tiers(g) == {"C1": "P4", "D1": "P4"}


def test_i7_tier_and_place_of_a_topic():
    choice = {"id": "X1", "order": 1, "choice": "-", "link": "open", "node": "D1", "claim": "C1"}
    g = make(["C1", "C2", "D1", "E1", "E2", node("E3", unclear=True), "E4"], [top("G1", "AND", "E1")],
             {"W1": ["E2", "C2", "D1"], "W2": ["C1", "E1"], "W3": {"nodes": ["E3", "E4"], "prominence": "heading"}},
             choices=[choice])
    got = by_topic(g)
    assert (got["W1"].tier, got["W1"].placed, got["W1"].focus) == ("P2", 1, "D1")     # P2 from C2, placed 1 by the open choice
    assert (got["W3"].tier, got["W3"].placed) == ("Unknown", 3)                       # Unknown beats P4


@pytest.mark.parametrize("prominence, placed", [("front", 2), ("heading", 3), ("body", 4)])
def test_unknown_is_placed_by_prominence(prominence, placed):
    g = make(["C1", node("E1", unclear=True)], topics={"W1": ["C1"], "W2": {"nodes": ["E1"], "prominence": prominence}})
    assert (by_topic(g)["W2"].tier, by_topic(g)["W2"].placed) == ("Unknown", placed)


def test_i8_focus():
    groups = [top("G1", "AND", "E1", "D1", "D2")]
    g = make(["C1", "E1", "D1", node("D2", alternatives=[swap()]), "D3"], groups, {"W0": ["C1"], "W1": ["E1", "D3", "D1", "D2"]})
    assert by_topic(g)["W1"].focus == "D2"                  # all P1 but D3; D2 has the swap
    g = make(["C1", "E1", "D1", "D2", "D3"], groups, {"W0": ["C1"], "W1": ["E1", "D3", "D1", "D2"]})
    assert by_topic(g)["W1"].focus == "D1"                  # then order in the topic
    g = make(["C1", "E1", "D3"], [top("G1", "AND", "E1")], {"W0": ["C1"], "W1": ["E1", "D3"]})
    t = by_topic(g)["W1"]
    assert (t.focus, t.tier) == ("D3", "P1")                # Evidence only if nothing else is left


@pytest.mark.parametrize("doubt", [{"unclear": True}, {"status": "inferred"}])
def test_i8_a_doubtful_statement_is_chosen_last(doubt):
    """The doubtful D1 sits in a prominent topic, so it is placed above D2 (P3). It is still not the focus."""
    d1, groups = node("D1", **doubt), [top("G1", "AND", "E1"), top("G2", "OR", "D2", "D3", target="C2")]

    def topic(*ids):
        nodes = ["C1", "C2", d1, "D2", "D3", "E1", node("E2", **doubt), "N1"]
        rest = [i for i in ("C1", "C2", "D1", "D2", "D3", "E1", "E2", "N1") if i not in ids]
        return by_topic(make(nodes, groups, {"W0": rest, "W1": {"nodes": ids, "prominence": "front"}}))["W1"]
    assert (topic("D1", "D2").focus, topic("D1", "D2").placed) == ("D2", 2)
    assert (topic("D1", "E1").focus, topic("D1", "N1").focus) == ("E1", "N1")       # sure beats doubtful
    assert topic("E2", "D1").focus == "D1"                                          # among doubtful ones, Evidence is last
    assert (topic("D1").focus, topic("D1").tier) == ("D1", "Unknown")               # nothing else is left


def test_i9_never_moves_from_sure_evidence_to_a_doubtful_procedure():
    g = make(["C1", node("E1", produced_by="T1"), node("T1", unclear=True)], [top("G1", "AND", "E1")],
             {"W0": ["C1"], "W1": ["E1"], "W2": ["T1"]})
    t = by_topic(g, scope(W1="analysed"))["W1"]
    assert (t.focus, t.ask_how_obtained) == ("E1", True)


def fieldwork(**more):
    """E1 and E2 sit in their own topics; the Procedure behind both is in W3."""
    nodes = ["C1", node("E1", facets=["carried_out", "analysed"], produced_by="T1"),
             node("E2", facets=["carried_out"], produced_by="T1"), node("T1", facets=["carried_out"]), "E3"]
    return make(nodes, [top("G1", "AND", "E1", "G2"), top("G2", "JOINT", "E2", "E3", target="G1")],
                {"W0": ["C1"], "W1": ["E1"], "W2": ["E2"], "W3": ["T1"], "W4": ["E3"]}, **more)


def test_i9_the_procedure_becomes_the_focus_once():
    got = by_topic(fieldwork(), scope(W1="carried_out", W2="carried_out"))
    assert (got["W1"].focus, got["W1"].ask_how_obtained, got["W1"].tier) == ("T1", False, "P1")
    assert (got["W2"].focus, got["W2"].ask_how_obtained, got["W2"].types) == ("E2", True, ["explain", "justify", "critique"])


@pytest.mark.parametrize("roles", [
    {"W1": "analysed"},                                     # the role does not match the Procedure
    {"W1": "wrote"}, {"W1": "supervised"},                  # "any statement in that topic" stops at the topic
    {"W1": "carried_out", "W3": ""},                        # the author said the Procedure's topic is not their part
    {"W1": "carried_out", "W3": "carried_out"},             # it is already the focus of its own topic
])
def test_i9_otherwise_ask_how_the_evidence_was_obtained(roles):
    t = by_topic(fieldwork(), scope(**roles))["W1"]
    assert (t.focus, t.ask_how_obtained) == ("E1", True)


def test_i9_evidence_with_no_procedure():
    assert by_topic(fieldwork())["W4"].ask_how_obtained


ALL3 = ["explain", "justify", "critique"]


@pytest.mark.parametrize("id, roles, types", [
    ("D1", "analysed", ALL3), ("T1", "analysed", ALL3), ("E1", "analysed", ALL3),
    ("K1", "analysed", ["explain", "critique", "justify"]), ("C1", "analysed", ["critique", "justify", "explain"]),
    ("L1", "analysed", ["critique", "justify", "explain"]), ("Q1", "analysed", ["justify", "critique", "explain"]),
    ("N1", "analysed", ["explain"]), ("D1", "supervised", ["justify", "critique"]), ("C1", "supervised", ["critique", "justify"]),
    ("D1", "wrote", ["explain"]), ("D1", "wrote supervised", ALL3), ("D1", "wrote designed", ["explain"]),
    ("D1", "designed", None), ("D1", "reviewed", None), ("D1", "", None), ("N1", "supervised", None),
])
def test_i10_types(id, roles, types):
    got = rank_topics(make([id]), [ScopeEntry(topic=f"W{id}", roles=roles.split())])
    assert (got[0].types if got else None) == types


def test_i10_reviewed_only_if_the_author_chose_to_discuss_it():
    got = rank_topics(make(["D1"]), [ScopeEntry(topic="WD1", roles=["reviewed"], discuss=True)])
    assert got[0].types == ["explain"]


@pytest.mark.parametrize("a, first_two", [
    (swap("unchanged"), ["explain", "critique"]), (swap(defensible="no"), ["explain", "justify"]),
    (swap(basis="reasoned"), ["explain", "justify"])])
def test_i10_a_known_swap_moves_critique_forward(a, first_two):
    g = make(["C1", node("D1", alternatives=[a])])
    assert by_topic(g)["WD1"].types[:2] == first_two


def test_i10_a_swap_changes_the_order_of_a_decision_only():
    g = make(["C1", node("T1", alternatives=[swap()]), node("C2", alternatives=[swap()])])
    assert (by_topic(g)["WT1"].types, by_topic(g)["WC2"].types) == (ALL3, ["critique", "justify", "explain"])


@pytest.mark.parametrize("claim, placed", [("C1", 1), ("C2", 2), ("C3", 3)])
def test_i11_an_open_choice_earns_no_tier(claim, placed):
    choice = {"id": "X1", "order": 1, "choice": "-", "link": "open", "node": "D1", "claim": claim}
    weights = {"C1": "headline", "C2": "secondary", "C3": "minor"}
    g = make(["C1", "C2", "C3", "D1", "E1"], [top("G1", "AND", "E1")], weights=weights, choices=[choice])
    s = statement_importance(g)["D1"]
    assert (s.tier, s.placed, s.choice) == ("Unknown", placed, "X1")
    assert set(s.effects.values()) == {"Contextual"}
    assert "stays Unknown" in " ".join(explain(g, "D1"))


def test_i11_a_choice_leaves_an_earned_tier_alone_and_a_stated_one_is_placed_like_an_open_one():
    def choice(node, link):
        return {"id": f"X{node}", "order": 1, "choice": "-", "link": link, "node": node, "claim": "C1"}
    g = make(["C1", "D1", "D2", "D3"], [top("G1", "JOINT", "D1", "D3")],
             choices=[choice("D1", "open"), choice("D2", "stated"), choice("D3", "rejected")])
    s = statement_importance(g)
    assert [(s[d].tier, s[d].placed, s[d].choice) for d in ("D1", "D2", "D3")] == [("P2", 2, "XD1"), ("Unknown", 1, "XD2"), ("P2", 2, None)]


def test_i11_the_reason_says_what_the_paper_settles():
    told = {}
    for link in ("open", "stated"):
        c = {"id": "X1", "order": 1, "choice": "-", "link": link, "node": "D1", "claim": "C1"}
        told[link] = " ".join(explain(make(["C1", "D1"], choices=[c]), "D1"))
    assert "does not settle" in told["open"] and "says the claim relies on it" in told["stated"]


def test_i11_an_open_choice_also_places_a_statement_that_was_already_unknown():
    choice = {"id": "X1", "order": 1, "choice": "-", "link": "open", "node": "D1", "claim": "C1"}
    s = statement_importance(make(["C1", node("D1", unclear=True)], choices=[choice]))["D1"]
    assert (s.tier, s.placed) == ("Unknown", 1)


def test_order_within_a_tier():
    """7.3: swap, then checked choice in its order, then number of critical claims, then prominence, then paper order."""
    choices = [{"id": f"X{o}", "order": o, "choice": "-", "link": "stated", "node": n, "claim": "C1"} for n, o in (("D2", 2), ("D3", 1))]
    g = make(["C1", "C2", "D1", "D2", "D3", "D4", "D5", "D6", node("D7", alternatives=[swap()])],
             [top("G1", "AND", *[f"D{i}" for i in range(1, 8)]), top("G2", "AND", "D4", target="C2")],
             {"W0": ["C1", "C2"], **{f"W{i}": {"nodes": [f"D{i}"], "prominence": "front" if i == 6 else "body"} for i in range(1, 8)}},
             choices=choices)
    assert [t.topic for t in rank_topics(g)] == ["W7", "W3", "W2", "W0", "W4", "W6", "W1", "W5"]


def test_results_cited_from_other_papers_drop_one_tier():
    g = make(["C1", node("E1", subtype="citation"), "E2"], [top("G1", "AND", "E1", "E2")])
    assert (tiers(g)["E1"], tiers(g)["E2"], effects(g)["E1"]) == ("P2", "P1", "Critical")


def test_i12_switches():
    r, g = noor(), example(lambda n, d: d["topics"][3].update(prominence="front", mentions=9))
    normal = by_topic(g, r.scope, Settings(**OFF))
    off = rank_topics(g, r.scope, Settings(**OFF, importance=False))
    assert [t.topic for t in off] == ["W4", "W3", "W1"] and {t.topic: t for t in off} == normal
    no_choices = by_topic(g, None, Settings(**OFF, choices=False))
    assert all(t.choice is None for t in no_choices.values())
    everything = by_topic(g, r.scope, Settings(**OFF, role_matching=False))
    assert set(everything) == {"W1", "W3", "W4"}            # W2 is still not their part
    only_wrote = scope(W2="wrote")
    assert by_topic(g, only_wrote)["W2"].types == ["explain"]
    assert by_topic(g, only_wrote, Settings(**OFF, role_matching=False))["W2"].types == ["explain", "critique", "justify"]


def test_i12_open_choice_is_ignored_when_choices_are_off():
    choice = {"id": "X1", "order": 1, "choice": "-", "link": "open", "node": "D1", "claim": "C1"}
    g = make(["C1", "D1"], choices=[choice])
    assert statement_importance(g, Settings(**OFF, choices=False))["D1"].tier == "P4"


def test_a_scope_for_a_topic_that_does_not_exist_is_refused():
    with pytest.raises(ValueError, match="W9"):
        rank_topics(example(), scope(W9="designed"))


def test_every_statement_gets_an_explanation_without_gaps():
    for g in [example(), fieldwork(), *(random_graph(random.Random(s)) for s in range(40))]:
        for n in g.nodes:
            lines = explain(g, n.id)
            assert lines and all(x[0].isupper() and x.endswith(".") and "None" not in x for x in lines)


def test_the_explanation_says_what_the_effect_is():
    """Each sentence in full, next to the effect it explains."""
    def says(g, x, effect, *sentences):
        assert (statement_importance(g)[x].effects.get("C1"), explain(g, x)) == (effect, list(sentences))
    head = "the headline claim C1"
    unclear = top("G2", "AND", "E3", target="G1", check="unclear")
    g = make(["C1", "E1", "E2", "E3", "E4", node("E5", unclear=True), "D1", node("E6", subtype="citation"), "L1", node("L2", attached_to=["C1"]),
              node("D2", alternatives=[swap("removes")]), node("D3", status="unresolved")],
             [top("G1", "AND", "E1", "E6", "G2", "G3", "G4"), unclear, top("G3", "OR", "E2", "D1", target="G1"),
              top("G4", "OR", "E4", "E5", target="G1")])
    says(g, "C1", "Critical", "This is the headline claim C1 itself.", "Its tier is P1.")
    says(g, "E1", "Critical", f"Without this, {head} has no support.", "Its tier is P1.")
    says(g, "E2", "Supporting", f"Without this, {head} still stands, perhaps with weaker support.", "Its tier is P2.")
    says(g, "E3", "Unknown", f"This reaches {head} only through something we are not sure about.", "Its importance is unknown.")
    says(g, "E4", "Unknown", f"Whether {head} needs this depends on things we are not sure about.", "Its importance is unknown.")
    says(g, "E5", "Unknown", "We are not sure the paper says this, so we cannot tell how much it matters.", "Its importance is unknown.")
    says(g, "E6", "Critical", f"Without this, {head} has no support.", "It is a result from another paper, so it ranks one tier lower.", "Its tier is P2.")
    says(g, "L1", "Contextual", "It is not attached to any statement, so it ranks last.", "Its tier is P4.")
    says(g, "L2", "Contextual", "It is attached to C1 (P1). It ranks one tier below the best of these, and P4 at lowest.", "Its tier is P2.")
    says(g, "D2", "Critical", "Changing it removes the effect in C1: The other way.", "Its tier is P1.")
    says(g, "D3", "Contextual", "The paper leaves this unresolved, so it is not ranked and no topic is built on it.")
    says(make(["C1", "D1"]), "D1", "Contextual", "No claim changes without this.", "Its tier is P4.")
    linked = make(["C1", "E1"], edges=[{"source": "E1", "relation": "supports", "target": "C1"}])
    says(linked, "E1", "Unknown", f"The paper links this to {head}, but how C1 is supported was not recorded.", "Its importance is unknown.")


@pytest.mark.parametrize("effect, basis, sentence", [
    ("Critical", "reported", "The paper reports that the headline claim C1 fails without this."),
    ("Supporting", "reported", "The paper reports that the headline claim C1 still stands without this, perhaps weaker."),
    ("Contextual", "calculated", "A calculation from the paper shows that the headline claim C1 does not change without this.")])
def test_the_explanation_of_a_known_result(effect, basis, sentence):
    e1 = node("E1", produced_by="T1", removal_results=[{"claim": "C1", "effect": effect, "basis": basis}])
    g = make(["C1", "T1", e1, "E2"], [top("G1", "JOINT", "E1", "E2")])
    assert explain(g, "E1")[0] == sentence
    if effect == "Critical":
        assert explain(g, "T1")[0] == "Without this, E1 is lost, and the paper shows that the headline claim C1 fails without E1."


# ---------- against a slow and obvious version of 7.1 ----------

LOST, WEAKENED, HOLDS = 0, 1, 2


def random_graph(r, size=8):
    """Items are made in order and may only use earlier ones, so there is no loop. Shared inputs are common."""
    kinds = r.choices("CDETK", [2, 3, 3, 2, 1], k=size)
    nodes, groups, usable = [], [], []
    for i, k in enumerate(kinds + ["C"]):
        n = node(f"{k}{i}", unclear=r.random() < .2, status="inferred" if r.random() < .05 else "reported")
        made = [m["id"] for m in nodes if m["id"][0] == "T"]
        if k == "E" and made and r.random() < .7:
            n["produced_by"] = r.choice(made)
        if usable and r.random() < (.8 if k == "C" else .15):
            def group(id, target, depth):
                inputs = r.sample(usable, min(len(usable), r.randint(1, 3)))
                if depth < 2 and r.random() < .5:
                    inputs.append(f"{id}x")
                    group(f"{id}x", id, depth + 1)
                groups.append(top(id, r.choice(["AND", "OR", "JOINT"]), *inputs, target=target,
                                  check="unclear" if r.random() < .15 else "confirmed"))
            group(f"G{i}", n["id"], 0)
        nodes.append(n)
        usable.append(n["id"])
    edges = [{"source": r.choice(usable), "relation": "supports", "target": c} for c in usable if c[0] == "C"]
    return make(nodes, groups, edges=edges, weights={c: "secondary" for c in usable if c[0] == "C"})


def slow_effect(g, x, c):
    """The flowchart in 7.1, word for word, with three values and one case at a time."""
    N, G = {n.id: n for n in g.nodes}, {a.id: a for a in g.groups}
    own = {a.target: a.id for a in g.groups if a.target in N}
    doubtful = lambda i: N[i].checks.meaning == "unclear" or N[i].status == "inferred"

    def needs(i):
        return list(G[i].inputs) if i in G else [j for j in (own.get(i), N[i].produced_by) if j]

    def routes(i):
        """Every way down from i to x, as lists of the items passed."""
        return [[i]] if i == x else [[i, *rest] for j in needs(i) for rest in routes(j)]

    def below(i):
        return {i}.union(*(below(j) for j in needs(i)))

    def unsure(i):
        return G[i].check == "unclear" if i in G else doubtful(i) or (N[i].type == "Claim" and i not in own)

    def support(i, removed, case, keeps_needs):
        if i == removed:
            return LOST
        values = [support(j, removed, case, keeps_needs) for j in needs(i)]
        if i in G and G[i].operator == "OR":
            v = max(values)
        elif i in G and G[i].operator == "JOINT":
            v = HOLDS if min(values) == HOLDS else LOST if max(values) == LOST else WEAKENED
        else:
            v = min(values, default=HOLDS)
        return v if i not in case else min(v, case[i]) if keeps_needs else case[i]

    if doubtful(x):
        return "Unknown"
    if x == c:
        return "Critical"
    down = routes(c)
    if not down:
        linked = c not in own and any(x in below(e.source) for e in g.edges if e.target == c)
        return "Unknown" if linked else "Contextual"
    if unsure(x) or all(any(unsure(i) for i in way[1:-1]) for way in down):
        return "Unknown"
    items = sorted(i for i in below(c) - {c} if unsure(i))
    assert len(items) <= 15
    answers = set()
    for keeps_needs in (False, True):
        here = set()
        for values in itertools.product((LOST, WEAKENED, HOLDS), repeat=len(items)):
            case = dict(zip(items, values))
            if support(c, None, case, keeps_needs) != LOST:
                here.add(support(c, x, case, keeps_needs) == LOST)
        answers |= here or {"no case"}
    return {frozenset([True]): "Critical", frozenset([False]): "Supporting"}.get(frozenset(answers), "Unknown")


def test_random_graphs_agree_with_the_slow_version():
    seen, checked = {}, 0
    for seed in range(400):
        g = random_graph(random.Random(seed))
        if sum(n.checks.meaning == "unclear" or n.status == "inferred" for n in g.nodes) + len(g.groups) > 9:
            continue                                        # too slow for the slow version
        for x, s in statement_importance(g).items():
            for c, e in s.effects.items():
                assert e == slow_effect(g, x, c), (seed, x, c)
                seen[e] = seen.get(e, 0) + 1
                checked += 1
    assert checked > 5000 and min(seen.values()) > 100 and len(seen) == 4


def test_the_order_of_groups_and_inputs_does_not_matter():
    for seed in range(60):
        r = random.Random(seed)
        g = random_graph(r, size=12)
        d = g.model_dump()
        r.shuffle(d["groups"])
        for x in d["groups"]:
            r.shuffle(x["inputs"])
        r.shuffle(d["edges"])
        mixed = Graph.model_validate(d)
        assert statement_importance(mixed) == statement_importance(g) and rank_topics(mixed) == rank_topics(g)


def test_150_statements_with_15_uncertain_ones_are_fast():
    """Everything below one headline claim, through ten other claims that share inputs."""
    r = random.Random(1)
    procedures = [f"T{i}" for i in range(9)]
    evidence = [node(f"E{i}", produced_by=r.choice(procedures), unclear=i < 15) for i in range(130)]
    claims = [f"C{i}" for i in range(2, 12)]
    groups = [top("G1", "AND", *claims)]
    for k, c in enumerate(claims):
        groups += [top(f"G{c}", "AND", f"E{k}", f"G{c}a", f"G{c}b", target=c),
                   top(f"G{c}a", "JOINT", *r.sample([e["id"] for e in evidence], 25), target=f"G{c}"),
                   top(f"G{c}b", "OR", *r.sample([e["id"] for e in evidence], 10), target=f"G{c}")]
    g = make(["C1", *claims, *procedures, *evidence], groups)
    assert len(g.nodes) == 150
    start = time.perf_counter()
    rank_topics(g)
    assert time.perf_counter() - start < 2
