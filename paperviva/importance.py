"""What matters in a manuscript, worked out from its graph (spec 6, 7, 8.2, 9.1; rulings I1-I13).

No model is called.
"""
from __future__ import annotations

from functools import cached_property, reduce
from math import inf
from operator import and_, or_
from typing import Optional

from .model import (Alternative, Effect, Graph, Node, QType, ScopeEntry, Settings, StatementImportance, Tier,
                    TopicRank, Weight)
from .transcript import in_scope

MAX_HEADLINES = 3
MAX_UNCERTAIN = 15                                      # for one claim (7.1)
NEVER_COUNTS = ("hypothetical", "unresolved")           # I4
ALWAYS_ATTACHED = ("Limitation", "Concept", "Question")  # outside the groups even with no target (I5)
POOR_FOCUS = ("Evidence", "Concept", "Question")        # I8
KNOWN = ("calculated", "reported")
FLIPS = ("reverses", "removes")

TIERS: dict[Effect, dict[Weight, Tier]] = {             # 7.3
    "Critical": {"headline": "P1", "secondary": "P2", "minor": "P3"},
    "Supporting": {"headline": "P2", "secondary": "P3", "minor": "P3"},
    "Contextual": {"headline": "P4", "secondary": "P4", "minor": "P4"},
    "Unknown": {"headline": "Unknown", "secondary": "Unknown", "minor": "Unknown"},
}
BEST_FIRST: list[Tier] = ["P1", "P2", "P3", "Unknown", "P4"]
ONE_DOWN: dict[Tier, Tier] = {"P1": "P2", "P2": "P3", "P3": "P4", "P4": "P4", "Unknown": "Unknown"}
STRENGTH = ["Contextual", "Supporting", "Critical"]

PROMINENCE = {"front": 0, "heading": 1, "body": 2}
UNKNOWN_PLACE = {"front": 2, "heading": 3, "body": 4}   # 7.3
CHOICE_PLACE = {"headline": 1, "secondary": 2, "minor": 3}  # I11

FACET_ROLES = ("framed", "designed", "carried_out", "analysed")
EJC, ECJ = ("explain", "justify", "critique"), ("explain", "critique", "justify")
ASK_ORDER: dict[str, tuple[QType, ...]] = {             # 9.1
    "Decision": EJC, "Procedure": EJC, "Evidence": EJC, "Condition": ECJ,
    "Claim": ("critique", "justify", "explain"), "Limitation": ("critique", "justify", "explain"),
    "Question": ("justify", "critique", "explain"), "Concept": ("explain",),
}


# ---------- the public functions ----------

def claim_weights(graph: Graph) -> dict[str, Weight]:
    """I6. Claims that are only hypothetical or unresolved get no weight: nothing can depend on them (5.2)."""
    if graph.claim_weights is not None:
        return dict(graph.claim_weights)
    claims = [n for n in graph.nodes if n.type == "Claim" and n.status not in NEVER_COUNTS]
    most_places = sorted((n for n in claims if n.places), key=lambda n: -len(set(n.places)))   # ties keep paper order
    headlines = {n.id for n in most_places[:MAX_HEADLINES]}
    return {n.id: "headline" if n.id in headlines else "minor" if n.passing_mention else "secondary" for n in claims}


def statement_importance(graph: Graph, settings: Optional[Settings] = None) -> dict[str, StatementImportance]:
    rules = _Rules(graph, settings)
    return {n.id: rules.statement(n.id) for n in graph.nodes}


def rank_topics(graph: Graph, scope: Optional[list[ScopeEntry]] = None,
                settings: Optional[Settings] = None) -> list[TopicRank]:
    """Topics best first, each with the statement to ask about and the types of question allowed."""
    rules = _Rules(graph, settings)
    if scope is None:
        entries = {t.id: _all_roles(t.id) for t in graph.topics}
    else:
        entries = {e.topic: e for e in scope}
        if unknown := set(entries) - {t.id for t in graph.topics}:
            raise ValueError(f"the scope names topics that are not in the graph: {sorted(unknown)}")
        if settings and not settings.role_matching:
            entries = {k: _all_roles(k) if in_scope(e) else e for k, e in entries.items()}

    rows = []
    for index, topic in enumerate(graph.topics):
        askable = [x for x in topic.nodes if _types(rules.nodes[x], entries.get(topic.id))]
        if not askable:
            continue
        found = {x: rules.statement(x) for x in askable}
        focus = min(askable, key=lambda x: (*rules.poor_focus(rules.nodes[x]), *rules.order([found[x]])))
        tier = min((s.tier for s in found.values()), key=BEST_FIRST.index)
        rows.append((*rules.order(found.values()), PROMINENCE[topic.prominence], index, topic, tier, focus))
    rows.sort(key=lambda r: r[:6])

    ranked = []
    taken = {focus for *_, focus in rows}
    for placed, *_, topic, tier, focus in rows:
        node, types = rules.nodes[focus], _types(rules.nodes[focus], entries[topic.id])
        # I9, also when a Concept or Question could be asked about but the Evidence ranks above it.
        if node.type == "Evidence" and node.produced_by and node.produced_by not in taken:     # in any topic (I13)
            procedure = rules.nodes[node.produced_by]
            allowed = _types_elsewhere(procedure, entries[topic.id], entries.get(rules.topic_of[procedure.id].id))
            if allowed and not rules.doubtful(procedure):                                      # I8
                node, types = procedure, allowed
                taken.add(procedure.id)
        ranked.append(TopicRank(topic=topic.id, tier=tier, placed=placed, focus=node.id,
                                ask_how_obtained=node.type == "Evidence", types=_ask_order(node, types),
                                choice=rules.statement(node.id).choice))
    if settings and not settings.importance:                                              # I12: only the order changes
        paper = {t.id: (PROMINENCE[t.prominence], -t.mentions, i) for i, t in enumerate(graph.topics)}
        ranked.sort(key=lambda r: paper[r.topic])
    return ranked


def explain(graph: Graph, node_id: str) -> list[str]:
    """Why this statement has its tier, for the organiser. Never shown to an author before the interview (R7)."""
    rules = _Rules(graph, None)
    node, found = rules.nodes[node_id], rules.statement(node_id)
    if node.status in NEVER_COUNTS:
        return [f"The paper leaves this {node.status}, so it is not ranked and no topic is built on it."]
    lines = []
    if rules.doubtful(node):
        lines.append("We are not sure the paper says this, so we cannot tell how much it matters.")
    elif rules.attached(node):
        tiers = [f"{t} ({rules.statement(t).tier})" for t in node.attached_to]
        lines.append(f"It is attached to {' and '.join(tiers)}. It ranks one tier below the best of these, and P4 at lowest."
                     if tiers else "It is not attached to any statement, so it ranks last.")
    for c in rules.weights:
        lines += rules.effect(node_id, c)[1]
    if not lines:
        lines.append("No claim changes without this.")
    if node.cited and not rules.attached(node):
        lines.append("It is a result from another paper, so it ranks one tier lower.")
    if found.tier == "Unknown" and (q := rules.linked_choice(node_id)):
        why = "The paper says the claim relies on it, but not what would happen without it" if q.link == "stated" \
            else "The paper does not settle this"
        lines.append(f"A model proposed it as a key choice for {q.claim}. {why}, "
                     f"so it is asked alongside P{found.placed} but stays Unknown.")
    return lines + ["Its importance is unknown." if found.tier == "Unknown" else f"Its tier is {found.tier}."]


def what_if(graph: Graph, node_id: str) -> dict:
    """For the organiser: what happens to each claim if this statement is removed, and what each swap does (7.1, 7.2).

    The two are kept apart here, while effects in StatementImportance joins them.
    """
    rules = _Rules(graph, None)
    node = rules.nodes[node_id]
    plain = node.status in NEVER_COUNTS or rules.attached(node)
    remove = {c: "Critical" if c == node_id else "Contextual" if plain else "Unknown" if rules.doubtful(node)
              else rules._removal(node, c, "the claim")[0] for c in rules.weights}
    return {"remove": remove, "swaps": [a.model_dump() for a in node.alternatives]}


# ---------- roles and question types (8.2, 9.1) ----------

def may_ask(graph: Graph, scope: list[ScopeEntry]) -> set[str]:
    """The statements that match a role this author declared. Only these may be expected in an answer (9.2)."""
    entries = {e.topic: e for e in scope}
    return {i for t in graph.topics for i in t.nodes if _types(graph.node(i), entries.get(t.id))}


def _all_roles(topic: str) -> ScopeEntry:
    return ScopeEntry(topic=topic, roles=list(FACET_ROLES))     # every statement has a facet, so this matches all


def _types(node: Node, entry: Optional[ScopeEntry]) -> set[QType]:
    """What this author may be asked about a statement in this topic. Empty: it cannot be asked about (I10)."""
    if entry is None or not in_scope(entry) or node.status in NEVER_COUNTS:
        return set()
    types: set[QType] = set()
    if set(entry.roles) & set(node.facets):
        types |= set(EJC)
    if "supervised" in entry.roles:
        types |= {"justify", "critique"}
    if "wrote" in entry.roles or ("reviewed" in entry.roles and entry.discuss):
        types |= {"explain"}
    return types & set(ASK_ORDER[node.type])


def _types_elsewhere(procedure: Node, here: ScopeEntry, there: Optional[ScopeEntry]) -> set[QType]:
    """I9, for a Procedure that may sit in another topic.

    A topic the author called "not my part" stays out (I13). "Any statement in that topic" (supervised, wrote,
    reviewed) does not reach into another topic (8.2).
    """
    if there is not None and not in_scope(there):
        return set()
    facets_here = here.model_copy(update={"roles": [r for r in here.roles if r in FACET_ROLES]})
    return _types(procedure, facets_here) | _types(procedure, there)


def _ask_order(node: Node, types: set[QType]) -> list[QType]:
    order = ECJ if node.type == "Decision" and any(_counts(a) for a in node.alternatives) else ASK_ORDER[node.type]
    return [t for t in order if t in types]


def _counts(swap: Alternative) -> bool:
    """I3: a swap somebody calculated or reported, and nobody called unreasonable."""
    return swap.basis in KNOWN and not (swap.defensible and swap.defensible.value == "no")


# ---------- importance of one statement ----------

class _Rules:
    def __init__(self, graph: Graph, settings: Optional[Settings]):
        self.nodes = {n.id: n for n in graph.nodes}
        self.groups = {g.id: g for g in graph.groups}
        self.top = {g.target: g.id for g in graph.groups if g.target in self.nodes}
        self.edges = graph.edges
        self.topic_of = {x: t for t in graph.topics for x in t.nodes}
        self.weights = {c: w for c, w in claim_weights(graph).items() if self.nodes[c].status not in NEVER_COUNTS}
        use = settings is None or settings.choices
        self.choices = sorted((q for q in graph.choices if use and q.link != "rejected"), key=lambda q: q.order)
        self.position = {q.id: q.order for q in self.choices}
        self._support: dict[str, _Support] = {}
        self._statements: dict[str, StatementImportance] = {}

    def doubtful(self, node: Node) -> bool:
        """We are not sure the paper says this (5.2)."""
        return node.checks.meaning == "unclear" or node.status == "inferred"

    def attached(self, node: Node) -> bool:
        return node.type in ALWAYS_ATTACHED or bool(node.attached_to)

    def poor_focus(self, node: Node) -> tuple[bool, bool]:
        """I8, best first: sure and good, sure Evidence or Concept or Question, then anything doubtful.

        Doubtful comes last because "Why did you choose X?" is a false question if the paper never chose X.
        Evidence at least really is in the paper.
        """
        return self.doubtful(node), node.type in POOR_FOCUS

    def linked_choice(self, x: str):
        """The open or stated choice that places this statement best, if any (I11)."""
        found = [q for q in self.choices if q.node == x and q.link in ("open", "stated") and q.claim in self.weights]
        return min(found, key=lambda q: CHOICE_PLACE[self.weights[q.claim]], default=None)

    def statement(self, x: str) -> StatementImportance:
        if x not in self._statements:
            self._statements[x] = self._work_out(self.nodes[x])
        return self._statements[x]

    def _work_out(self, node: Node) -> StatementImportance:
        if node.status in NEVER_COUNTS:                                                   # I4
            return StatementImportance(node=node.id, tier="P4", placed=4, effects={c: "Contextual" for c in self.weights})
        effects = {c: self.effect(node.id, c)[0] for c in self.weights}
        if self.doubtful(node):
            tier = "Unknown"                              # also a claim itself, and a limitation (I13)
        elif self.attached(node):                                                         # I5
            tier = ONE_DOWN[_best(self.statement(t).tier for t in node.attached_to)]
        else:
            tiers = [TIERS[e][self.weights[c]] for c, e in effects.items()]
            tier = _best(ONE_DOWN[t] for t in tiers) if node.cited else _best(tiers)
        placed = UNKNOWN_PLACE[self.topic_of[node.id].prominence] if tier == "Unknown" else int(tier[1])
        if tier in ("P4", "Unknown") and (q := self.linked_choice(node.id)):                # I11
            tier, placed = "Unknown", CHOICE_PLACE[self.weights[q.claim]]
        flips = any(_counts(a) and a.effect in FLIPS and a.effect_on in self.weights for a in node.alternatives)
        choice = next((q.id for q in self.choices if q.node == node.id), None)
        return StatementImportance(node=node.id, tier=tier, placed=placed, effects=effects, flips=flips, choice=choice)

    def order(self, found) -> tuple:
        """Sort key for one statement, or for a topic through all its statements (7.3, "order within a tier").

        A swap or choice moves its topic forward even when another statement gives the topic its place.
        """
        found = list(found)
        critical = {c for s in found for c, e in s.effects.items() if e == "Critical"}
        return (min(s.placed for s in found), not any(s.flips for s in found),
                min(self.position.get(s.choice, inf) for s in found), -len(critical))

    # ---------- one statement and one claim (7.1, 7.2) ----------

    def effect(self, x: str, c: str) -> tuple[Effect, list[str]]:
        """The effect, and the sentences that explain it."""
        node, name = self.nodes[x], f"the {self.weights[c]} claim {c}"
        if self.doubtful(node):
            effect, why = "Unknown", []                                                   # I1
        elif self.attached(node):
            return "Contextual", []                                                       # I5
        elif x == c:
            # Also when the claim has no group. Then the statements linked to it are Unknown (I13).
            return "Critical", [f"This is {name} itself."]
        else:
            effect, why = self._removal(node, c, name)
        for a in node.alternatives:                                                       # I3
            if a.effect_on != c or not _counts(a) or a.effect not in (*FLIPS, "weakens"):
                continue
            what = f"removes the effect in {c}" if a.effect == "removes" else f"{a.effect} {c}"
            why = why + [f"Changing it {what}: {(a.working or a.text).rstrip('.')}."]
            if not self.doubtful(node):
                effect = _stronger(effect, "Critical" if a.effect in FLIPS else "Supporting")
        return effect, why

    def _removal(self, node: Node, c: str, name: str) -> tuple[Effect, list[str]]:
        known = [r for r in node.removal_results if r.claim == c]                         # I2
        if known:
            r = max(known, key=lambda r: STRENGTH.index(r.effect))
            says = "The paper reports" if r.basis == "reported" else "A calculation from the paper shows"
            return r.effect, [f"{says} that {name} " + {
                "Critical": "fails without this.", "Supporting": "still stands without this, perhaps weaker.",
                "Contextual": "does not change without this."}[r.effect]]
        # Without a Procedure all its evidence is lost (6.1), so a known loss passes to the Procedure (I13).
        for e in self.nodes.values():
            if (e.produced_by == node.id and e.status not in NEVER_COUNTS and not self.doubtful(e)
                    and any(r.claim == c and r.effect == "Critical" for r in e.removal_results)):
                return "Critical", [f"Without this, {e.id} is lost, and the paper shows that {name} fails without {e.id}."]
        if c not in self._support:
            self._support[c] = _Support(self, c)
        return self._support[c].without(node.id, name)


def _best(tiers) -> Tier:
    """Unknown always beats P4 (7.3)."""
    return min(tiers, key=BEST_FIRST.index, default="P4")


def _stronger(old: Effect, new: Effect) -> Effect:
    return new if old == "Unknown" or STRENGTH.index(new) > STRENGTH.index(old) else old


# ---------- removing a statement (6.3, 7.1) ----------

class _Support:
    """Everything one claim depends on, and what is left of the claim when one of those things is removed.

    Only "lost or not" matters in 7.1, so WEAKENED counts as standing. Then OR and JOINT behave the same: both are
    lost only when every input is lost. Each item gets one whole number with one bit for each case, so a single
    AND or OR works out all cases (up to 2 to the power 15) at once.
    """

    def __init__(self, rules: _Rules, claim: str):
        self.rules, self.claim = rules, claim
        self.items: list[str] = []                       # inputs come before whatever uses them; the claim is last
        self._collect(claim, self.items, set(), stop=lambda i: False)
        # Doubt about the claim itself is left out: 7.1 only looks at cases where the claim stands (I13).
        self.uncertain = {i for i in self.items if i != claim and self._is_uncertain(i)}
        clear: list[str] = []
        self._collect(claim, clear, set(), stop=lambda i: i in self.uncertain)
        self.clear = set(clear)                          # reached without passing through anything uncertain
        self.linked: list[str] = []                      # a claim with no group: what its edges lead to
        if claim not in rules.top:
            seen: set[str] = set()
            for e in rules.edges:
                if e.target == claim:
                    self._collect(e.source, self.linked, seen, stop=lambda i: False)

    def _inputs(self, i: str) -> list[str]:
        if i in self.rules.groups:
            return self.rules.groups[i].inputs
        return [j for j in (self.rules.top.get(i), self.rules.nodes[i].produced_by) if j]

    def _collect(self, i: str, out: list[str], seen: set[str], stop) -> None:
        if i in seen:
            return
        seen.add(i)
        if not stop(i):
            for j in self._inputs(i):
                self._collect(j, out, seen, stop)
        out.append(i)

    def _is_uncertain(self, i: str) -> bool:
        """6.3: marked unclear, or a Claim that this one relies on and that has no recorded support."""
        if i in self.rules.groups:
            return self.rules.groups[i].check == "unclear"
        node = self.rules.nodes[i]
        return self.rules.doubtful(node) or (node.type == "Claim" and i not in self.rules.top)

    def without(self, x: str, name: str) -> tuple[Effect, list[str]]:
        """Flowchart 7.1 from the second question on."""
        if x not in self.items:
            if x in self.linked:
                return "Unknown", [f"The paper links this to {name}, but how {self.claim} is supported was not recorded."]
            return "Contextual", []
        if x in self.uncertain:
            return "Unknown", [f"{_cap(name)} relies on this, but its own support was not recorded."]
        if x not in self.clear:
            return "Unknown", [f"This reaches {name} only through something we are not sure about."]
        if len(self.uncertain) > MAX_UNCERTAIN:
            return "Unknown", [f"Too many of the things {name} relies on are uncertain ({len(self.uncertain)})."]
        results = {(bool(stands & ~left), bool(left)) for stands, left in self._cases(x)}
        if results == {(True, False)}:
            return "Critical", [f"Without this, {name} has no support."]
        if results == {(False, True)}:
            return "Supporting", [f"Without this, {name} still stands, perhaps with weaker support."]
        return "Unknown", [f"Whether {name} needs this depends on things we are not sure about."]

    def _cases(self, x: str) -> list[tuple[int, int]]:
        """(cases where the claim stands, cases where it still stands without x).

        An uncertain item that stands may still need its own recorded inputs, or may stand whatever happens to them.
        We work out both, and "Supporting" is only said when both agree (I13).
        """
        return [(self._stands[needs], self._value(needs, x)) for needs in self._readings]

    @cached_property
    def _readings(self) -> list[bool]:
        return [False, True] if any(self._inputs(i) for i in self.uncertain) else [False]

    @cached_property
    def _stands(self) -> dict[bool, int]:
        return {needs: self._value(needs, None) for needs in self._readings}

    @cached_property
    def _all_cases(self) -> int:
        return (1 << (1 << len(self.uncertain))) - 1

    @cached_property
    def _turns_out(self) -> dict[str, int]:
        """For each uncertain item, the cases in which it stands: every other one, every other pair, and so on."""
        return {i: (self._all_cases // ((1 << (1 << k)) + 1)) << (1 << k) for k, i in enumerate(sorted(self.uncertain))}

    def _value(self, needs_inputs: bool, removed: Optional[str]) -> int:
        value: dict[str, int] = {}
        for i in self.items:
            if i == removed:
                value[i] = 0
                continue
            inputs = [value[j] for j in self._inputs(i)]
            any_is_enough = i in self.rules.groups and self.rules.groups[i].operator != "AND"
            worked_out = reduce(or_ if any_is_enough else and_, inputs) if inputs else self._all_cases
            if i in self.uncertain:
                worked_out = self._turns_out[i] & worked_out if needs_inputs else self._turns_out[i]
            value[i] = worked_out
        return value[self.claim]


def _cap(text: str) -> str:
    return text[0].upper() + text[1:]
