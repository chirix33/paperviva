"""What the organiser's pages, and the author's pages after the interview, receive. Plain text only: pages escape it."""
from __future__ import annotations

from typing import Optional

from .importance import claim_weights, explain, rank_topics, statement_importance, what_if
from .model import Graph, Record
from .report import ROLE_WORDS, TEXT, TITLES, TYPE_WORDS, Report, build_report
from .transcript import facts

# The four kinds of gap stay apart (R4), and no colour means good or bad (12.3).
KINDS = {
    "demonstrated": "shown", "reasoning_given": "shown", "partly_demonstrated": "partly", "differs": "differs", "disputed": "differs",
    "not_shown": "not_shown", "declined": "not_covered", "not_asked": "not_covered", "not_answered": "not_covered",
    "not_in_scope": "not_covered", "not_established": "system",
}
KIND_WORDS = {
    "shown": "Demonstrated, or reasoning given", "partly": "Partly demonstrated, or reasoning partly given",
    "differs": "Answer differs from the manuscript, or the author disputed the question",
    "not_shown": "Not shown in this interview", "not_covered": "Not covered (declined, not asked or not in scope)",
    "system": "Not established by the system",
}
OUTCOME_WORDS = TITLES | {"declined": "declined", "not_asked": "not asked", "not_answered": "asked, but not answered",
                          "not_in_scope": "not in declared scope", "not_established": "not established by the system"}


def _statements(graph: Graph) -> dict[str, dict]:
    importance, topic = statement_importance(graph), {n: t.name for t in graph.topics for n in t.nodes}
    return {n.id: {
        "id": n.id, "type": n.type, "text": n.text, "tier": importance[n.id].tier, "topic": topic[n.id],
        "quotes": [{"page": a.page, "quote": a.quote} for a in n.anchors], "why": explain(graph, n.id),
        "no_reason": bool(n.reason and not n.reason.stated), "what_if": what_if(graph, n.id)} for n in graph.nodes}


def graph_view(graph: Graph, helper) -> dict:
    """For the organiser, before any interview: every topic and every type."""
    ranking = rank_topics(graph)
    names = {t.id: t.name for t in graph.topics}
    return {
        "nodes": list(_statements(graph).values()),
        "claims": claim_weights(graph),
        "groups": [g.model_dump() for g in graph.groups],
        "made_by": [{"from": n.produced_by, "to": n.id} for n in graph.nodes if n.produced_by],
        "attached": [{"from": n.id, "to": t} for n in graph.nodes for t in n.attached_to],
        "topics": [{"place": i, "name": names[r.topic], "tier": r.tier, "focus": r.focus,
                    "questions": helper.first_questions(r.topic, r.focus, r.types)} for i, r in enumerate(ranking, 1)]}


def paper_view(graph: Graph, text: str) -> dict:
    return {"title": graph.title, "text": text, "statements": [
        {k: s[k] for k in ("id", "type", "text", "quotes")} for s in _statements(graph).values()]}


def chart_view(graph: Graph, record: Optional[Record], check=None) -> dict:
    """One bubble for each topic. Size is the tier; the ring shows the outcomes once the interview is over (7.5)."""
    report = build_report(graph, record.author, record, check) if record and facts(record).closed else None
    statements, found = _statements(graph), report.outcomes if report else []
    said = {b.id: b.heading()[:-1] for t in report.showed for b in t.results} if report else {}     # the report's own words
    tiers = {r.topic: r.tier for r in rank_topics(graph)}
    mine = set(facts(record).scope) if record else set()      # as it stands now: "not my part" counts at once
    return {"kinds": KIND_WORDS, "author": record.author if found else None, "topics": [{
        "name": t.name, "pages": t.pages, "tier": tiers.get(t.id, "P4"), "declared": t.id in mine,
        "outcomes": [{"type": TYPE_WORDS[o.type], "kind": KINDS[o.outcome],
                      "words": said.get(o.id, f"{TYPE_WORDS[o.type]}: {OUTCOME_WORDS[o.outcome]}")} for o in found if o.topic == t.id],
        "statements": [statements[n] for n in t.nodes]} for t in graph.topics]}


def report_view(r: Report) -> dict:
    """The same words as to_markdown(), in parts."""
    say = lambda key, **values: TEXT[key].format(**values)
    page = {"title": say("title", author=r.author), "header": say("header_reviewed" if r.graph_reviewed else "header", manuscript=r.manuscript),
            "scope_title": say("scope") if r.scope is not None else "", "scope": [], "awaiting": say("awaiting") if r.awaiting else "", "sections": [], "end": ""}
    if r.scope is not None:
        page["scope"] = [f"{s.name} ({', '.join([*(ROLE_WORDS.get(x, x) for x in s.roles), *([s.share] if s.share else [])])})." for s in r.scope] \
            or [say("scope_left" if r.scope_left else "no_scope")]
    if r.awaiting:
        return page
    lines = lambda found: [{"id": x.id, "text": x.plain()} for x in found]
    page["sections"].append({"title": say("showed"), "intro": "" if r.showed else say("nothing_to_show"), "lines": [], "topics": [
        {"name": t.name, "results": [{
            "id": b.id, "lines": lines(b.lines), "title": b.heading()}
            for b in t.results]} for t in r.showed]})
    for key, found in (("not_covered", r.not_covered), ("not_established", r.not_established), ("compared", r.compared), ("about_manuscript", r.about_manuscript)):
        intro = say("intro") if key == "not_covered" else say(r.compared_note) if key == "compared" and r.compared_note else ""
        if found or key == "compared" and intro:
            page["sections"].append({"title": say(key), "intro": intro, "lines": lines(found), "topics": []})
    page["end"] = " ".join([say("count_one" if r.turns == 1 else "count", total=r.turns, counted=r.counted, limit=r.shown_limit), *(say(k) for k in r.end)])
    return page
