"""Runs the invented example through all three parts and writes walkthrough.md.

    .venv/Scripts/python examples/workflow/replay.py

Importance ranks the topics, the interview logic picks every move, and the report is built from the result.
Noor's answers, the question wording and the readings come from record.json. No AI model is used.
"""
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent.parent))

from paperviva.importance import explain, rank_topics, statement_importance
from paperviva.interview import append, current_plan, next_move, recommended_max, start
from paperviva.model import Graph, Record, Settings
from paperviva.report import build_report, to_markdown
from paperviva.transcript import facts

WHY = {1: "the last question needs another try", 2: "something was missing from the last answer", 3: "this topic has another type of question",
       4: "open the next guaranteed topic", 5: "use spare turns", 6: "optional question", 7: "stop"}
load = lambda kind, name: kind.model_validate_json((HERE / name).read_text(encoding="utf-8"))


def main() -> str:
    graph, saved = load(Graph, "graph.json"), load(Record, "record.json")
    name = {t.id: t.name for t in graph.topics}
    out = ["# Noor's example, step by step", "Written by `replay.py`. Every ranking, move and report line below was worked out by the code.",
           "## 1. What matters in the paper", "| Statement | Type | Tier | Why |", "|---|---|---|---|"]
    table = [f"| {graph.node(i).text} | {graph.node(i).type} | {s.tier} | {' '.join(explain(graph, i)[:-1])} |"
             for i, s in statement_importance(graph).items()]
    out[-2:] = ["\n".join([*out[-2:], *table])]

    settings = Settings(max_questions=recommended_max(graph.words))
    ranking = rank_topics(graph, saved.scope, settings)
    record = start(saved.author, graph, saved.scope, ranking, saved.checklists, settings)
    out += ["## 2. Noor's topics and plan", "\n".join(
        ["| Order | Topic | Tier | Questions are about | Types, in order | Share |", "|---|---|---|---|---|---|"]
        + [f"| {k} | {name[r.topic]} | {r.tier} | {graph.node(r.focus).text} | {', '.join(r.types)} | {record.plan.shares[r.topic]} |"
           for k, r in enumerate(ranking, 1)]),
        f"The plan is {record.plan.total} questions. Noor is told: up to {record.shown_limit}."]

    rows = ["| Turn | Topic | Move | Rule | Question | Answer | Used | Pool |", "|---|---|---|---|---|---|---|---|"]
    for event in saved.events:
        if event.event == "asked":
            move, asked = next_move(record), event
        if event.event == "scope_changed":                     # the new ranking is worked out again, not copied
            scope = facts(record).scope | {event.entry.topic: event.entry}
            event = event.model_copy(update={"ranking": rank_topics(graph, list(scope.values()), settings)})
        record = append(record, event)                         # refuses any move the rules would not make
        if event.event == "replied":
            rows.append(f"| {event.turn} | {name[asked.topic]} | {move.move} ({move.type}) | {move.rule}: {WHY[move.rule]} | {asked.text} "
                        f"| {event.text} *({event.reply.replace('_', ' ')})* | {facts(record).used} | {'–' if event.reply == 'not_my_part' else current_plan(record).pool} |")
    assert record == saved, "the replay differs from the stored example"
    report = to_markdown(build_report(graph, "Noor", record))
    assert report == (HERE / "expected_report.md").read_text(encoding="utf-8"), "the report differs from the expected one"
    out += ["## 3. The interview", "\n".join(rows), "## 4. The report", "The same text as [expected_report.md](expected_report.md).",
            "## 5. The same paper without an interview", "\n".join("> " + x for x in to_markdown(build_report(graph, "Noor")).strip().split("\n"))]
    return "\n\n".join(out) + "\n"


if __name__ == "__main__":
    (HERE / "walkthrough.md").write_text(main(), encoding="utf-8", newline="\n")
    print("walkthrough.md written; ranking, moves and report all match the stored example")
