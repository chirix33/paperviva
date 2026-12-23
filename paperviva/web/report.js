// The report. Every sentence comes ready from the server. This page must not add, drop or reword any of them.
import { h, get, address } from "./common.js";

const list = lines => lines.length > 0 && h("ul", {}, lines.map(x => h("li", { "data-line": x.id }, x.text)));
const topic = t => [h("h3", {}, t.name), h("ul", {}, t.results.map(r => h("li", { "data-line": r.id }, h("strong", {}, r.title), list(r.lines))))];

export async function report() {
  const r = await get("report");
  return h("article", "card report",
    h("h1", {}, r.title),
    h("p", "soft", r.header),
    r.scope_title && h("p", {}, h("strong", {}, r.scope_title), " ", r.scope.join(" ")),
    r.awaiting && h("p", "notice", r.awaiting),
    r.sections.map(x => h("section", {}, h("h2", {}, x.title), x.intro && h("p", "soft", x.intro), x.topics.map(topic), list(x.lines))),
    r.end && h("p", "soft", r.end),
    h("div", "row no-print",
      h("button", { type: "button", onclick: () => print() }, "Print"),
      h("a", { href: address("report.md"), download: "report.md" }, "Download as text")));
}
