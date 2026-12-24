// The report. Every sentence comes ready from the server. This page must not add, drop or reword any of them.
import { h, get, address } from "./common.js";

const list = lines => lines.length > 0 && h("ul", {}, lines.map(x => h("li", { "data-line": x.id }, x.text)));

/** A heading that names another section of the report links to it. The words stay the same. */
const heading = (words, sections) => {
  const to = sections.find(x => words.includes(`"${x.title}"`));
  if (!to) return words;
  const [before, after] = words.split(to.title);
  const go = e => { e.preventDefault(); const at = document.getElementById("section-" + sections.indexOf(to)); at.scrollIntoView(); at.focus(); };
  return [before, h("a", { href: "#", onclick: go }, to.title), after];
};
const topic = (t, sections) => [h("h3", {}, t.name), h("ul", {}, t.results.map(r => h("li", { "data-line": r.id }, h("strong", {}, heading(r.title, sections)), list(r.lines))))];

export async function report() {
  const r = await get("report");
  return h("article", "card report",
    h("h1", {}, r.title),
    h("p", "soft", r.header),
    r.scope_title && h("p", {}, h("strong", {}, r.scope_title), " ", r.scope.join(" ")),
    r.awaiting && h("p", "notice", r.awaiting),
    r.sections.map((x, i) => h("section", {}, h("h2", { id: "section-" + i, tabindex: "-1" }, x.title), x.intro && h("p", "soft", x.intro), x.topics.map(t => topic(t, r.sections)), list(x.lines))),
    r.end && h("p", "soft", r.end),
    h("div", "row no-print",
      h("button", { type: "button", onclick: () => print() }, "Print"),
      h("a", { href: address("report.md"), download: "report.md" }, "Download as text")));
}
