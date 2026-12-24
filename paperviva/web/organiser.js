// The organiser's pages. They show everything, so this link is not for authors.
import { h, show, get, post, failed } from "./common.js";
import { graph } from "./graph.js";
import { chart } from "./chart.js";
import { report } from "./report.js";
import { papers } from "./papers.js";

/** The paper's text, with every quoted passage marked. */
function marked(text, statements) {
  const on = new Array(text.length).fill(false), out = [];
  for (const { quote } of statements.flatMap(x => x.quotes)) {
    const at = text.indexOf(quote);
    if (at >= 0) on.fill(true, at, at + quote.length);
  }
  for (let i = 0, j; i < text.length; i = j) {
    for (j = i; j < text.length && on[j] === on[i]; j++);
    out.push(on[i] ? h("mark", "", text.slice(i, j)) : text.slice(i, j));
  }
  return out;
}

async function paper() {
  const p = await get("paper");
  const again = async () => {
    if (!confirm("Put this interview aside and start a new one? The old one stays on this computer.")) return;
    try { await post("start-again"); await open(); } catch (e) { show(failed(e)); }
  };
  return h("div", {},
    h("h1", {}, p.title),
    h("div", "card",
      p.limit && h("p", "note", "The spending limit for the AI service is reached, so the interview is paused. Stop PaperViva and start it again with a higher limit, for example: --stop 2. Nothing is lost."),
      p.service && h("p", "small soft", `Answers are read by an AI model: ${p.service}.`),
      h("p", {}, p.status === "damaged" ? "The saved interview could not be opened. The window where PaperViva runs says why. You can put it aside and start a new one." : `Interview: ${p.status}.`),
      h("div", "row", h("a", { href: p.author_link, target: "_blank", rel: "noopener" }, "Open the author's page"),
        p.status !== "not started" && h("button", { type: "button", onclick: again }, "Start a new interview"))),
    h("h2", {}, "The manuscript"),
    h("p", "soft small", "Marked passages are quoted by a statement below."),
    h("div", "card", p.text.trim().split(/\r?\n\s*\n/).map(x => h("p", {}, marked(x, p.statements)))),
    h("h2", {}, "Statements found"),
    h("table", {},
      h("thead", {}, h("tr", {}, ["Kind", "Statement", "In the paper"].map(x => h("th", { scope: "col" }, x)))),
      h("tbody", {}, p.statements.map(x => h("tr", {}, h("td", {}, x.type), h("td", {}, x.text), h("td", "small", x.quotes.map(q => h("div", {}, `“${q.quote}” (page ${q.page})`))))))));
}

const PAGES = { paper: ["Paper", paper], graph: ["Graph", graph], chart: ["Chart", chart], report: ["Report", report], papers: ["All papers", papers] };

let latest = 0;
async function open() {
  const mine = ++latest;                                     // a slow page must not appear under another page's name
  const name = location.hash.slice(1), at = Object.hasOwn(PAGES, name) ? name : "paper";
  document.getElementById("nav").replaceChildren(...Object.entries(PAGES).map(([k, [words]]) => h("a", { href: `#${k}`, "aria-current": k === at && "page" }, words)));
  document.getElementById("page").className = at === "graph" || at === "chart" ? "wide" : "";
  const page = await PAGES[at][1]().catch(failed);
  if (mine === latest) show(page);
}
addEventListener("hashchange", open);
open();
