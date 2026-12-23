// One bubble for each topic. Size: how much the paper's claims depend on it. Ring: the three kinds of question.
import { h, s, get, pages } from "./common.js";
import { details, TIER_WORDS } from "./statement.js";

const RADIUS = { P1: 74, P2: 58, P3: 44, P4: 32, Unknown: 44 };

function arc(r, from, to) {
  if (to - from > 6) to = from + 6.2;                        // one question only: nearly a full ring
  const at = a => [r * Math.sin(a), -r * Math.cos(a)].map(x => x.toFixed(2)).join(" ");
  return `M ${at(from)} A ${r} ${r} 0 ${to - from > Math.PI ? 1 : 0} 1 ${at(to)}`;
}

function bubble(t) {
  const r = RADIUS[t.tier], size = 2 * (r + 16);
  const svg = s("svg", { width: size, height: size, viewBox: `${-size / 2} ${-size / 2} ${size} ${size}`, "aria-hidden": "true" });
  svg.append(s("circle", { class: "body", r }), s("text", {}, t.tier));
  const step = 2 * Math.PI / Math.max(t.outcomes.length, 1), gap = .07;
  t.outcomes.forEach((o, i) => {
    const a = i * step + gap, b = (i + 1) * step - gap, middle = (a + b) / 2;
    svg.append(s("path", { class: `arc k-${o.kind}`, d: arc(r + 8, a, b) }), s("path", { class: "edge", d: arc(r + 14, a, b) }),
      s("text", { x: (r - 14) * Math.sin(middle), y: -(r - 14) * Math.cos(middle) }, o.type[0]));
  });
  return svg;
}

export async function chart() {
  const c = await get("chart");
  const panel = h("div", "card panel", h("p", "soft", "Choose a bubble to see what is in it."));
  const used = new Set(c.topics.flatMap(t => t.outcomes.map(o => o.kind)));
  const says = t => t.outcomes.map(o => o.words);

  function open(t, button) {
    document.querySelectorAll(".bubble.selected").forEach(b => b.classList.remove("selected"));
    button.classList.add("selected");
    panel.replaceChildren(h("h2", {}, t.name), h("p", "soft", [pages(t.pages), TIER_WORDS[t.tier]].filter(Boolean).join(". ")),
      h("ul", {}, says(t).map(x => h("li", {}, x))), ...t.statements.flatMap(x => details(x)));
    panel.scrollTop = 0;
  }

  return h("div", {},
    h("p", {}, "Each bubble is a topic. The larger it is, the more the paper's claims depend on it. A dashed outline means that we could not work this out. ",
      c.author ? `The ring shows what came up in the interview with ${c.author}: E for Explain, J for Justify, C for Critique. It is not a score.` : "There are no interview answers yet, so there is no ring."),
    used.size > 0 && h("ul", "legend", Object.entries(c.kinds).filter(([k]) => used.has(k)).map(([k, words]) => h("li", {}, h("span", `swatch k-${k}`), words))),
    h("div", "split",
      h("div", {},
        h("div", "bubbles", c.topics.map(t => h("button", { type: "button", class: `bubble ${t.tier === "Unknown" ? "unknown" : ""}`, title: says(t).join(". "), onclick: e => open(t, e.currentTarget) },
          bubble(t), t.name, t.declared && h("span", "soft small", c.author ? ` (in ${c.author}'s declared scope)` : " (in the author's declared scope)")))),
        h("details", {}, h("summary", {}, "The same as a table"),
          h("table", {},
            h("thead", {}, h("tr", {}, ["Topic", "Pages", "Importance", "Interview"].map(x => h("th", { scope: "col" }, x)))),
            h("tbody", {}, c.topics.map(t => h("tr", {}, h("td", {}, t.name), h("td", {}, t.pages.join(", ")), h("td", {}, t.tier), h("td", {}, says(t).join(". ") || "–"))))))),
      panel));
}
