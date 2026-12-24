// What is known about one statement. Shown next to the graph and the chart.
import { h, onPage } from "./common.js";

export const TIER_WORDS = {
  P1: "P1: a main claim depends on it",
  P2: "P2: it matters, but less directly",
  P3: "P3: a smaller role",
  P4: "P4: background for this paper",
  Unknown: "Unknown: we could not work out how much depends on it",
};
const DOUBT = { disputed: "It is open whether this would be a reasonable choice", no: "This would not be a reasonable choice, so it does not count" };
export const REMOVED = {
  Critical: "Without it, this claim loses its support",
  Supporting: "Without it, this claim still stands, perhaps weaker",
  Contextual: "This claim does not change",
  Unknown: "We cannot tell what happens to this claim",
};
export const SWAPPED = {
  reverses: "This claim is reversed",
  removes: "This claim no longer shows an effect",
  weakens: "This claim gets weaker",
  strengthens: "This claim gets stronger",
  unchanged: "This claim does not change",
  unknown: "We cannot tell what happens to this claim",
};
const BASIS = {
  calculated: "Calculated from the paper's own numbers.",
  reported: "Reported in the paper.",
  reasoned: "Suggested by an AI model. It was not calculated or reported in the paper.",
};

/** tryIt may hold remove() and swap(i). They add buttons that show the effect on the graph. */
export function details(x, tryIt = {}) {
  return [
    h("h3", {}, x.text),
    h("p", "soft small", `${x.type}. ${TIER_WORDS[x.tier]}.`),
    x.quotes.map(q => h("blockquote", "small", `“${q.quote}” (${onPage(q.page)})`)),
    x.no_reason && h("p", "small", "We did not find a stated reason for this in the manuscript."),
    h("ul", "small", x.why.map(w => h("li", {}, w))),
    tryIt.remove && h("div", "row", h("button", { type: "button", onclick: tryIt.remove }, "What if this is taken away?")),
    x.what_if.swaps.map((a, i) => h("div", "card small",
      h("strong", {}, `What if instead: ${a.text}`),
      h("p", {}, `Claim ${a.effect_on}: ${SWAPPED[a.effect].toLowerCase()}.`, a.working && ` ${a.working}.`),
      h("p", "soft", BASIS[a.basis], DOUBT[a.defensible?.value] && ` ${DOUBT[a.defensible.value]}: ${a.defensible.why}`),
      tryIt.swap && h("button", { type: "button", onclick: () => tryIt.swap(i) }, "Show this on the graph"))),
  ].flat(Infinity).filter(Boolean);
}
