// Claims on top, then AND / OR / JOINT, then what they rest on, then how the evidence was made.
import { h, s, get } from "./common.js";
import { details, REMOVED, SWAPPED } from "./statement.js";

const NARROW = 116, WIDE = 176, GATE = 60;                    // a box is as wide as the screen allows, between these two
const ACROSS = 14, DOWN = 58, EDGE = 14, ROOM = 84;           // ROOM: a result written under a claim

/** Rows of ids. Each item sits one row below the lowest thing that uses it. */
export function rows(g) {
  const uses = {}, row = {};
  const add = (low, high) => (uses[low] ||= []).push(high);
  g.groups.forEach(x => { add(x.id, x.target); x.inputs.forEach(i => add(i, x.id)); });
  g.made_by.forEach(l => add(l.from, l.to));
  g.attached.forEach(l => add(l.from, l.to));
  const open = new Set();                                    // a limitation can be attached to what it rests on: do not go round
  const at = i => {
    if (open.has(i)) return -1;
    if (row[i] === undefined) {
      open.add(i);
      row[i] = Math.max(-1, ...(uses[i] || []).map(at)) + 1;
      open.delete(i);
    }
    return row[i];
  };
  const all = [...g.nodes, ...g.groups].map(x => x.id), out = [], place = {};
  all.forEach(i => (out[at(i)] ||= []).push(i));
  for (let r = 0; r < out.length; r++) out[r] ||= [];
  for (const ids of out) {                                   // stand below what uses it, so that fewer lines cross
    const want = i => { const u = uses[i] || []; return u.length ? u.reduce((sum, x) => sum + (place[x] ?? .5), 0) / u.length : 0; };
    ids.sort((a, b) => want(a) - want(b));
    ids.forEach((i, k) => place[i] = (k + .5) / ids.length);
  }
  return out;
}

export async function graph() {
  const g = await get("graph");
  const node = Object.fromEntries(g.nodes.map(n => [n.id, n])), isGate = new Set(g.groups.map(x => x.id));
  const box = h("div", "graph"), panel = h("div", "card panel"), items = {};

  const start = () => panel.replaceChildren(
    h("h2", {}, "Choose a box"),
    h("p", {}, "Every box is a statement from the paper. AND: the claim needs all of them. OR: any one is enough. JOINT: they support it together."),
    h("h3", {}, "What we would ask about, in order"),
    h("ol", {}, g.topics.map(t => h("li", {}, h("button", { type: "button", class: "link", onclick: () => choose(t.focus) }, t.name), ` (${t.tier})`))));

  const clear = () => Object.values(items).forEach(e => { e.classList.remove("gone", "changed", "selected"); e.querySelector(".result")?.remove(); });

  function effect(claim, words, changed) {
    items[claim].append(h("span", "result", words));
    items[claim].classList.toggle("changed", changed);
    items[claim].scrollIntoView({ block: "nearest", inline: "nearest" });
  }

  function choose(id) {
    clear();
    items[id].classList.add("selected");
    const n = node[id], asked = g.topics.filter(t => t.focus === id);
    const tryIt = act => {
      choose(id);
      act();
      panel.firstChild.after(h("div", "row", h("button", { type: "button", onclick: () => choose(id) }, "Undo")));
    };
    panel.replaceChildren(h("button", { type: "button", class: "link small", onclick: () => { clear(); start(); } }, "Back to the list"),
      ...details(n, {
        remove: () => tryIt(() => {
          items[id].classList.add("gone");
          for (const [claim, e] of Object.entries(n.what_if.remove)) if (claim !== id) effect(claim, REMOVED[e], e === "Critical");
        }),
        swap: i => tryIt(() => {
          const a = n.what_if.swaps[i];
          effect(a.effect_on, SWAPPED[a.effect], !["unchanged", "unknown"].includes(a.effect));
        }),
      }),
      ...asked.map(t => h("div", "card small", h("strong", {}, "This becomes a question"),
        h("p", {}, `“${t.name}” is number ${t.place} of ${g.topics.length} in the order of topics. For an author who worked on it, we would ask:`),
        h("ol", {}, t.questions.map(q => h("li", {}, `${q.type[0].toUpperCase()}${q.type.slice(1)}: ${q.text}`))))));
    panel.scrollTop = 0;
  }

  function draw() {
    g.nodes.forEach(n => items[n.id] = h("button", { type: "button", class: `node ${n.type}`, onclick: () => choose(n.id) }, h("span", "kind", `${n.type} ${n.id}, ${n.tier}`), n.text));
    g.groups.forEach(x => items[x.id] = h("div", "gate", x.operator));
    box.append(...Object.values(items));
    const layout = rows(g), where = {};
    const most = Math.max(...layout.map(ids => ids.length));
    const width = Math.max(NARROW, Math.min(WIDE, (box.clientWidth - 2 * EDGE - ACROSS * (most - 1)) / most));
    const wide = i => isGate.has(i) ? GATE : width, boxes = ids => ids.reduce((sum, i) => sum + wide(i), 0);
    const full = Math.max(box.clientWidth, ...layout.map(ids => boxes(ids) + ACROSS * (ids.length - 1) + 2 * EDGE));
    let top = EDGE;
    layout.forEach((ids, r) => {
      const space = ids.length > 1 ? Math.min((full - 2 * EDGE - boxes(ids)) / (ids.length - 1), 140) : 0;
      let left = (full - boxes(ids) - space * (ids.length - 1)) / 2, tall = 0;
      for (const i of ids) {
        const e = items[i];
        Object.assign(e.style, { left: `${left}px`, top: `${top}px`, width: `${wide(i)}px` });
        if (isGate.has(i)) e.style.height = "28px";
        where[i] = { x: left + wide(i) / 2, top, bottom: top + e.offsetHeight };
        tall = Math.max(tall, e.offsetHeight);
        left += wide(i) + space;
      }
      top += tall + (ids.some(i => node[i]?.type === "Claim") ? Math.max(DOWN, ROOM) : DOWN);
    });
    const svg = s("svg", { width: full, height: top });
    const line = (low, high, kind) => {
      const a = where[low], b = where[high], middle = (a.top + b.bottom) / 2;
      svg.append(s("path", { class: kind, d: `M ${a.x} ${a.top} C ${a.x} ${middle} ${b.x} ${middle} ${b.x} ${b.bottom}` }));
    };
    g.groups.forEach(x => { line(x.id, x.target, "group"); x.inputs.forEach(i => line(i, x.id, "input")); });
    g.made_by.forEach(l => line(l.from, l.to, "made"));
    g.attached.forEach(l => line(l.from, l.to, "attached"));
    box.prepend(svg);
    box.style.height = `${top - DOWN + EDGE + 18}px`;
  }

  start();
  requestAnimationFrame(draw);                               // the boxes must be on the page before they can be measured
  return h("div", {}, h("p", "soft", "Solid lines: what a claim rests on. Dashed lines: what limits or explains it."), h("div", "split", box, panel));
}
