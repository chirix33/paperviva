// The person's alphaXiv library: connect it, see new uploads, and prepare one. Our server does all the asking there.
import { h, post } from "./common.js";

const does = (what, more) => () => post("alphaxiv", { do: what, ...more });
const connect = async () => { const { go } = await post("alphaxiv", { do: "connect" }); location.href = go; await new Promise(r => setTimeout(r, 5000)); };     // the page is left in a moment
const count = (n, one, many) => `${n} ${n === 1 ? one : many}`;

/** `open` and `ticks`: which lists the person has opened, and which shelves they ticked but did not save yet. Both are kept between two drawings. `asked`: the paper that the page is asking about right now. */
export function library(x, { button, links, open, when, busy, asked, ticks }) {
  const said = x.message && h("p", { class: "notice", role: "status" }, x.message);
  if (!x.connected) {
    ticks.clear();
    return h("div", "card", h("h2", {}, "Papers on alphaXiv"), said,
      h("p", {}, "Do you keep your papers on alphaXiv? Connect your account, and new uploads show up here."),
      h("ul", {}, h("li", {}, "You sign in on alphaXiv's own page. PaperViva never sees your password."),
        h("li", {}, "PaperViva does two things there: it lists your library, and it gets the text of a paper you pick. alphaXiv has no sign-in for reading only, so the sign-in itself would allow more."),
        h("li", {}, "The sign-in is kept on this computer, in your user folder. You can disconnect at any time.")),
      h("div", "row", button("Connect alphaXiv", connect, true)));
  }

  const prepare = (p, main) => { const b = button("Prepare it", does("prepare", { id: p.id }), main); if (busy || x.getting) b.disabled = true; return b; };
  const list = (name, words, ...inside) => { const d = h("details", { open: open.has(name) }, h("summary", {}, words), inside); d.addEventListener("toggle", () => d.open ? open.add(name) : open.delete(name)); return d; };
  const state = p => !p.here ? prepare(p) : p.here.ready ? button("Open", () => links(p.here.name, false)) : p.here.reading ? "Being read now." : p.here.refused ? "This paper cannot be used." : "Not finished. Go on in the list below.";
  const boxes = x.shelves.map(s => ({ id: s.id, words: s.name, box: h("input", { type: "checkbox", checked: ticks.get(s.id) ?? s.chosen, onchange: e => ticks.set(s.id, e.target.checked) }) }));
  const save = async () => { await post("alphaxiv", { do: "shelves", ids: boxes.filter(b => b.box.checked).map(b => b.id) }); ticks.clear(); };
  const cut = x.shelves.filter(s => s.chosen && s.cut).map(s => `“${s.name}”`).join(", ");
  return [
    h("div", { "aria-live": "polite" },
      x.getting && h("div", "card", h("p", {}, `Getting “${x.getting}” from alphaXiv…`)),
      x.new.filter(p => p.id !== asked).map(p => h("div", "card", h("h2", {}, "New in alphaXiv"), h("p", {}, `“${p.title}”`), h("p", {}, "Shall we prepare it for an interview? We get the text first, and ask again before it goes to an AI service."),
        h("div", "row", prepare(p, true), button("Not this one", does("not-this", { id: p.id })))))),
    h("div", "card", h("h2", {}, "Papers on alphaXiv"), said, h("p", {}, "Connected. ", when),
      !x.shelves.length && h("p", "soft", "We have not seen your library yet."),
      x.shelves.length > 0 && list("papers", `${count(x.papers.length, "paper", "papers")} on the shelves we look at`,
        h("table", {}, h("tbody", {}, x.papers.map(p => h("tr", {}, h("td", {}, p.title), h("td", {}, state(p))))))),
      x.shelves.length > 0 && list("shelves", "Which shelves we look at", boxes.map(b => h("label", "choice", b.box, " ", b.words)),
        h("div", "row", button("Save", save))),
      x.elsewhere > 0 && h("p", "small soft", `${count(x.elsewhere, "more paper that you uploaded is", "more papers that you uploaded are")} on other shelves.`),
      cut && h("p", "small soft", `alphaXiv shows us only 50 papers of ${cut}. If yours is missing, add the PDF.`),
      h("div", "row", button("Look now", does("look-now")), button("Disconnect", does("disconnect"))))];
}
