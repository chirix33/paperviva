// Adding a PDF, watching it being read, and opening the papers on this computer.
import { h, get, post, sendPdf, failed } from "./common.js";

const WAIT = 2000;                                           // between two looks at the progress
const minutes = s => s < 60 ? "less than a minute" : s < 120 ? "1 minute" : `${Math.floor(s / 60)} minutes`;
const dollars = x => `$${x.toFixed(2)}`;

export async function papers() {
  const box = h("div", {}, h("h1", { tabindex: "-1" }, "Papers"));
  const note = h("div", { role: "status" }), now = h("div", { "aria-live": "polite" }), list = h("div", {});
  box.append(note, now, list);
  let before = "", timer, lost = false;

  const say = (...x) => note.replaceChildren(...x);
  /** Runs one step. While it runs, no button can be pressed twice. */
  const does = step => async () => {
    say();
    box.querySelectorAll("button, input").forEach(b => b.disabled = true);
    try { await step(); } catch (e) { say(failed(e)); }
    before = "";
    await look();
  };
  const button = (words, step, main) => h("button", { type: "button", class: main && "main", onclick: does(step) }, words);

  const links = async (name, agree) => {
    const r = await post("open", { name, agree });
    if (r.ask) {
      say(h("div", "notice", h("p", {}, r.ask), h("div", "row", button("Agree and open", () => links(name, true), true), button("Cancel", async () => {}))));
      return;
    }
    say(h("div", "card",
      h("h2", {}, `“${name}” is open`),
      h("p", {}, h("a", { href: r.author, target: "_blank", rel: "noopener" }, "Go to the interview"), ". This is the author's page."),
      h("p", {}, h("a", { href: r.organiser }, "Check what was found in the paper"), ". This is the organiser's page. An AI model read the paper, so please look through the statements."),
      h("p", "small soft", "Are you the author yourself? Then take the interview first. The organiser's Graph page shows the planned questions.")));
  };

  const reader = (d, words, more) => [
    h("p", {}, "To make the questions, the text of this paper has to go to AI services:"),
    h("ul", {}, h("li", {}, `${d.reader} reads the paper. This often costs 2 to 17 cents, and never more than ${dollars(d.read_stop)}.`),
      h("li", {}, `${d.asks} writes the questions and reads the answers. This often costs a few cents, and never more than ${dollars(d.stop)}.`)),
    h("p", "small soft", "Both are reached through OpenRouter. They are asked not to keep the text and not to train on it. Email addresses are left out. Does somebody else have a say in this paper, for example a co-author? Then ask them first."),
    h("div", "row", button(words, () => post("read", { agree: true, ...more }), true), button("Cancel", () => post("forget")))];
  const about = a => h("p", "soft", `${a.file}: ${a.pages} ${a.pages === 1 ? "page" : "pages"}, about ${a.words.toLocaleString("en")} words. It begins with: “${a.opening}”`);

  function draw(d) {
    const a = d.adding;
    if (a.step === "reading")
      return h("div", "card", h("h2", {}, "Reading the paper"), about(a),
        h("ol", {}, a.stages.map((x, i) => h("li", i === a.stage ? "" : "soft", i === a.stage ? h("strong", {}, x) : x, i < a.stage ? " (done)" : i === a.stage ? " (now)" : ""))),
        h("p", {}, `Time so far: ${minutes(a.seconds)}. It often takes 3 to 6 minutes. You can leave this page, but keep PaperViva running.`));
    if (a.step === "chosen")
      return h("div", "card", h("h2", {}, "Shall we read this paper?"), about(a), h("p", {}, "So far, nothing has left this computer."), reader(d, "Send the text and read the paper", {}));
    if (a.step === "unsure")
      return h("div", "card", h("h2", {}, "We are not sure that we can read this kind of paper"), about(a), h("p", {}, a.message),
        h("p", {}, "PaperViva is made for empirical, quantitative papers. With other papers, the questions may be poor."), reader(d, "Read it anyway", { anyway: true }));
    const pick = h("input", { type: "file", id: "pdf", accept: "application/pdf,.pdf" });
    pick.addEventListener("change", () => pick.files[0] && does(async () => {
      if (pick.files[0].size > d.largest) throw new Error(`This file is too large. The limit is ${Math.floor(d.largest / 1e6)} MB.`);
      await sendPdf("choose", pick.files[0]);
    })());
    return [
      a.step === "failed" && h("div", "card", h("h2", {}, "The reading stopped"), about(a), h("p", {}, a.message),
        h("div", "row", button("Try again", () => post("read", { agree: true }), true), button("Leave it for now", () => post("forget")))),
      a.step === "refused" && h("div", "notice", h("p", {}, h("strong", {}, `${a.file} cannot be used.`)), h("p", {}, a.message)),
      a.step === "done" && h("div", "card", h("h2", {}, "The paper is ready"), h("p", {}, `We found ${a.statements} statements in ${a.topics} parts of the paper. This cost ${dollars(a.cost)}.`),
        h("div", "row", button("Open it", () => links(a.name, false), true))),
      h("div", "card", h("h2", {}, h("label", { for: "pdf" }, "Add a PDF")), pick,
        h("p", "small soft", "A PDF with text in it, not a scan. The file is first opened on this computer only. We ask before anything is sent."))];
  }

  function row(p, busy) {
    const b = p.here ? "Open now" : p.ready ? button("Open", () => links(p.name, false)) : button("Go on reading", () => post("go-on", { name: p.name }));
    if (busy && !p.ready) b.disabled = true;
    return h("tr", {}, h("td", {}, p.title, p.title !== p.name && h("div", "small soft", p.name), !p.ready && h("div", "small soft", "The reading was not finished.")), h("td", {}, b));
  }

  /** Draws only what changed, so that nothing jumps while somebody is choosing a file. */
  async function look() {
    clearTimeout(timer);                                     // one timer only, however often a button is pressed
    let d;
    try { d = await get("papers"); } catch { lost = true; say(failed(new Error("We cannot reach PaperViva right now. This page looks again in a few seconds. If PaperViva was stopped, start it again: what was read so far is saved."))); return void (timer = setTimeout(again, 5 * WAIT)); }
    if (lost) { lost = false; say(); }                       // one look that fails must not leave its message behind
    const same = JSON.stringify([d, d.adding.seconds && minutes(d.adding.seconds)], (k, v) => k === "seconds" ? undefined : v);
    if (same !== before) {
      before = same;
      now.replaceChildren(...[draw(d)].flat().filter(Boolean));
      list.replaceChildren(...(d.papers.length ? [h("h2", {}, "Papers on this computer"), h("table", {}, h("tbody", {}, d.papers.map(p => row(p, d.adding.step === "reading"))))] : []));
    }
    if (d.adding.step === "reading") timer = setTimeout(again, WAIT);
  }
  const again = () => box.isConnected && look();             // stops when another page is shown

  await look();
  return box;
}
