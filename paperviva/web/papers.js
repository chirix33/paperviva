// Adding a PDF or a paper on alphaXiv, watching it being read, and opening the papers on this computer.
import { h, get, post, sendPdf, failed } from "./common.js";
import { library } from "./alphaxiv.js";

const WAIT = 2000;                                           // between two looks at the progress
const minutes = s => s < 60 ? "less than a minute" : s < 120 ? "1 minute" : `${Math.floor(s / 60)} minutes`;
const dollars = x => `$${x.toFixed(2)}`;

/** `news`: brings the number in the menu up to date. */
export async function papers(news) {
  const box = h("div", {}, h("h1", { tabindex: "-1" }, "Papers"));
  const note = h("div", { role: "status" }), now = h("div", { "aria-live": "polite" }), alpha = h("div", {}), list = h("div", {});
  const when = h("span", "soft"), open = new Set(), ticks = new Map();
  box.append(note, now, alpha, list);
  let before = "", before2 = "", question, timer, lost = false, pressed = false;

  const say = (...x) => note.replaceChildren(...x);
  /** Runs one step. While it runs, no button can be pressed twice. */
  const does = step => async () => {
    lost = false;                                            // its message goes away here, and the next look must not wipe what this step says
    say();
    box.querySelectorAll("button, input").forEach(b => b.disabled = true);
    try { await step(); } catch (e) { say(failed(e)); }
    before = before2 = "";
    await look();
    if (note.firstChild) note.scrollIntoView({ block: "nearest" });          // it can be above what was clicked
    news();
  };
  const button = (words, step, main) => h("button", { type: "button", class: main && "main", onclick: does(step) }, words);
  const button2 = (words, step, main) => button(words, async () => { await step(); pressed = true; }, main);      // for alphaXiv: how it went is known only later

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
    h("p", "small soft", "Both are reached through OpenRouter. They are asked not to keep the text and not to train on it. We take out the email addresses that we find. Does somebody else have a say in this paper, for example a co-author? Then ask them first. Is it a paper that you are reviewing for somebody? Then do not send it."),
    h("div", "row", button(words, () => post("read", { agree: true, ticket: d.adding.ticket, ...more }), true), button("Cancel", () => post("forget")))];
  const about = a => h("p", "soft", `${a.file}: ${a.pages ? `${a.pages} ${a.pages === 1 ? "page" : "pages"}, ` : ""}about ${a.words.toLocaleString("en")} words. It begins with: “${a.opening}”`);

  function draw(d) {
    const a = d.adding;
    if (a.step === "reading")
      return h("div", "card", h("h2", {}, "Reading the paper"), about(a),
        h("ol", {}, a.stages.map((x, i) => h("li", i === a.stage ? "" : "soft", i === a.stage ? h("strong", {}, x) : x, i < a.stage ? " (done)" : i === a.stage ? " (now)" : ""))),
        h("p", {}, `Time so far: ${minutes(a.seconds)}. It often takes 3 to 6 minutes. You can leave this page, but keep PaperViva running.`));
    if (a.step === "chosen")
      return h("div", "card", h("h2", {}, "Shall we read this paper?"), about(a),
        a.like && h("p", "notice", `You already have a paper that shares ${Math.round(a.like.share * 100)}% of this text: “${a.like.name}”. Reading this one makes a second paper and costs again.`),
        a.from === "alphaxiv" && !a.pages && h("p", "notice", "We could not work out the page numbers of this text, so the report will say “page not known”. Do you want page numbers? Then press Cancel and add the PDF instead."),
        h("p", {}, a.sent ? "An earlier try may already have sent this text to an AI service. Nothing more is sent before you agree." : a.from === "alphaxiv" ? "This text came from alphaXiv to this computer. It has not been sent to an AI service." : "This file has not been sent to an AI service."), reader(d, "Send the text and read the paper", {}));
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
        h("div", "row", button("Try again", () => post("read", { agree: true, ticket: a.ticket }), true), button("Leave it for now", () => post("forget")))),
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
    const { alphaxiv: x, ...ours } = d, reading = d.adding.step === "reading";
    const same = JSON.stringify([ours, d.adding.seconds && minutes(d.adding.seconds)], (k, v) => k === "seconds" ? undefined : v);
    if (same !== before) {
      before = same;
      now.replaceChildren(...[draw(d)].flat().filter(Boolean));
      list.replaceChildren(...(d.papers.length ? [h("h2", {}, "Papers on this computer"), h("table", {}, h("tbody", {}, d.papers.map(p => row(p, reading))))] : []));
    }
    if (x) {
      when.textContent = x.looking ? "Looking for new papers…" : x.looked ? `We last looked at ${x.looked}.` : "";
      const asked = d.adding.id, same2 = JSON.stringify([x, reading, asked], (k, v) => k === "looked" || k === "looking" ? undefined : v);
      if (same2 !== before2) {
        before2 = same2;
        const was = alpha.getBoundingClientRect();
        alpha.replaceChildren(...[library(x, { button: button2, links, open, when, busy: reading, asked, ticks })].flat().filter(Boolean));
        if (was.top < 0 && was.bottom > 0) scrollBy(0, alpha.getBoundingClientRect().bottom - was.bottom);      // something new came in above, and the row under the pointer must stay there
      }
      if (pressed && !x.looking && !x.getting) {
        pressed = false;
        alpha.querySelector(".notice[role=status]")?.scrollIntoView({ block: "nearest" });
      }
    }
    const latest = d.adding.step === "chosen" ? d.adding.ticket : "";
    if (latest && question !== undefined && question !== latest) now.scrollIntoView({ block: "nearest" });      // a new question, which can be above what was clicked
    question = latest;
    if (reading || x?.looking || x?.getting) timer = setTimeout(again, reading ? WAIT : WAIT / 4);
    else if (x?.connected) timer = setTimeout(again, 10 * WAIT);      // our own server only: it looks at alphaXiv now and then
  }
  const again = () => box.isConnected && look();             // stops when another page is shown

  await look();
  const looked = () => box.isConnected ? again() : document.removeEventListener("looked", looked);
  document.addEventListener("looked", looked);               // from organiser.js, when the person comes back. Not earlier: this page is only shown now
  return box;
}
