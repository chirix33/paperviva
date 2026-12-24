// The author's page. It shows only what the server sends, and the server sends no tier, rule or checklist.
import { h, show, get, post, pages, failed } from "./common.js";
import { report } from "./report.js";
import { chart } from "./chart.js";

const WORDS = { rephrase: "What do you mean?", dont_know: "I don't know", skip: "Skip", not_my_part: "Not my part", wrong_question: "This question is wrong" };
const ORDER = Object.keys(WORDS);
const WAIT = { begin: "Preparing your questions. This can take half a minute.", reply: "Reading your answer. This usually takes a few seconds." };
const problem = h("div", {});
const drafts = new Map();                                    // turn -> text not sent yet. It lives as long as this page.
const draft = () => (drafts.get(view.turn) || "").trim();
let view;

async function act(what, body) {
  const buttons = [...document.querySelectorAll("button:not(:disabled), input:not(:disabled), select:not(:disabled), textarea:not(:disabled)")];
  buttons.forEach(b => b.disabled = true);                   // also the name, the ticks and the answer: what is seen is what was sent
  problem.replaceChildren(view.service && WAIT[what] ? h("p", { class: "soft", role: "status" }, WAIT[what]) : "");
  try {
    const next = await post(what, { interview: view.interview, ...body });
    if (what === "reply" && body.reply !== "rephrase") drafts.delete(body.turn + 1);      // left there if "What do you mean?" failed before
    draw(next);
  } catch (e) {
    buttons.forEach(b => b.disabled = false);
    const now = await get("interview").catch(() => null);
    if (body?.text && now?.earlier?.at(-1)?.answer === body.text) drafts.delete(view.turn + 1);      // it was sent after all
    if (what === "reply" && now?.interview === view.interview && now.step === "question" && now.turn > view.turn) {      // the text stays only if this is the same question in other words
      const again = now.turn === view.turn + 1 && view.buttons.includes("rephrase") && now.buttons.includes("wrong_question") && !now.buttons.includes("rephrase");
      again ? drafts.set(now.turn, drafts.get(view.turn) || "") : drafts.delete(now.turn);
    }
    if (now && ["interview", "step", "turn"].some(k => now[k] !== view[k])) draw(now);      // for example, answered in another tab
    problem.replaceChildren(failed(e));
    problem.scrollIntoView({ block: "nearest" });
  }
}

function draw(v) {
  if (view && v.interview !== view.interview) drafts.clear();
  view = { ...v, turn: v.turn ?? (v.step === "paused" ? view?.turn : undefined) };      // remembered while paused, for the draft
  document.getElementById("title").textContent = v.title;
  problem.replaceChildren();
  ({ scope, question, paused, finished, unavailable })[v.step](v);
  const top = document.querySelector("h1");
  top.setAttribute("tabindex", "-1");
  top.focus({ preventScroll: true });                        // so that a screen reader reads the new question
  scrollTo(0, 0);
}

// ---------- before the interview ----------

/** One part of the paper: its roles, "Not my part", and whether it was shared. */
function part(t, roleWords, changed) {
  const tick = () => h("input", { type: "checkbox" });
  const roles = Object.entries(roleWords).map(([id, words]) => ({ id, words, box: tick() }));
  const none = tick(), talk = tick(), message = h("div", {});
  const talkRow = h("label", { class: "choice", hidden: true }, talk, " I would still like to talk about this part");
  const share = h("select", { "aria-label": `Alone or with others: ${t.name}` },
    h("option", { value: "shared" }, "I shared this with others"), h("option", { value: "alone" }, "I did this alone"));
  const shareRow = h("div", { hidden: true }, share);
  const picked = () => roles.filter(r => r.box.checked).map(r => r.id);
  const tidy = () => {
    const p = picked();
    talkRow.hidden = !(p.length === 1 && p[0] === "reviewed");
    shareRow.hidden = !p.length;
    message.replaceChildren();
    changed();
  };
  roles.forEach(r => r.box.addEventListener("change", () => { if (r.box.checked) none.checked = false; tidy(); }));
  none.addEventListener("change", () => { if (none.checked) roles.forEach(r => r.box.checked = false); tidy(); });
  talk.addEventListener("change", tidy);
  share.addEventListener("change", changed);
  return {
    id: t.id, message,
    done: () => none.checked || picked().length > 0,
    entry: () => ({ topic: t.id, roles: picked(), share: picked().length ? share.value : null, discuss: !talkRow.hidden && talk.checked }),
    box: h("fieldset", {},
      h("legend", {}, t.name, t.pages.length > 0 && h("span", "soft small", ` (${pages(t.pages)})`)),
      roles.map(r => h("label", "choice", r.box, " ", r.words)), talkRow, h("label", "choice", none, " Not my part"), shareRow, message),
  };
}

/** The author picks their name from those printed on the paper. An anonymous paper has none, so there they type it. */
function who(names, changed) {
  const typed = h("input", { type: "text", id: "name", autocomplete: "name", maxlength: 100, oninput: changed });
  if (!names.length) return { rows: [h("label", { for: "name" }, "Your name"), typed], name: () => typed.value.trim(), ask: "Please type your name.", focus: () => typed.focus() };
  const other = h("div", { hidden: true }, h("label", { for: "name" }, "Type your name"), typed);
  const list = h("select", { id: "who", onchange: () => {
    other.hidden = list.value !== "other";                  // the cursor stays here: with the arrow keys, people pass this entry
    changed();
  } }, h("option", { value: "" }, "Choose your name"), names.map((n, i) => h("option", { value: String(i) }, n)), h("option", { value: "other" }, "My name is not in this list"));
  return { rows: [h("label", { for: "who" }, "Your name"), list, other],
    get ask() { return other.hidden ? "Please choose your name from the list. If it is not there, choose “My name is not in this list” and type it." : "Please type your name."; },
    name: () => other.hidden ? names[list.value] || "" : typed.value.trim(), focus: () => (other.hidden ? list : typed).focus() };
}

function scope(v) {
  const next = h("div", { "aria-live": "polite" }), missing = h("div", {}), changed = () => { next.replaceChildren(); missing.replaceChildren(); };
  const author = who(v.authors || [], changed);              // a program that was started before an update does not send them yet
  const parts = v.topics.map(t => part(t, v.roles, changed));
  const body = () => ({ name: author.name(), scope: parts.map(p => p.entry()) });

  async function check(event) {
    event.preventDefault();
    problem.replaceChildren();
    changed();
    parts.forEach(p => p.message.replaceChildren());
    if (!author.name()) {
      missing.replaceChildren(failed(new Error(author.ask)));
      return author.focus();
    }
    const open = parts.filter(p => !p.done());
    if (open.length) {
      open.forEach(p => p.message.replaceChildren(h("p", { class: "notice", role: "alert" }, "Please tick what you did here, or “Not my part”.")));
      open[0].box.querySelector("input").focus();
      return open[0].box.scrollIntoView({ block: "center" });
    }
    try {
      const found = await post("check-scope", { interview: v.interview, ...body() });
      found.no_question.forEach(id => parts.find(p => p.id === id).message.replaceChildren(
        h("p", "notice", "We have no question about that role here. Is there another role you had in this part? If not, you can leave it as it is.")));
      next.replaceChildren(h("div", "card",
        h("p", {}, found.limit
          ? `Up to ${found.limit} questions, about ${found.minutes} minutes. It may end sooner. You can pause at any time.`
          : "With these choices there is nothing to ask you. Is there any part you would like to talk about? If not, you can finish here. That says nothing about you."),
        v.service && h("p", "notice", `Your answers are read by an AI model (${v.service}). They are sent over the internet, with settings under which the service does not store them or use them for training. We do not tell the service which author is answering. But the text of the paper is sent along with your answers, and your name may be printed there. Please do not write your name, or anything private, in an answer. The organiser has already sent the manuscript to such a service.`),
        h("p", "small soft", "Your answers are saved on this computer. The organiser can read them and the report. The report shows what you said, in your own words. It has no score or grade."),
        h("button", { type: "button", class: "main", onclick: () => act("begin", body()) }, found.limit ? "Start the interview" : "Finish")));
      next.scrollIntoView({ block: "end" });
    } catch (e) {
      problem.replaceChildren(failed(e));
    }
  }

  show(h("h1", {}, "What did you work on?"),
    h("p", {}, "These are the parts of the manuscript, in the order of its pages. Tick everything you did. We only ask about your own part, and “Not my part” never counts against you."),
    h("form", { onsubmit: check }, author.rows, missing, parts.map(p => p.box), problem, h("button", "main", "Check my choices")),
    next);
}

// ---------- the interview ----------

function question(v) {
  const text = h("textarea", { id: "answer", "aria-labelledby": "question", oninput: () => {
    drafts.set(v.turn, text.value);
    if (drafts.has(v.turn + 1)) drafts.set(v.turn + 1, text.value);
  } });
  text.value = drafts.get(v.turn) || "";
  const extra = h("div", {}), hint = h("strong", {});
  const send = (reply, more = {}) => {
    if (reply !== "rephrase") return act("reply", { turn: v.turn, reply, text: text.value, ...more });
    drafts.set(v.turn + 1, text.value);                      // the same question in other words, so the text stays in the box
    return act("reply", { turn: v.turn, reply });
  };

  function notMine() {
    const roles = v.my_roles.map(r => ({ ...r, box: h("input", { type: "checkbox", checked: v.my_roles.length === 1 }) }));
    extra.replaceChildren(h("div", "card",
      h("p", {}, `This is what you told us about “${v.part}”. Tick what was not yours after all. If nothing is left, we stop asking about this part.`),
      roles.map(r => h("label", "choice", r.box, " ", r.text)),
      h("div", "row",
        h("button", { type: "button", class: "main", onclick: () => send("not_my_part", { not_mine: roles.filter(r => r.box.checked).map(r => r.id) }) }, "Confirm"),
        h("button", { type: "button", onclick: () => extra.replaceChildren() }, "Cancel"))));
    extra.querySelector("input").focus();
  }

  const example = v.example && h("button", { type: "button", class: "link", onclick: () => {
    text.value = v.example.text;
    drafts.set(v.turn, text.value);
    hint.textContent = v.example.reply === "answer" ? "Now press “Send”." : `Now press “${WORDS[v.example.reply]}”.`;
  } }, "Fill in the example answer");

  show(h("p", "soft small", `${v.answered} of up to ${v.limit} questions used`),
    v.break && h("p", "notice", "You have answered quite a few questions. This is a good moment for a break, if you want one."),
    h("h1", { class: "question", id: "question" }, v.question),
    text,
    h("div", "row", h("button", { type: "button", class: "main", onclick: () => send("answer") }, "Send"),
      ORDER.filter(b => v.buttons.includes(b)).map(b => h("button", { type: "button", onclick: () => b === "not_my_part" ? notMine() : send(b) }, WORDS[b]))),
    problem, extra,
    h("p", "soft small", "Every button is fine to use. Text in the box is sent too, whichever button you press, and can appear in the report. Only “What do you mean?” leaves it in the box."),
    !v.service && h("div", "notice small", "Invented example: no AI model is connected, so only the example answers can be read. ",
      example || "This question has no example answer.", " ", hint),
    h("div", "row", h("button", { type: "button", onclick: () => act("pause") }, "Pause"), stopButton()),
    earlier(v));
}

const stopButton = () => h("button", { type: "button", onclick: () => {
  const lost = draft() ? " The text in the box has not been sent and will be lost." : "";
  if (confirm(`End the interview now? You cannot open it again. What you sent is kept.${lost}`)) act("stop");
} }, "End the interview");

const earlier = v => v.earlier.length > 0 && h("details", {}, h("summary", {}, "What you said so far"),
  v.earlier.map(e => [h("p", "soft small", e.question), h("blockquote", {}, e.answer)]));

function paused(v) {
  show(h("h1", {}, "Paused"),
    h("p", {}, v.by_system ? "We had trouble reading your last answers. That is our fault and does not count against you." : "Everything you sent is saved. You can close this page and come back later with the same link."),
    draft() && h("p", "notice", "You have typed something that you have not sent. It stays in the box only while this page is open."),
    problem,
    h("div", "row", h("button", { type: "button", class: "main", onclick: () => act("resume") }, "Continue"), stopButton()),
    earlier(v));
}

const unavailable = () => show(h("h1", {}, "This interview cannot be opened"), h("p", {}, "The problem is on our side. Please tell the organiser."));

// ---------- afterwards ----------

async function finished() {
  const box = h("div", {});
  const open = async what => {
    try { box.replaceChildren(await what()); } catch (e) { box.replaceChildren(failed(e)); }
  };
  document.getElementById("page").classList.add("wide");
  show(h("h1", {}, "Thank you. The interview has ended."),
    h("div", "row no-print",
      h("button", { type: "button", onclick: () => open(report) }, "Your report"),
      h("button", { type: "button", onclick: () => open(chart) }, "The whole paper as a chart")),
    box);
  await open(report);
}

get("interview").then(draw).catch(e => show(failed(e)));
