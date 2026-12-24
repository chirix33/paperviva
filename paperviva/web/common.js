// Small helpers. Every text from the paper or an author goes in as text, never as HTML.

/** h("p", "soft", "Hello ", h("b", "", "you")). The second value is a class name or an object. */
export function h(tag, props, ...children) {
  const e = document.createElement(tag);
  if (typeof props === "string") props = { class: props };
  for (const [k, v] of Object.entries(props || {})) {
    if (v === false || v === null || v === undefined || v === "") continue;
    if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v === true ? "" : v);
  }
  e.append(...children.flat(Infinity).filter(c => c || c === 0));
  return e;
}

/** The same for parts of a drawing. */
export function s(tag, props, text) {
  const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(props || {})) e.setAttribute(k, v);
  if (text) e.textContent = text;
  return e;
}

export const show = (...children) => document.getElementById("page").replaceChildren(...children.flat(Infinity).filter(Boolean));

const base = location.pathname.split("/").slice(0, 3).join("/") + "/api/";      // "/author/<code>/api/"
export const address = what => base + what;

async function call(what, options) {
  let answer, body;
  try {
    answer = await fetch(base + what, options);
    body = await answer.json();
  } catch {
    throw new Error("We lost the connection to PaperViva. Everything you sent before is saved. Please try again.");
  }
  if (!answer.ok) throw new Error(body.error);
  return body;
}
export const get = what => call(what);
export const post = (what, body = {}) => call(what, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

/** The name goes along in a form that every header can hold. */
export const sendPdf = (what, file) => call(what, { method: "POST", headers: { "Content-Type": "application/pdf", "X-File-Name": encodeURIComponent(file.name) }, body: file });

export const pages = list => list.length ? (list.length > 1 ? "pages " : "page ") + list.join(", ") : "";
export const onPage = page => page ? `page ${page}` : "page not known";
export const failed = error => h("p", { class: "notice", role: "alert" }, error.message);
