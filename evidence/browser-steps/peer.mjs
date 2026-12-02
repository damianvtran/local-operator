// Scratch loopback browser host for the batching benchmark. NOT a product file.
//
// Ownership + open/goto/close run through the repo's own disposable fixture
// (extension/tests/fixtures/ownership.mjs: the REAL bundled nav.ts and
// ownership.ts over an in-memory chrome.*). That fixture omits page-action
// bodies, so the page actions the benchmark needs (read/type/click/snapshot/
// press) are MODELLED here over three static HTML files, returning the same
// result keys the extension's commands return (input.ts/read.ts/nav.ts).
import http from "node:http";
import { readFileSync } from "node:fs";
import { join } from "node:path";
const { fixture } = await import(process.env.FIXTURE_MODULE);
const PAGES = process.env.PAGES_DIR;
const f = await fixture();
const pages = new Map(); // surface token -> {url, values}
let calls = [];
let nextError = null; // {method, code, message, data} — fails the next matching call once
const html = (url, values) => {
  const name = new URL(url).pathname.split("/").at(-1) || "form.html";
  let text = readFileSync(join(PAGES, name), "utf8");
  for (const key of ["name", "email", "qty"]) text = text.replaceAll(`{{${key}}}`, values?.[key] ?? "");
  return text;
};
const titleOf = h => (h.match(/<title>(.*?)<\/title>/s)?.[1] ?? "").trim();
const textOf = (h, selector) => {
  let body = h.replace(/^[\s\S]*<body>/, "").replace(/<\/body>[\s\S]*$/, "");
  if (selector && selector.startsWith("#")) {
    const m = body.match(new RegExp(`<[a-z0-9]+[^>]*id="${selector.slice(1)}"[^>]*>([\\s\\S]*?)<\\/`));
    if (!m) throw { code: "element_not_found", message: `selector ${selector} matched nothing`, data: { matched: 0 } };
    body = m[1];
  }
  return body.replace(/<[^>]+>/g, " ").replace(/[ \t\u00a0]+/g, " ").replace(/\s*\n\s*/g, "\n").trim();
};
const has = (h, selector) => selector.startsWith("#") && new RegExp(`id="${selector.slice(1)}"`).test(h);
function pageAction(method, params) {
  const page = pages.get(params.tab);
  if (!page) throw { code: "tab_closed", message: "no such surface" };
  const h = html(page.url, page.values);
  const meta = () => ({ url: page.url, title: titleOf(html(page.url, page.values)) });
  if (method === "read") return { text: textOf(h, params.selector), ...meta() };
  if (method === "snapshot") return { snapshot: textOf(h).split("\n").map((l, i) => `[e${i + 1}] ${l}`).join("\n"), ...meta() };
  if (method === "type" || method === "click") {
    if (/^e\d+$/.test(params.selector ?? "")) throw { code: "element_not_found", message: "snapshot ref is stale" };
    if (!has(h, params.selector ?? "")) throw { code: "element_not_found", message: `selector ${params.selector} matched nothing`, data: { matched: 0 } };
  }
  if (method === "type") {
    page.values[params.selector.slice(1)] = params.text;
    return { value: params.text, ...meta(), resolved: { by: "css" } };
  }
  if (method === "click") {
    let navigated = false;
    const base = new URL(page.url);
    if (params.selector === "#submit") { page.url = new URL("/confirm.html", base).href; navigated = true; }
    if (params.selector === "#status") { page.url = new URL("/status.html", base).href; navigated = true; }
    return { navigated, ...meta(), resolved: { by: "css" } };
  }
  if (method === "press") return { ...meta() };
  return null;
}
const server = http.createServer(async (request, response) => {
  if (request.headers["x-bridge-key"] !== process.env.BROWSER_FIXTURE_KEY) { response.writeHead(401).end("unauthorized"); return; }
  const chunks = [];
  for await (const chunk of request) chunks.push(chunk);
  const body = chunks.length ? JSON.parse(Buffer.concat(chunks).toString()) : {};
  response.setHeader("content-type", "application/json");
  if (request.url === "/fixture") {
    if (body.captureCalls) calls = [];
    if (body.nextError !== undefined) nextError = body.nextError;
    response.end(JSON.stringify({ tabs: f.tabs.size, calls })); return;
  }
  try {
    // Recorded for the wire assertions: method + the display/identity keys
    // only. `text` is recorded as a LENGTH, never the value (a secret_ref
    // resolves into it), and owner_proof is never recorded.
    const p = body.params ?? {};
    calls.push({ method: body.method, intent: p.intent, turn: p.turn, turn_started_at: p.turn_started_at,
      selector: p.selector, url: p.url, text_len: typeof p.text === "string" ? p.text.length : undefined,
      keys: Object.keys(p).sort() });
    if (nextError && nextError.method === body.method) { const e = nextError; nextError = null; throw e; }
    let result = await f.call(body.method, body.params);
    if (body.method === "open" || body.method === "goto") {
      const token = result.tab ?? body.params.tab;
      const page = pages.get(token) ?? { values: {} };
      page.url = body.params.url; pages.set(token, page);
      result = { ...result, url: page.url, title: titleOf(html(page.url, page.values)) };
    } else if (body.method === "close") { pages.delete(body.params?.tab); }
    else if (["read", "snapshot", "type", "click", "press"].includes(body.method)) { result = pageAction(body.method, body.params ?? {}); }
    response.end(JSON.stringify({ id: body.id, ok: true, result }));
  } catch (error) {
    if (process.env.BAB_DEBUG) console.error("ERR", body.method, JSON.stringify(Object.keys(body.params ?? {})), error.code, error.message, JSON.stringify(error.data ?? {}));
    response.end(JSON.stringify({ id: body.id, ok: false, error: { code: error.code ?? "internal", message: error.message ?? String(error), data: error.data ?? {} } }));
  }
});
server.listen(0, "127.0.0.1", () => console.log(JSON.stringify({ port: server.address().port })));
process.on("SIGTERM", () => server.close(async () => { await f.close(); process.exit(0); }));
