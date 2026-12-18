// Throwaway fake relay for the ask-arrival evidence. NOT committed.
// Serves a built relay bundle (argv[2]) and the handful of routes the page needs, with
// synthetic ids only (s-71c4, s-52d1, a-3f07, a-9a2c). Control: GET /__ctl/<cmd>?... .
import http from "node:http";
import { readFileSync, existsSync, statSync } from "node:fs";
import { join, extname } from "node:path";

const dist = process.argv[2];
const port = Number(process.argv[3]);
const MIME = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml", ".json": "application/json", ".woff2": "font/woff2" };
const now = () => Date.now();

const names = { "s-71c4": "Release notes", "s-52d1": "Invoice export" };
let version = 10;
let asks = []; // {ask_id, session_id, ...}
let listClients = new Set();
let projClients = new Map(); // res -> sessionId
let refuseStreams = false;

const mkAsk = (id, sid, q, extra = {}) => ({
  ask_id: id, session_id: sid, cwd: "/work", created_at: now(), expires_at: now() + 41 * 60000, timeout_s: 2460,
  urgent: false, status: "open", delivered: false, runtime_live: true, durable: true,
  questions: [{ id: "q1", question: q, options: [{ label: "Ship it first", description: "" }, { label: "Write the notes first", description: "" }], multi: false, secret: false, persist: false }],
  ...extra,
});

const openCount = (sid) => asks.filter((a) => a.session_id === sid && a.status === "open").length;
const summary = (sid, i) => ({
  session_id: sid, section: "active", conversation_name: names[sid], cwd: "/work", model_label: "model", streaming: false,
  needs_attention: false, unseen: false, pending_kind: openCount(sid) ? "ask" : "", subagents_running: 0, todos_open: 0,
  mtime: now() / 1000 - i * 60, asks_open: openCount(sid),
});
const listFrame = () => ({
  sessions: Object.keys(names).map(summary),
  capabilities: { features: { notifications: true, notifications_seen: true } },
  notifications: { unread_count: 0, waiting_count: 0, waiting_unread_count: 0, high_water: 0 },
});
const projection = (sid) => ({
  session_id: sid, pid: 1, kind: "tui", conversation_name: names[sid], cwd: "/work", model_label: "model", model_selector: "m",
  effort: "", effort_ladder: [], streaming: false, activity: "", activity_started_s: 0, stop_reason: "", queued_count: 0,
  ended: false, degraded: false,
  transcript: [
    { id: "u1", kind: "user", text: "Draft the release notes for 0.9 and sequence the rollout.", final: true, details: {} },
    { id: "m1", kind: "assistant", text: "I have drafted the notes. Before I publish them I need to know the order you want.", final: true, details: {} },
  ],
  todos: [], subagents: [], pending: null, pending_count: 0, usage: {}, version: ++version,
  asks: asks.filter((a) => a.session_id === sid).map(({ session_id, cwd, ...rest }) => rest),
  asks_open: openCount(sid),
});
const send = (res, event, data) => res.write(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);
const pushAll = () => {
  for (const res of listClients) send(res, "sessions", listFrame());
  for (const [res, sid] of projClients) send(res, "projection", projection(sid));
};
const sse = (req, res, onOpen, onClose) => {
  if (refuseStreams) { res.writeHead(503); res.end(); return; }
  res.writeHead(200, { "content-type": "text/event-stream", "cache-control": "no-cache", connection: "keep-alive" });
  onOpen(res);
  const ka = setInterval(() => res.write(": ka\n\n"), 4000);
  req.on("close", () => { clearInterval(ka); onClose(res); });
};

http.createServer((req, res) => {
  const url = new URL(req.url, "http://x");
  const p = url.pathname;
  if (p === "/__frame") {
    const route = url.searchParams.get("route") || "/", fs = url.searchParams.get("fs") || "100", theme = url.searchParams.get("theme") || "";
    res.writeHead(200, { "content-type": "text/html" });
    res.end(`<!doctype html><meta charset=utf-8><body style="margin:0;background:#ddd;display:flex;justify-content:center;padding:0">
<button id=tapanswer style="position:fixed;left:4px;top:4px;font-size:11px">harness: tap Answer</button>
<iframe id=f width=390 height=844 style="border:6px solid #111;border-radius:26px;background:#fff;transform:scale(.8);transform-origin:top center;margin:6px 0 0"></iframe>
<script>
if (${JSON.stringify(theme)}) localStorage.setItem("lo-mobile-theme", ${JSON.stringify(theme)}); else localStorage.removeItem("lo-mobile-theme");
const f=document.getElementById("f"); document.getElementById("tapanswer").onclick=()=>{ const b=[...f.contentDocument.querySelectorAll('[data-testid="ask-arrival"] button')].find(x=>x.textContent.trim()==="Answer"); if(b) b.click(); }; f.src="/#"+${JSON.stringify(route)};
f.addEventListener("load",()=>{ const d=f.contentDocument; /* HARNESS SHIM: this capture tab is backgrounded, so the browser reports hidden; the page correctly shows no banner while hidden. Pin visible so the foreground rule can be exercised. */ Object.defineProperty(d,"visibilityState",{get:()=>"visible",configurable:true}); Object.defineProperty(d,"hidden",{get:()=>false,configurable:true}); d.documentElement.style.fontSize=${JSON.stringify(fs)}+"%"; });
</script>`);
    return;
  }
  if (p.startsWith("/__ctl/")) {
    const cmd = p.slice(7);
    const q = url.searchParams;
    if (cmd === "raise") {
      asks.push(mkAsk(q.get("id"), q.get("session"), q.get("q") || "Which sequencing do you want?", { urgent: q.get("urgent") === "1" }));
      pushAll();
    } else if (cmd === "answer") {
      asks = asks.filter((a) => a.ask_id !== q.get("id")); pushAll();
    } else if (cmd === "drop") { // lose every stream and refuse new ones
      refuseStreams = true;
      for (const r of [...listClients, ...projClients.keys()]) r.destroy();
    } else if (cmd === "restore") { refuseStreams = false; }
    else if (cmd === "reset") { asks = []; pushAll(); }
    res.writeHead(200); res.end("ok"); return;
  }
  if (p === "/api/sessions/events") return sse(req, res, (r) => { listClients.add(r); send(r, "sessions", listFrame()); }, (r) => listClients.delete(r));
  const m = p.match(/^\/api\/sessions\/([^/]+)\/events$/);
  if (m) return sse(req, res, (r) => { projClients.set(r, m[1]); send(r, "projection", projection(m[1])); }, (r) => projClients.delete(r));
  if (p === "/api/asks") { console.log("GET /api/asks", new Date().toISOString()); res.writeHead(200, { "content-type": "application/json" }); res.end(JSON.stringify({ asks })); return; }
  if (p === "/api/notifications") { res.writeHead(200, { "content-type": "application/json" }); res.end(JSON.stringify({ items: [], waiting: [], observed: [], next_cursor: null, unread_count: 0, waiting_count: 0 })); return; }
  if (p.startsWith("/api/")) { res.writeHead(404, { "content-type": "application/json" }); res.end(JSON.stringify({ detail: "not here" })); return; }
  let file = join(dist, p === "/" ? "index.html" : p);
  if (!existsSync(file) || !statSync(file).isFile()) file = join(dist, "index.html");
  res.writeHead(200, { "content-type": MIME[extname(file)] || "application/octet-stream" });
  res.end(readFileSync(file));
}).listen(port, "127.0.0.1", () => console.log("fake relay", dist, port));
