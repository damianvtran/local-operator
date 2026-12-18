// Throwaway fake relay for the ask-arrival evidence. NOT committed.
// Serves a built relay bundle (argv[2]) and the handful of routes the page needs, with
// synthetic ids only (s-71c4, s-52d1, a-3f07, a-9a2c). Control: GET /__ctl/<cmd>?... .
import http from "node:http";
import { readFileSync, existsSync, statSync } from "node:fs";
import { join, extname } from "node:path";

const dist = process.argv[2];
const SC = JSON.parse(readFileSync(new URL("./sc.json", import.meta.url), "utf8"));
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
    const runCmd = url.searchParams.get("run") || (SC[url.searchParams.get("sc")] ?? ""), stretch = url.searchParams.get("stretch") || "";
    const route = url.searchParams.get("route") || "/", fs = url.searchParams.get("fs") || "100", theme = url.searchParams.get("theme") || "";
    res.writeHead(200, { "content-type": "text/html" });
    res.end(`<!doctype html><meta charset=utf-8><body style="margin:0;background:#ddd;display:flex;flex-direction:column;align-items:center">
<div style="font:11px sans-serif;padding:3px"><input id=cmd size=70 placeholder="harness: click:X;fill:placeholder=text;ctl:raise?...;wait:ms"><button id=run>run</button> <span id=out></span></div>
<iframe id=f width=390 height=${JSON.stringify(url.searchParams.get("h")||"844").replace(/"/g,"")} style="border:6px solid #111;border-radius:26px;background:#fff;transform:scale(.8);transform-origin:top center;margin:6px 0 -160px"></iframe>
<script>
if (${JSON.stringify(theme)}) localStorage.setItem("lo-mobile-theme", ${JSON.stringify(theme)}); else localStorage.removeItem("lo-mobile-theme");
const f=document.getElementById("f"); f.src="/#"+${JSON.stringify(route)};
f.addEventListener("load",()=>{ const d=f.contentDocument; /* HARNESS SHIM (visibility): the capture tab is backgrounded, so the browser reports hidden. */ Object.defineProperty(d,"visibilityState",{get:()=>"visible",configurable:true}); Object.defineProperty(d,"hidden",{get:()=>false,configurable:true}); d.documentElement.style.fontSize=${JSON.stringify(fs)}+"%";
 /* HARNESS SHIM (timers): stretch only the named delays (ms) so a still can be taken of a state the page holds for 1.2-4 s. */
 const st=new Set(${JSON.stringify(stretch)}.split(",").filter(Boolean).map(Number)); const w=f.contentWindow; const orig=w.setTimeout.bind(w); w.setTimeout=(fn,ms,...a)=>orig(fn, st.has(ms)? ms*40: ms, ...a);
 if(${JSON.stringify(runCmd)} && !window.__ran){ window.__ran=1; setTimeout(()=>{ document.getElementById("cmd").value=${JSON.stringify(runCmd)}; document.getElementById("run").click(); }, 1200); } });
const sleep=(ms)=>new Promise(r=>setTimeout(r,ms));
const find=(label)=>{ const d=f.contentDocument; const all=[...d.querySelectorAll("button,[role=tab],[role=radio],a")]; return all.find(x=>x.getAttribute("aria-label")===label||x.getAttribute("data-testid")===label||x.textContent.trim()===label||(x.getAttribute("role")==="radio"&&x.textContent.trim().startsWith(label))); };
document.getElementById("run").onclick=async()=>{ const out=document.getElementById("out"); out.textContent="running";
 for (const step of document.getElementById("cmd").value.split(";")) { const i=step.indexOf(":"); const k=step.slice(0,i), v=step.slice(i+1);
  if(k==="wait") await sleep(Number(v)); else if(k==="ctl") await fetch("/__ctl/"+v);
  else if(k==="measure"){ const d=f.contentDocument; const r=(sel)=>{const e=d.querySelector(sel); return e?Math.round(e.getBoundingClientRect().top*10)/10:null;}; const send=[...d.querySelectorAll("button")].find(x=>/Send answer/.test(x.textContent)); const dec=[...d.querySelectorAll("button")].find(x=>x.textContent.trim()==="Decline"); const show=d.querySelector('[data-testid="ask-sheet-arrived-show"]'); const strip=d.querySelector('[data-testid="ask-sheet-arrived"]'); const hd=(e)=>e?[Math.round(e.getBoundingClientRect().top*10)/10,Math.round(e.getBoundingClientRect().bottom*10)/10]:null; await fetch("/__ctl/log?"+encodeURIComponent(JSON.stringify({m:v,panel:hd(d.querySelector(".lo-sheet-panel")),cardTop:r('[data-testid="ask-card"]'),send:hd(send),decline:hd(dec),show:hd(show),strip:hd(strip),dismiss:hd([...d.querySelectorAll("button")].find(x=>/^Dismiss/.test(x.textContent.trim()))),vh:f.contentWindow.innerHeight}))); }
  else if(k==="click"){ const el=find(v); if(!el){ out.textContent="NOT FOUND "+v; return; } el.click(); await sleep(150); }
  else if(k==="fill"){ const [ph,...t]=v.split("="); const el=[...f.contentDocument.querySelectorAll("input,textarea")].find(x=>x.placeholder===ph); const set=Object.getOwnPropertyDescriptor(Object.getPrototypeOf(el),"value").set; set.call(el,t.join("=")); el.dispatchEvent(new Event("input",{bubbles:true})); await sleep(100);} }
 out.textContent="done"; };
</script>`);
    return;
  }
  if (p.startsWith("/__ctl/")) {
    const cmd = p.slice(7);
    const q = url.searchParams;
    if (cmd === "raise") {
      const mins = Number(q.get("mins") || 41);
      asks.push(mkAsk(q.get("id"), q.get("session"), q.get("q") || "Which sequencing do you want?", {
        urgent: q.get("urgent") === "1", status: q.get("status") || "open", expires_at: now() + mins * 60000,
        created_at: now() - Number(q.get("age") || 0) * 1000,
        ...(q.get("status") === "answered" ? { delivered: true, answers: { q1: ["Ship it first"] }, answered_at: now() } : {}),
      }));
      pushAll();
    } else if (cmd === "timeout") {
      asks = asks.map((a) => (a.ask_id === q.get("id") ? { ...a, status: "timed_out" } : a)); pushAll();
    } else if (cmd === "log") { console.log("MEASURE", decodeURIComponent(req.url.split("?")[1] || "")); }
    else if (cmd === "answer") {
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
  const c = p.match(/^\/api\/sessions\/([^/]+)\/command$/);
  if (c && req.method === "POST") {
    let body = ""; req.on("data", (d) => (body += d)); req.on("end", () => {
      const op = JSON.parse(body || "{}");
      const status = { ask_respond: "answered", ask_decline: "declined", ask_dismiss: "dismissed" }[op.op];
      if (status) {
        asks = asks.map((a) => (a.ask_id === op.ask_id ? { ...a, status, delivered: true, ...(op.op === "ask_respond" ? { answers: op.answers } : {}), ...(op.op === "ask_dismiss" ? { dismissed_at: now(), dismissed_reason: op.reason || "moot" } : {}) } : a));
        pushAll();
      }
      res.writeHead(200, { "content-type": "application/json" });
      res.end(JSON.stringify({ ok: true, detail: status === "answered" ? "answered" : status || "ok" }));
    });
    return;
  }
  if (p === "/api/asks") { console.log("GET /api/asks", new Date().toISOString()); res.writeHead(200, { "content-type": "application/json" }); res.end(JSON.stringify({ asks })); return; }
  if (p === "/api/notifications") { res.writeHead(200, { "content-type": "application/json" }); res.end(JSON.stringify({ items: [], waiting: [], observed: [], next_cursor: null, unread_count: 0, waiting_count: 0 })); return; }
  if (p.startsWith("/api/")) { res.writeHead(404, { "content-type": "application/json" }); res.end(JSON.stringify({ detail: "not here" })); return; }
  let file = join(dist, p === "/" ? "index.html" : p);
  if (!existsSync(file) || !statSync(file).isFile()) file = join(dist, "index.html");
  res.writeHead(200, { "content-type": MIME[extname(file)] || "application/octet-stream" });
  res.end(readFileSync(file));
}).listen(port, "127.0.0.1", () => console.log("fake relay", dist, port));
