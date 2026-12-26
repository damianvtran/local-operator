/**
 * Regenerate src/lib/mark.ts and the inline favicon <link> in index.html from
 * public/mark.png.
 *
 * The header mark is inlined as a data URI so it needs no request: over an
 * identity-proxied tunnel (Cloudflare Access) a /mark.png fetch is itself
 * gated, so the <img> got a 302 HTML body and rendered the broken-image
 * glyph. Run after replacing public/mark.png (also runs in `prebuild`). The
 * matching daemon-side copy (local_operator/mobile/daemon.py::_mark_data_uri)
 * reads the same PNG from mobile/static/, so both surfaces stay the one image.
 *
 * The tab favicon is inlined for the same reason PLUS desktop tab behaviour:
 * Electron/Chromium's page-favicon-updated ignores apple-touch-icon and probes
 * /favicon.ico, which 404'd (and over Cloudflare Access a cookieless fetch of
 * /favicon.ico gets a 302-to-IdP HTML body). An inline `data:` <link rel="icon">
 * needs no request behind Access or pre-auth and sorts ahead of http(s) URLs in
 * TabFaviconStore candidates. It lives between fixed `lo-favicon` marker
 * comments so prebuild rewrites exactly that span and is byte-for-byte
 * idempotent (a dirty `git diff` after prebuild fails clean-tree checks).
 * The relative `href="favicon.ico"` <link> stays OUTSIDE the markers: it is a
 * static URL (independent of PNG bytes) that serves direct .ico fetchers which
 * ignore data: URIs, so this script must never rewrite or duplicate it.
 */
import { readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

const START = "<!-- lo-favicon:start -->";
const END = "<!-- lo-favicon:end -->";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const png = readFileSync(join(root, "public", "mark.png"));
const b64 = png.toString("base64");
const out = `/** The LO mark as a data URI — inlined so it needs no request. Over an
 * identity-proxied tunnel (Cloudflare Access) a /mark.png fetch is itself
 * gated, so the header <img> got a 302 HTML body and showed the broken-image
 * glyph. Inline renders behind Access and pre-auth alike. Generated from
 * public/mark.png by scripts/inline-mark.mjs; do not hand-edit the string.
 */
export const MARK_DATA_URI = "data:image/png;base64,${b64}";
`;
writeFileSync(join(root, "src", "lib", "mark.ts"), out);

const indexPath = join(root, "index.html");
const html = readFileSync(indexPath, "utf8");
const startIdx = html.indexOf(START);
const endIdx = html.indexOf(END);
if (
  startIdx === -1 ||
  endIdx === -1 ||
  endIdx < startIdx ||
  html.indexOf(START, startIdx + START.length) !== -1 ||
  html.indexOf(END, endIdx + END.length) !== -1
) {
  throw new Error(
    "index.html must contain exactly one ordered lo-favicon:start / lo-favicon:end marker pair",
  );
}
// Preserve the line's existing leading indentation before START; the generated
// block uses two tabs to match index.html's <head> child indentation.
const block = `${START}\n\t\t<link rel="icon" type="image/png" sizes="256x256" href="data:image/png;base64,${b64}" />\n\t\t${END}`;
const nextHtml =
  html.slice(0, startIdx) + block + html.slice(endIdx + END.length);
if (nextHtml !== html) {
  writeFileSync(indexPath, nextHtml);
}
console.log(
  `src/lib/mark.ts and index.html favicon regenerated (${png.length} bytes)`,
);
