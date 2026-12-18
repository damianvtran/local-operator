"""Self-contained Radient OAuth styling for the native Vault pickup page."""

# Match Console's AuthPage (align="start") and Radient's shared design tokens.
# Top padding keeps the mark and title still when the readout changes height.
CSS = """\
:root {
  color-scheme: dark;
  font-family: "Instrument Sans Variable", ui-sans-serif, system-ui, -apple-system, sans-serif;
  background: #090d13;
  color: #ebf0f5;
}
body {
  box-sizing: border-box;
  margin: 0;
  min-block-size: 100vh;
  min-block-size: 100dvh;
  padding: 48px 20px;
}
main {
  max-inline-size: 400px;
  margin-inline: auto;
  text-align: start;
}
main > img {
  display: block;
}
h1 {
  margin: 32px 0 0;
  font-size: 1.5rem;
  font-weight: 600;
  line-height: 1.25;
  letter-spacing: -0.016em;
  overflow-wrap: anywhere;
}
#receipt-status {
  display: block;
  margin-block-start: 24px;
}
.readout {
  display: grid;
  grid-template-columns: 1rem minmax(0, 1fr);
  align-items: start;
  gap: 8px;
  padding: 12px 14px;
  border: 1px solid #252b34;
  border-radius: 4px;
  background: #12171d;
  color: #b7bec8;
  font-size: 0.875rem;
  line-height: 1.6;
  overflow-wrap: anywhere;
}
.readout svg {
  inline-size: 1rem;
  block-size: 1rem;
  margin-block-start: 0.2rem;
}
.readout--success {
  background: #112418;
  border-color: #23643f;
  color: #4bc680;
}
.readout--empty {
  background: #29200d;
  border-color: #795f22;
  color: #eebc4a;
}
.readout--error {
  background: #321614;
  border-color: #853532;
  color: #ef6661;
}
/* Keep the whole LTR command together in RTL prose; wrap it only when it
   cannot fit the readout's text column (for example, at high zoom). */
code {
  display: inline-block;
  max-inline-size: 100%;
  overflow-wrap: anywhere;
  font-family: "JetBrains Mono Variable", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  unicode-bidi: isolate;
}
@media (min-width: 640px) {
  body { padding: 64px 24px; }
  h1 { font-size: 2rem; line-height: 1.15; letter-spacing: -0.022em; }
}
"""

# Official Console mark: radient-ml/user-console@11ee9bc67f30df1a1f26e7a13e95359d6756b304
# public/radient-icon-1024x1024.png
# Source SHA-256: a24e9cb4976ad3b6e8590bbcae10e9946e84803efc3e2e11a3da47cda32b4cb6
# Pillow 12.3.0: RGBA, resize((72, 72), LANCZOS), clear metadata, save PNG optimize=True.
# Keep the 3x mark embedded so the receipt page never fetches assets, even from the loopback server.
MARK_URI = (
    "data:image/png;base64,"
    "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"
)
