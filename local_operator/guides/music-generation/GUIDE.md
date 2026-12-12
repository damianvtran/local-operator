---
name: music-generation
description: Compose or modify music asynchronously, inspect capabilities, retain every track, and request honest cancellation.
---

# Music generation

Use `generate_music` for compositions, `modify_music` for a new composition that
keeps owned ranges, and `music_status` to inspect the durable local job or request
cancellation. These are music tools, not sound-effect synthesis.

## Availability, provider and price

Music is a paid Radient service: the public model is `radient/music`, backed by
ElevenLabs Music (`music_v2_5`) on the server, with attribution "Powered by
ElevenLabs Music" carried in the server's capability and completion details.
The estimate is $0.15 per requested minute, per variation ($0.0025 per second;
a 30 s track is about $0.075, two 30 s variations about $0.15). That figure is
an estimate for the user; the server's `cost` object is the only authority, and
`music_status(action="models")` reports the live tariff.

A persisted Radient login plus the session's background-job manager and durable
journal make the tools discoverable without network access. Core has no local
on/off switch: the SERVER owns activation (its commercial gate and attribution).
Before registering a purchase, the tool reads `/tools/music/models`; a disabled
capability returns its actual `disabled_reason` and no generation job is started.
`generate_music` and `modify_music` spend money, so they need the usual
write-tier approval; `music_status` is read-tier.

Stem separation is unavailable. Do not ask for or supply a vendor key. The
server, not a stored ElevenLabs key, routes these requests.

## Compose the song, not just the request

- Turn the user's idea into an original musical brief: genre and era, mood,
  tempo/groove, key if useful, instrumentation, recurring hook, arrangement,
  dynamics and mix. For vocals specify language, register, phrasing, harmonies
  and delivery. Choose fitting details rather than pasting a vague request.
- Music Terms §2.1: **do not forward artist, song or album names or copyrighted
  lyrics** in prompts, titles, styles, lyrics or other inputs. Translate a
  reference into musical characteristics instead. Preserve the user's exact
  rights-cleared original words and line breaks; don't silently rewrite or
  truncate. If the supplied material cannot be sent, explain and offer new words.
- When a song needs lyrics, **write original lyrics** with a singable meter,
  concrete imagery and a repeatable chorus. Supply them in `lyrics` or in
  each generated section, not buried in the prompt. Re-state the actual words
  for repeated choruses. **Give the user the lyrics too**, inline or in a
  named text file. Label them as the words requested of the singer, not a
  verified transcription: delivery and wording in the audio can differ.
- Use `generate_music` with integer `duration_ms` (3000–300000). One or two
  `variations` are separate purchases; preserve each successful child. Call
  `music_status(action="models")` for the live capabilities and price first.

Short vocal example (one generated chunk):

```json
{"title":"Pocket of Sky","duration_ms":18000,"prompt":"Early 70s folk soul, 88 BPM, brushed snare and fingerpicked guitar; intimate alto in English, double the last line softly","lyrics":"[Chorus]\nI keep a pocket of sky for you\nA little square of morning blue\nWhen all the trains have rattled through\nI keep a pocket of sky for you"}
```

**Strict instrumental**, including 2–5 minutes: use only a descriptive `prompt`
with `instrumental:true` (the server's prompt-only `force_instrumental`). No
lyrics, sections, style lists or conditioning. An instrumental style, empty
lyrics or a negative vocal style in a structured plan is **not** a guarantee.

```json
{"duration_ms":180000,"instrumental":true,"prompt":"Instrumental chamber pop, D major at 100 BPM, warm tape mix. 0:00–0:12 solo felt piano hook; 0:12–0:42 pizzicato strings answer over brushes; 0:42–1:06 full clarinet refrain; 1:06–1:36 guitar takes the verse; 1:36–2:00 half-time minor bridge; 2:00–2:36 full refrain with a new countermelody; 2:36–3:00 thin to piano and resolve."}
```

**Long vocal or structured arrangement:** above 120000 ms, split lyrics or
style-driven work into `sections` in one purchase. No global prompt, lyrics,
styles or instrumental switch alongside sections. For example, plan 180 s as
intro 12 + verse 30 + chorus 24 + verse 30 + chorus 24 + bridge 18 + final
chorus 30 + outro 12. Convert to ms and check the sum before calling. Put
common voice/tempo/production cues in each section's `styles`, changing the
instrumentation and intensity as the story develops. Each `kind:"generate"`
needs `duration_ms` 3000–120000. Maximum 30 sections; each generated chunk
allows 30 lyric lines of 200 characters each and 50 entries per `styles` or
`negative_styles` list (a top-level prompt with lyrics occupies one style).

## Inspiration and edits

- For an owned completed track use the public `source.request_id` from the
  completion or `music_status`, **not** the local job ID or attachment digest.
  For an approved ready upload use `source.reference_id` instead. Use exactly
  one ID, paired with `range:{start_ms,end_ms}` inside the **measured** audio,
  spanning at least 50 ms. Never send URLs or upstream IDs.
- Inspiration: `generate_music` + `operations.conditioning`. A source slice
  up to 30000 ms guides new audio and adds **no** duration. `condition_strength`
  (low/medium/high/xhigh) needs that slice; `context_adherence` (low/medium/high)
  controls how the chunk follows its neighbors. Example section:

```json
{"kind":"generate","duration_ms":20000,"source":{"request_id":"aud_example"},"range":{"start_ms":3000,"end_ms":12000},"condition_strength":"medium","context_adherence":"high","styles":["driving folk","warm strings"],"lyrics":"[Chorus]\nHold the gate until the morning\nLeave the porch light swinging low"}
```

- For a **retained** passage use `modify_music` with at least one `keep`.
  Kept lengths **do** count: this replaces the middle of a 30 s track while
  retaining the first and last 5 s. No sample-perfect splice is promised.

```json
{"duration_ms":30000,"sections":[{"kind":"keep","source":{"request_id":"aud_example"},"range":{"start_ms":0,"end_ms":5000}},{"kind":"generate","duration_ms":20000,"styles":["muted piano","rubato"]},{"kind":"keep","source":{"request_id":"aud_example"},"range":{"start_ms":25000,"end_ms":30000}}]}
```

- For a precise trim, fade, gain, mix or splice of **any** sound, work locally:
  inspect the source and duration, render a new file with an available audio
  library or ffmpeg, then verify duration, levels and playback. Never overwrite
  the original. `generate_sound_effect` is text-to-sound, not an audio editor.

## Paid local reference upload

Upload only when the user explicitly requests use of a particular rights-cleared
recording, with `upload_reference` enabled and the live tariff available.
`upload_music_reference` accepts one local `path` or audio `attachment`
digest. Select an optional millisecond
`range` on a longer recording, e.g. `{"path":"demo.wav","range":{"start_ms":15000,"end_ms":35000}}`.
The selected 10–30 s become mono 24 kHz PCM16 WAV; all later ranges on this
clip start at zero. Radient sends the clip to ElevenLabs, which stores and
screens it. Disclose the upload fee ($0.0025/s, half on copyright rejection)
and the separate generation charge; report the actual billed amount or uncertainty.
In Ask, the tool shows one review of the measured clip, digest, destination,
price and rights. In Auto (including `--yolo`), the requested upload proceeds
without a dialog. Do not ask separately for confirmation in either mode. Never
bypass a denial or unavailable gate. Without a rights-cleared upload request,
use descriptive inspiration and say no audio reference was submitted.

Use only `ready` references. Pending, interrupted or unknown is **not free**:
never re-upload to check. Use `upload_music_reference(action="status", upload_id=...)`
or `reference_id=...`; omit both to check the most recent local receipt even
after a lost response. `action="revoke"` requires the public `reference_id`;
only on explicit request, this blocks future use, not vendor storage or prior
charges. It neither deletes ElevenLabs' copy nor issues a refund.

The submission returns promptly with a local job ID; work runs detached on the
ordinary job manager. `music_status(action="models")` reports live capability
reasons. `music_status(job_id=...)` follows an interrupted observation and does not
buy a replacement song. The durable transcript records the purchase's original
idempotency key before submission, so uncertain responses/restarts reuse that key.
No bearer token or signed playback grant is persisted in the recovery record.

## Cancellation, money and files

Turn Stop and session teardown stop neither an accepted provider composition nor
its purchased result. Explicit job cancellation requests the server's best-effort
stop. A queued job may stop before spend; a running composition can still finish
and be charged. The runtime retains an observer and registers any returned audio.
Never describe `requested: true` as a refund or a guaranteed upstream stop.

Only the server's versioned `cost` object is money authority. Its requested-ms
fixed quote is not an upstream invoice or a price derived from MP3 duration.
A quote stays estimated until the server reports a billed receipt; unknown does
not mean zero. Stable per-child spend revisions keep replay from adding a second
ledger line.

All returned audio is hash/size checked and registered through the existing
audio attachment store, which creates waveform sidecars. Completion details keep
track/variant/role identities, individual costs and approved attribution. Existing
chat, Files, Canvas and highlights consume the same audio artifacts. Partial
registration failures preserve successful siblings and allow a later status follow
to retrieve missing purchased output without resubmission. No autoplay is used.
