# clipcli

`clipcli` is a local-first command line pipeline for turning long videos into short-form clips and marketing montages. It combines transcription, AI clip planning, vertical rendering, captions, AI voiceover, optional speech enhancement, optional licensed music and sound beds, and optional SeedDance b-roll generation.

It is designed for creators and teams who want a practical, scriptable workflow instead of a hosted editing product.

## Features

- Transcribe source videos with WhisperX.
- Ask Gemini to select source-grounded clip ranges and metadata.
- Or plan fully on-device with `--planner gemma`: Gemma 4 12B on MLX watches sampled keyframes and listens to the soundtrack (native image + audio inputs) — no upload, no API key.
- Build ~30s marketing montages: the planner watches the video, picks shots, writes a voiceover script and on-screen key messages (`clipcli promo`).
- Ground promo planning in a production document (`--doc` run of show / brief) and reuse its embedded images (logos, banners) as scene assets.
- Build a video from a storyboard alone, with no source footage at all (`clipcli storyboard`): every scene brings its own asset — a screen recording, a still, a generated shot.
- Make the footage too: `clipcli capture` records a running web app (real routes, scripted actions, a drawn cursor), and `clipcli motion` renders built scenes — diagrams, data flows, device mockups — from HTML against a bundled design kit.
- Mix branded scene assets into montages: fetch real logos/images online, generate stills with Nano Banana Pro (Gemini image models), reuse local recordings, or generate animated shots with Gemini Omni Flash or SeedDance 2.0 (text- or image-to-video).
- Synthesize the voiceover with Gemini TTS (or macOS `say`) and cut scene lengths to the narration.
- Direct generated shots with real shot grammar (subject / camera / lighting / style) under one plan-wide `visual_style`, so the montage cuts like one film.
- Keep each generated scene's own soundtrack (Omni generates audio with the picture) loudness-matched and ducked under the narration, and snap scene cuts onto the music's beats.
- Fall back to deterministic transcript-based clip planning when AI planning returns no clips.
- Understand footage before planning: one Gemini 4 pass that watches and listens to the whole video (`clipcli analyze`) — shots snapped to locally detected cuts, speech attributed to named speakers, the strongest moments — cached, and grounding both promo and clip planning.
- Render vertical social clips with ffmpeg.
- Auto-crop around the speaker with face detection.
- Burn in ASS captions from word-level transcript timings.
- Enhance rough speech audio with DeepFilterNet plus ffmpeg mastering.
- Score a montage with a bespoke Lyria 3.5 underscore, or search Freesound for licensed music and sound beds; either is mixed with sidechain ducking.
- Generate SeedDance 2.0 b-roll through fal.ai or Ark/Volcengine.
- Reuse transcript and plan artifacts so expensive stages do not need to run every time.

## How It Works

```text
source video (+ optional production document)
  -> ffmpeg audio extraction
  -> WhisperX transcript
  -> Gemini (cloud) or Gemma 4 on MLX (local) clip plan, or fallback plan
  -> captions and optional b-roll references
  -> ffmpeg render
  -> optional audio enhancement
  -> optional sound-bed mix
  -> final MP4 clips
```

Generated artifacts are written under the selected output directory:

```text
outputs/my-video/
  transcript.json
  plan.json
  clips/
  broll/
  work/
```

## Commands

`clipcli` has a dozen subcommands. Run `clipcli <command> --help` for the full option list of any of them.

| Command | What it does |
|---------|--------------|
| `clipcli generate <video>` | Full short-form pipeline: transcribe → plan clips → render vertical clips with captions (optionally b-roll, audio enhancement, sound beds). |
| `clipcli promo <video>` | Build a ~30–70s marketing montage: multi-shot edit, AI voiceover, on-screen key messages, music, end card. Supports `--doc` grounding, video-understanding grounding (on by default), and scene assets (logos / generated stills / generated video). |
| `clipcli analyze <video>` | Understand the footage in one Gemini 4 pass over picture and sound: shots (snapped to local cuts, with descriptions, on-screen text, visual scores), attributed speech, and the strongest moments, cached as `analysis.json`. |
| `clipcli storyboard <plan.json>` | Build a video from a plan alone — no source footage. Every scene carries its own asset (local screen recording, still, generated shot, logo card). |
| `clipcli still <prompt>` | Draw one still with Nano Banana — the seed frame a storyboard scene animates, or a background it shows. |
| `clipcli motion <scene.html>` | Render a built scene — a system diagram, a data flow, a phone mockup — from HTML to video. |
| `clipcli capture <shots.json>` | Record a running web app as footage: real routes, scripted actions, a cursor that moves like a hand. |
| `clipcli motion-check <scenes...>` | Lay out every built scene's final frame in seconds, on a labelled contact sheet, and flag layout faults (off-frame, squeezed, clipped, under the captions). |
| `clipcli critique <video>` | Gemini 4 watches and listens to a finished cut against its intended narration and files what is wrong (narration, forbidden terms, visuals, text, timing, audio) as review notes, scene by scene. |
| `clipcli review <video>` | Watch a cut and speak notes at it; each one is filed with its timecode, the frame on screen, and the scene and source file that made it. |
| `clipcli plan <transcript>` | Select and score clips from an existing transcript with Gemini (cloud) or Gemma 4 (`--planner gemma`, local MLX). |
| `clipcli normalize-transcript <whisperx.json>` | Convert a raw WhisperX JSON into clipcli's transcript format. |
| `clipcli validate-plan <plan.json>` | Validate and normalize a clip plan without calling any API. |

`generate`, `promo`, and `analyze` take a source video; `storyboard` takes only a plan; `still` takes only a prompt; `plan`/`validate-plan`/`normalize-transcript` work on JSON artifacts so you can iterate without re-running expensive stages.

## Requirements

- Python 3.11+
- ffmpeg and ffprobe
- Optional: WhisperX for transcription
- Optional: DeepFilterNet for speech enhancement
- Optional: Gemini API key for cloud AI clip planning
- Optional: Apple Silicon + `pip install -e '.[local]'` (mlx-vlm) for local Gemma 4 multimodal planning
- Optional: Freesound API key for sound-bed search
- Optional: fal.ai or Ark/Volcengine credentials for SeedDance b-roll

Install ffmpeg on macOS:

```bash
brew install ffmpeg
```

## Install

Create and activate a virtual environment:

```bash
python -m venv .venv
. .venv/bin/activate
pip install -e '.[transcribe,dev]'
```

For speech enhancement support:

```bash
pip install -e '.[audio]'
```

For built scenes (`clipcli motion`) and screen capture (`clipcli capture`):

```bash
pip install -e '.[motion]'
playwright install chromium   # the bundled headless shell cannot record video
```

If you use `uv`:

```bash
uv pip install --python .venv/bin/python -e '.[transcribe,audio,dev]'
```

## Configuration

Copy the example environment file and fill only the providers you need:

```bash
cp .env.example .env.local
```

The CLI automatically loads `.env.local`, then `.env` for any values not already set.

Common variables:

```env
# Planning, images, TTS, Omni video and Lyria music all run on this one key.
GEMINI_API_KEY=
GOOGLE_API_KEY=
HUGGING_FACE_TOKEN=

# Optional model overrides; the defaults track the current generation.
OMNI_MODEL=gemini-omni-1.1-flash
LYRIA_MODEL=lyria-3.5

# Only needed for --music-provider freesound
FREESOUND_API_KEY=

# Only needed for --video-provider seedance
SEEDDANCE_PROVIDER=fal
FAL_KEY=
SEEDDANCE_MODEL=bytedance/seedance-2.0/text-to-video

SEEDDANCE_API_KEY=
ARK_API_KEY=
SEEDDANCE_BASE_URL=
```

Do not commit `.env.local`; it is ignored by default.

## Quick Start

Generate three clips from a source video:

```bash
clipcli generate input.mp4 --out outputs/my-video --clips 3 --device cpu
```

On Apple Silicon, use CPU for WhisperX:

```bash
clipcli generate input.mp4 \
  --out outputs/my-video \
  --device cpu \
  --compute-type int8
```

With CUDA:

```bash
clipcli generate input.mp4 \
  --out outputs/my-video \
  --device cuda \
  --compute-type float16
```

PyTorch may report that `mps` is available, but WhisperX uses faster-whisper/CTranslate2 and rejects `device="mps"` in this environment.

## Marketing Promo Montage

When you need a marketing edit instead of raw clips — a ~30 second montage with music, voiceover, and key messages — use `promo`:

```bash
clipcli promo input.mp4 --out outputs/promo --duration 30 --language fr-CA
```

The promo pipeline:

1. Lets the planner watch the actual footage (not just the transcript) and plan visually strong shots — Gemini gets a small uploaded proxy; `--planner gemma` samples keyframes and the audio track and reasons over them fully on-device.
2. Returns a promo plan: scenes with source timestamps, a voiceover line and an on-screen key message per scene, an end-card title/tagline, and a music search query.
3. Synthesizes the voiceover per scene, then derives each scene's duration from its narration.
4. Searches Freesound for an energetic, montage-length music track (ambient soundscapes are rejected), loudness-normalizes it, and mixes it under the voiceover with gentle sidechain ducking.
5. Cuts the shots — or renders asset scenes (fetched logos, document images, Nano Banana Pro generations) — crossfades them, burns in key messages and the end card.

Useful options:

```bash
clipcli promo input.mp4 --out outputs/promo \
  --duration 30 \
  --scenes 6 \
  --mode original \            # or vertical / vertical_left / vertical_right
  --language fr-CA \           # voiceover + key message language
  --doc "Run of Show.docx" \   # production document grounding (names, partners, messaging)
  --vo-provider gemini \       # default; or: chatterbox (local), say (offline)
  --music-query "uplifting corporate technology" \
  --music-volume 0.45
```

### Video understanding (`--analyze`)

Before planning, clipcli watches the source once. `clipcli analyze`, and `promo`/`generate` by default with the Gemini planner, sends a small proxy of the whole video **with its soundtrack** to Gemini 4 Hydrogen in one structured pass:

1. **Shots.** Every shot end to end: a factual description, legible on-screen text, whether people are visible, and a 1–5 visual score for b-roll worthiness.
2. **Speech.** Everything said, verbatim in the original language, attributed to speakers *by name* when the video introduces them or shows a lower third (otherwise S1, S2…).
3. **Moments.** The strongest stretches for a cut, each with why it works.

Two local checks keep it honest. Hard cuts are detected locally (HSV-histogram correlation at ~3 fps, no model), and any shot boundary the model places within 1s of one is snapped onto it. Anything placed past the end of the video is dropped or clamped. The output is enforced with a response schema, not just requested in the prompt.

The planner (Gemini 4 Neon) receives this understanding and is told to favour the flagged moments, cut on mapped shot boundaries and sentence boundaries, and ground the voiceover in what was actually said. For promo, when no `--transcript` is given, the heard speech replaces a WhisperX run. `generate` still runs WhisperX, because burned-in captions need word timings.

On a 6-minute French keynote, Hydrogen matched 13 of 15 hard cuts (15/15 after snapping) and named all seven speakers from their lower thirds. The previous planner model matched 5 and placed speech past the end of the video.

The result is cached as `analysis.json` (`work/analysis.json` under `promo`/`generate`), keyed by model and method. Use `--no-analyze` to skip it. With `--planner gemma` it is off unless you pass `--analyze`, because the local planner exists so footage need not leave the machine. If the whole-video pass fails, it falls back to `--method frames`: a [VideoScan](https://arxiv.org/abs/2503.09387)-style budget of representative stills (`--frames`, default 32), most-redundant evicted first, reviewed without sound.

```bash
clipcli analyze talk.mp4 -o outputs/analysis                       # inspect shots, speech, moments
clipcli plan transcript.json --analysis outputs/analysis/analysis.json   # plan clips grounded on it
clipcli promo talk.mp4                                              # analyzes, then plans
clipcli analyze talk.mp4 --model gemini-4-carbon --force            # slower, most accurate cuts
```

### Document grounding and scene assets

`--doc` accepts a production document (`.docx`, `.md`, `.txt`) — a run of show, a brief, a script. Its text becomes authoritative planning context (real names, titles, partners, program order), and images embedded in a `.docx` (logos, banners) are extracted and offered to the planner as scene assets.

Plans may give any scene an `asset` instead of source footage:

```jsonc
{"start": 0, "end": 5, "vo": "…", "key_message": "PARTENAIRE",
 "asset": {"kind": "generate|video|clip|logo|url|file", "value": "image prompt | motion prompt | local video | domain | URL | local image",
            "fit": "cover|card", "card_color": "0xFFFFFF", "accent": true, "image": "seed-frame.png",
            "camera": "slow push-in", "lighting": "soft window key", "style": "shallow depth of field",
            "mute": false, "start": 1.5, "speed": 0.85}}
```

- `file` — a local image. **This is the recommended path for real partner logos:** drop the official files somewhere and reference them with `kind: file`, `fit: card`, and `card_color: 0xFFFFFF`. Animated/odd formats (`.gif`/`.webp`) are normalized to a still frame automatically.
- `generate` — a still created with Nano Banana Pro (`gemini-3-pro-image`); fills the frame with a slow push-in. Needs `GEMINI_API_KEY`.
- `clip` — a video file you already have: a screen recording, stock footage, a previous render. Looped or trimmed to the scene and stripped of audio. `start` skips the head (screen captures often open on a blank frame) and `speed` retimes it, so a leisurely capture fits a tight shot. Scene lengths are set by narration, so a clip that looked long enough in the plan can come up short once the voiceover is measured; clipcli warns on stderr when a shot will loop rather than letting it restart on screen unannounced.
- `video` — a generated shot, looped/trimmed to the scene, with any letterbox the generator padded on cropped off. Omni generates diegetic audio with the picture; the clip's own soundtrack is loudness-matched and mixed low under the narration alongside the music (set `mute: true` on the asset, or `--no-scene-audio` globally, to drop it). Set `image` to a still and the engine animates that exact frame (image-to-video). `--video-provider omni` (default) uses Gemini Omni Flash on your `GEMINI_API_KEY` (a content-filtered shot completes with a *text refusal instead of an error*, which clipcli reports as an empty result); `--video-provider seedance` uses SeedDance 2.0 and needs `FAL_KEY` or Ark credentials — see the b-roll section. If generation fails (exhausted balance, a timeout) and an `image` seed is set, the scene falls back to that still so the render still completes.
- `url` — a direct image URL; `logo` — a best-effort logo lookup by website domain. Both depend on the remote host serving the file, so they are less reliable than `file`; prefer `file` when you have the asset.

Card-framed assets render centered on the card with a thin brand accent line beneath (set `accent: false` to drop it, e.g. for the main event logo). Generated stills get a slow push-in. Assets are cached in `work/assets/`, and voiceover takes in `work/voiceover/` are reused when the line is unchanged — so re-rendering after a tweak (`--plan`) doesn't regenerate art, re-call SeedDance, or re-bill TTS for lines that did not change.

**Shot grammar.** `generate` and `video` assets take optional `camera`, `lighting`, and `style` fields alongside `value`. Generators respond far more reliably to labelled cinematography ("slow push-in", "soft window key") than to one prose blob where requirements compete, so clipcli assembles the prompt in the order models parse best: subject, then camera, then lighting, then style. The plan-level `visual_style` — one shared grade (lens, palette, era) — is appended to every generated shot's style so the montage cuts like one film instead of a mood board. The Gemini/Gemma planners fill these fields themselves; hand-written storyboards can use them too, and a bare `value` still works exactly as before.

**Beat-synced cuts.** The music bed is generated before the picture is cut, its onsets are detected (spectral flux — no extra dependency), and each scene boundary is nudged onto the nearest beat within ±0.45s. A nudge is skipped when it would crowd a voiceover line, dip under `--min-scene-seconds`, or run a source-footage scene off the end of the video — narration always wins over the beat. `--no-beat-sync` turns it off; it is also a no-op with `--no-music` or when onset detection fails.

Voiceover providers:

- `gemini` (default, best quality): Gemini TTS prebuilt voices, styled by the plan's narrator direction. Pick a voice with `--vo-voice` (for example `Charon`, `Kore`, `Puck`). Style steering is best-effort: model generations differ in how much prose direction they accept, so clipcli retries with a condensed direction and finally the bare line rather than losing the take. Takes are also length-checked — a take running far longer than its word count justifies means the model repeated the line or read the direction aloud, and it is re-cut rather than shipped.

  No TTS provider exposes a speaking rate, and a narrator that drifts to 100 wpm stretches every scene it narrates: a montage written for 75 seconds lands at two minutes. `--vo-pace 150` retimes each take toward that words-per-minute with pitch-preserving `atempo`, capped at 0.85x–1.35x so a slow read is tightened, never chipmunked.
- `chatterbox` (local/offline fallback): [Chatterbox Multilingual](https://huggingface.co/ResembleAI/chatterbox) by Resemble AI — MIT-licensed, runs locally, supports French and 20+ languages, with emotion intensity control (`--vo-exaggeration`, 0.3 calm to 0.7+ energetic). Install with `pip install -e '.[tts]'`.

  Chatterbox's built-in voice is an English speaker. For non-English voiceover, clipcli automatically drops classifier-free guidance to reduce the English accent, but the natural-sounding option is to clone a native speaker: pass `--vo-voice path/to/reference.wav`, or `--vo-voice source:120-138` to extract (and denoise, when DeepFilterNet is installed) a reference straight from the input video. Only publish cloned voices with the speaker's permission. Truncated takes are detected and retried automatically.
- `say`: offline macOS system voices.

Reuse or hand-edit a plan, then re-render without calling Gemini planning again:

```bash
clipcli promo input.mp4 --out outputs/promo --plan outputs/promo/promo-plan.json
```

Skip the proxy upload and plan from a transcript only:

```bash
clipcli promo input.mp4 --out outputs/promo --transcript transcript.json --no-video-planning
```

### Local planning with Gemma 4 (MLX)

On Apple Silicon you can keep planning entirely on-device. [Gemma 4 12B](https://blog.google/innovation-and-ai/technology/developers-tools/introducing-gemma-4-12b/) takes images and raw audio natively (encoder-free), so the planner *watches* sampled keyframes and *listens* to the soundtrack without uploading anything:

```bash
pip install -e '.[local]'   # mlx-vlm; needs transformers 5+, conflicts with [tts] pins
clipcli promo input.mp4 --out outputs/promo --planner gemma --language fr-CA
```

Audio is understood two ways at once: WhisperX provides the full-timeline text transcript (auto-generated and cached in `work/transcript.json` when none is passed), while Gemma itself listens to the soundtrack in 30-second clips — the model's per-clip hearing limit — and writes a timestamped digest of announcements, speakers, and energy. The planning pass then reads frames + transcript + digest together, so the montage anchors on what the video actually announces even when the transcript is garbled.

The first run downloads `mlx-community/gemma-4-12B-it-4bit` (~9 GB; ~8 GB RAM while planning). Pick another quantization with `--gemma-model mlx-community/gemma-4-12B-it-8bit`. `--planner gemma` also works for `generate` and `plan`, where the same listening digest grounds clip selection when the WhisperX transcript is noisy.

Artifacts land in the output directory: `promo.mp4`, `promo-plan.json`, plus `work/` with the proxy, per-scene segments, voiceover WAVs, scene assets (`work/assets/`), document media (`work/doc-media/`), the music bed and its license metadata.

## Storyboard Builds (No Source Footage)

`clipcli promo` cuts a montage *out of* a video. `clipcli storyboard` builds one from nothing but a plan — for a product pitch, a launch explainer, or anything where the footage doesn't exist yet. Every scene brings its own visual: a screen recording, a still, a generated shot, a logo card.

### The shape of a build

Assets have to exist before the plan can point at them, so the order is fixed:

```text
write the plan   -> the script, the scenes, what each shot shows
make the stills  -> clipcli still     (one per generated scene)
record the app   -> clipcli capture   (if any scene shows software)
build the rest   -> motion scenes, rendered by the assemble step itself
assemble         -> clipcli storyboard
```

Only the last step is one command; the first three are how you get the material.

### 1. Stills for the generated scenes

A scene can name a still two ways. `{"kind": "generate", "value": "<prompt>"}` lets clipcli draw it at render time — fine for a background, awkward when someone has to approve the frame. For anything reviewed, or anything you want animated, draw it first:

```bash
clipcli still "Bright modern physician office, a doctor finishing a consultation \
  with a senior patient, warm natural daylight, no logos, no text" \
  --out stills/01-clinic.png
```

Repeat the shared direction — palette, lighting, register — in **every** prompt. It is what keeps eight independently drawn frames looking like one film instead of eight stock photos.

Image models answer in whatever container they like, so a file named `.png` is often a JPEG; the command tells you which. Nothing downstream cares — every consumer sniffs content rather than trusting the suffix.

### 2. Recordings for the product scenes

Any video file works as a `clip` asset: a screen recording, stock footage, a previous render. When the scenes show your own software, record it for real — `clipcli capture` drives a running app and hands back film-ready clips:

```bash
clipcli capture capture/shots.json --out out/screens
clipcli capture capture/shots.json --only roster     # re-record one shot
```

The shot list is JSON the film owns. The engine is generic; everything app-specific — routes, selectors, fixtures — lives here:

```jsonc
{
  "base_url": "http://localhost:9137",
  "viewport": {"width": 1600, "height": 900},   // must equal the recording size
  "query": {"lng": "en"},                        // pin the UI language
  "init_scripts": ["capture/session.js"],        // open a session without a login screen
  "fixture_catch_all": "re:/api/",               // requests this mock owns
  "fixtures": [
    {"regex": "/api/patients/$", "file": "fixtures/roster.json", "paginate": true},
    {"match": "**/api/me", "file": "fixtures/me.json"}
  ],
  "shots": [{
    "name": "roster",
    "url": "/dashboard",
    "wait_for": "text=Jamie",
    "zoom": 1.1,                                 // CSS zoom, not a smaller viewport
    "crop": [1600, 900, 0, 0],                   // must be 16:9
    "actions": [
      {"wait": 800}, {"move": "text=7 / 10"}, {"click": "text=Jamie"},
      {"type": ["input[placeholder*='Search']", "Jamie", 120]}, {"scan": true}
    ]
  }]
}
```

Actions: `wait`, `move`/`hover`, `click`, `click_at`, `type`, `scroll`, `scan` (a slow drift down and partway back, so a static panel isn't a freeze-frame), `eval`.

What the engine handles, because each one is a lesson:

- **The head is trimmed.** Recording starts before the first paint, so every raw clip opens on a blank frame; `settle` seconds are waited out and then cut.
- **The viewport equals the recording size.** Playwright letterboxes a smaller page onto grey. A shot that needs to fill more frame sets `zoom`, which reflows the layout like real browser zoom and still rasterises at full size.
- **The cursor is drawn.** Playwright's real pointer is invisible to `recordVideo`, so clipcli injects one that eases along a bowed path and ripples on click — and moves the real pointer with it, so hover states still fire.
- **Gaps are visible.** A request matching `fixture_catch_all` but no rule is answered with an empty list and recorded in `shots.json` as a miss. Adding a screen becomes: record it, read the misses, write the fixture it asked for.

Fixtures are files, not a server: the UI is the shipping product, the data is invented, and no real records are involved.

### 3. Built scenes for what can't be filmed or captured

Some beats have no footage and no screen: the system-layer diagram, the data flow, the loop that ties the story together, a phone whose app is native. Those are **motion scenes** — HTML fragments clipcli renders to video against a bundled design kit:

```jsonc
{"kind": "motion", "value": "motion/scenes/care-loop.html"}
```

`clipcli storyboard` renders them while assembling, sized to the shot the narration ended up needing and cached until the fragment changes — so editing a diagram is editing markup, and rebuilding the film picks it up.

A fragment is markup only; clipcli wraps it in a document with the kit's stylesheet and runtime:

```html
<div class="stage captioned drift" data-for="18">
    <div class="eyebrow" data-anim="fade" data-at="0.2">Continuous monitoring</div>
    <h1 data-anim="up" data-at="0.5">What happens between encounters</h1>
    <div class="card" data-anim="up" data-at="1.2"> ... </div>
</div>
```

- `data-at` (seconds) becomes the element's animation delay, so a scene's choreography is readable in the markup and can be matched to the narration.
- Nothing moves until clipcli releases it, after fonts and layout have settled — a slow first paint can't eat the opening of a shot.
- `data-anim`: `fade`, `up`, `left`, `right`, `pop`. Connectors use `draw` (a line drawing itself) and `flow` (a packet travelling along it); `grow` / `grow x` for bars; `drift` on the stage for a slow push on a long hold; `pulse` for a held highlight.
- `.stage.captioned` keeps content out of the lower band where burned-in key messages land.
- Components: `layer`, `card`, `pill`, `chip`, `metric`, `window` (neutral desktop chrome), `phone` (with `.beside` when it shares the frame), `alertcard`, `table.grid`, `wire` (an inline connector that positions itself between two blocks).

Every color is a custom property on `:root`. A film overrides them — and adds its own components — with one stylesheet, named once in the plan:

```jsonc
{"motion_css": "motion/brand.css"}
```

Take those values from the product's own theme tokens rather than picking them by eye: the film and the app should be the same design system, not two interpretations of it.

To check every scene's layout without recording anything:

```bash
clipcli motion-check motion/scenes/*.html --css motion/brand.css
```

Each scene is played to its end at once and screenshotted, so a film's twenty scenes lay out in seconds on one labelled contact sheet. It also probes the layout for the faults a moving render hides and a big screen shows: content off the frame, a flex row squeezing a block below the width it declared (usually a connector label taking the room), text cut off by its container, content in the caption band. It exits non-zero when anything is flagged.

To iterate on one scene without rebuilding the montage:

```bash
clipcli motion motion/scenes/care-loop.html --css motion/brand.css --seconds 12 --out /tmp/loop.mp4
clipcli motion motion/scenes/care-loop.html --keep-document   # open the wrapped HTML in a browser
```

Motion and capture both need Playwright's full Chromium — `pip install 'clipcli[motion]' && playwright install chromium`. The bundled headless shell cannot record video.

### 4. The plan

```jsonc
{
  "title": "TAKECARE Connect",              // end card
  "tagline": "Stay connected. Between visits.",
  "language": "en",
  "caption_style": "box",                   // navy plate; "outline" over dark footage
  "music_query": "warm corporate piano",    // keywords for --music-provider freesound
  "vo_style": "Calm, warm executive narrator, American English",
  "visual_style": "35mm prime, warm neutral grade, soft contrast",  // rides on every generated shot
  "scenes": [
    // Generated motion: the still is the composition, value is the subject,
    // camera/lighting are real cinematography vocabulary.
    {"vo": "Your patients' health doesn't stop when they leave your office.",
     "key_message": "Care continues between visits",
     "asset": {"kind": "video", "image": "stills/01-clinic.png",
               "value": "a quiet clinic reception at end of day",
               "camera": "slow steady push-in", "lighting": "soft window key"}},

    // A recording. start trims the head, speed fits it to the shot.
    {"vo": "One organized view of everything that happened between visits.",
     "key_message": "Longitudinal trends",
     "footnote": "Clinical decisions remain with the treating professional.",
     "asset": {"kind": "clip", "value": "screens/dashboard.mp4", "start": 1.5}},

    // No vo: a silent beat, sized by duration_hint.
    {"duration_hint": 3.2, "key_message": "Values outside range are surfaced",
     "asset": {"kind": "clip", "value": "screens/alerts.mp4", "speed": 0.85}},

    // A real logo, centred on a card. Never generate one of these.
    {"vo": "TAKECARE Connect.",
     "asset": {"kind": "file", "value": "brand/logo.png",
               "fit": "card", "card_color": "0xFFFFFF"}}
  ]
}
```

Field by field:

- `vo` — the narration. **Its measured length sets the scene's duration**, so the script drives the edit, not the other way round. Write whole sentences: a fragment starting mid-thought is both a worse read and, on some TTS models, a hard failure.
- `duration_hint` — length for a scene with no narration.
- `key_message` — the burned-in line. `footnote` is the small print beneath it, for disclaimers and conditions.
- `asset.start` / `asset.speed` — trim and retime a recording into its shot. Both eat into what's available: a 6s clip with `start: 1.5` has 4.5s left, and a shot the narration stretched to 6s will loop. Record longer than you think you need.
- Asset paths are resolved **relative to the working directory**, so run the build from the same place every time.

### 5. Assemble

```bash
clipcli storyboard storyboard.json \
  --out outputs/film \
  --duration 80 \
  --vo-pace 150 \
  --music-provider freesound \
  --music-volume 0.30
```

The flags that matter for this kind of film:

| Flag | Why you reach for it |
|------|----------------------|
| `--vo-pace 150` | TTS has no rate control and drifts slow; a narrator at 100 wpm stretches every scene it narrates. Capped at 1.15x — past that the ear hears a speed-up. |
| `--music-volume` | The bed is normalised, then cut by this, then ducked under the narration. Three multiplications down from where you set it, so 0.2 is silence, not "quiet". |
| `--music-provider` | `lyria` generates a bed and owes nobody; `acestep` does the same locally and, because it writes up to ten minutes in one pass, composes the edit instead of looping under it; `freesound` finds a licensed one and **you owe an attribution**. |
| `--video-provider` | `omni` (Gemini key) or `seedance` (fal/Ark) for `video` assets. |
| `--scene-audio-volume` | Generated scenes' own soundtracks under the narration; `--no-scene-audio` drops the layer. |
| `--no-beat-sync` | Keep cuts where the narration puts them instead of snapping to the music's onsets. |
| `caption_style` in the plan | `box` over bright product UI (white-on-white is unreadable however heavy the outline), `outline` over dark footage, `none` when the shots carry their own titles — a burned-in plate under a built scene just repeats its headline in another font. |
| `caption_font` in the plan | The film's own face. Left at Arial, captions read as a second design system pasted over the picture. |

**Re-running is cheap.** Generated shots, voiceover takes and the music bed are all cached under `outputs/film/work/`, keyed by their inputs. Change one line of narration and only that take is re-synthesized; change a scene's asset and only that shot regenerates. Delete a file in `work/` to force it. This matters because generation is slow and billed — expect to run the assemble step many times and the expensive parts once.

**Watch stderr.** Scene lengths are decided by narration, so a clip that looked long enough in the plan can come up short once the voiceover is measured. clipcli says which scene will loop and by how much; looping is silent in the render and obvious on screen.

## Reviewing a Cut

Feedback on a film is expensive to act on because it arrives detached from the film. *"The text at the bottom is too big"* costs one round trip to find the shot and another to find the file that made it.

```bash
clipcli review out/video/promo.mp4
```

A player opens. **Space** pauses the cut and records; space again transcribes it and files the note. The scene list doubles as navigation — pick a shot to jump to it, or step with `[` and `]`, because a six-minute film is reviewed scene by scene rather than by scrubbing. What you get back is a work list, grouped by scene, each group naming the file to open:

```markdown
## Scene 12 — `motion/scenes/monitoring-timeline.html`
*2:55–3:12 · motion*
> Information comes from validated questionnaires, from the pain and medication data…

- **2:56** — The music under this scene is too busy, make it sparser.
  ![frame](frames/20260825-175753-2m56s.jpg)
```

`feedback/` lands beside the video: `feedback.json` to act on, `feedback.md` to read, plus the frame and the original audio for every note. It is rewritten after each note, so an interrupted session costs nothing, and **Finish review** in the panel saves, names the files on screen and stops the server — whoever is watching may not have the terminal it was launched from.

What makes it more than a comment box:

- **A note resolves to a source file**, through `promo-timing.json` — a manifest every render now writes, recording where each scene actually landed once narration length and beat-sync had their say. Review a video clipcli didn't build and it still works; the notes just can't name a scene.
- **Transcription is local** (WhisperX). Commentary on an unreleased film shouldn't need a cloud round trip, and local models handle a French note without being told it's French. The model loads once at startup, so a note comes back in about two seconds rather than forty.
- **Recording pauses the film and stamps the time at the button press**, not at the end — otherwise you narrate over the thing you're reviewing and the timestamp drifts away from it.
- **Notes group by scene, not by time.** Five reactions to one diagram are one piece of work.
- **A bad take is deletable** from the panel, and a typed note works when a mic doesn't. A failed transcription keeps the audio and says so rather than losing the take.

### A machine pass first (`clipcli critique`)

Before anyone watches, a model can catch the faults that are tedious to find by eye and ear:

```bash
clipcli critique outputs/film/promo.mp4 --forbid AlayaCare --brief notes/client.txt
```

Gemini 4 Hydrogen watches and listens to the whole cut in one pass, with each scene's intended narration from `promo-timing.json` beside it. It reports:

- **narration**: missing, added or garbled words, a mispronounced name, a cut-off ending.
- **terms**: a forbidden term, heard or shown on screen.
- **visual**: what is on screen contradicts or lags the line.
- **text**: on-screen text cut off, too small, misspelled, or inconsistent with the narration.
- **timing**: dead air, a held frame, a cut that lands mid-word.
- **audio**: music over the voice, level jumps between scenes.

Each finding becomes a note in the same `feedback/` folder `clipcli review` writes, with its timecode, frame, severity, and the scene and source file. A re-run replaces the critique's own earlier notes and never touches a person's. A blocker makes the command exit with status 2.

## Render Modes

The default mode is `vertical_auto`, which samples frames, detects faces, and picks a horizontal crop anchor automatically.

```bash
clipcli generate input.mp4 --out outputs/my-video --mode vertical_auto
```

Manual crop modes:

```bash
clipcli generate input.mp4 --out outputs/my-video --mode vertical_left
clipcli generate input.mp4 --out outputs/my-video --mode vertical_right
```

Fine-grained crop anchor:

```bash
clipcli generate input.mp4 --out outputs/my-video --crop-x 0.15
```

Keep the original aspect ratio:

```bash
clipcli generate input.mp4 --out outputs/my-video --mode original
```

## Captions

Captions are burned in by default. Disable them when you want a clean export:

```bash
clipcli generate input.mp4 --out outputs/my-video --no-captions
```

The default visual style is `viral`: punchier color, sharpened image, top hook, and large short-form captions. Use `clean` for simpler captions and no color treatment:

```bash
clipcli generate input.mp4 --out outputs/my-video --render-style clean
```

## Speech Enhancement

Enhance rough speech audio:

```bash
clipcli generate input.mp4 --out outputs/my-video --enhance-audio
```

This extracts each clip's audio as 48 kHz WAV, runs DeepFilterNet denoise, applies a speech mastering chain with high-pass/low-pass filtering, compression, loudness normalization, and a limiter, then muxes the enhanced AAC track back into the MP4.

When you are not reusing an existing transcript, `--enhance-audio` also denoises the audio before WhisperX transcription.

## Music and Sound Beds

Montage music comes from one of two places, chosen with `--music-provider`:

- `lyria` (default) generates a bespoke instrumental underscore with Lyria 3.5 on your `GEMINI_API_KEY`, written to the plan's `music_query` plus a standing direction to stay out of the narration's way (no vocals, even dynamics, no competing hook). The piece is looped and faded to the edit's length, and a `music.json` records the model and prompt for licensing review.
- `freesound` searches Freesound for a Creative Commons track, filtered to CC-BY / CC0 (NonCommercial is excluded). Free and human-made, but the fit is luck-of-the-draw and CC-BY means you owe an attribution — the chosen track's title, author, page URL and licence are written to `work/music/*.json` so you can credit it.

Either way `--music-volume` sets the level before ducking, and `--music-file` bypasses both with a track of your own.

## Sound Beds

Add a subtle licensed sound bed under speech:

```bash
clipcli generate input.mp4 \
  --out outputs/my-video \
  --sound-search \
  --sound-query "calm background music" \
  --sound-intensity low
```

`--sound-search` currently uses Freesound. It:

- searches public Freesound metadata;
- filters out obvious NonCommercial and Sampling-only licenses;
- rejects obvious bad beds such as noise, horror, applause, rain, crowd walla, and traffic;
- downloads the selected public preview;
- loops, fades, and sidechain-ducks it under the speaker;
- writes source and license metadata to `work/sounds/`.

Always verify the saved source page and license before publishing commercial content. Some platform-native sounds are licensed only for use inside that platform, so trending songs are usually safer to add inside TikTok, Instagram, or YouTube Shorts rather than baking them into the MP4.

## SeedDance B-Roll

Generate b-roll from Gemini's planned prompts:

```bash
clipcli generate input.mp4 --out outputs/my-video --broll
```

By default, b-roll generation uses `--broll-reference source-frame`: the CLI extracts a real frame from the source video at the b-roll timestamp and sends it as image input when supported. This keeps generated cutaways closer to the real product, speaker, event, or location.

Reference modes:

```bash
clipcli generate input.mp4 --out outputs/my-video --broll --broll-reference source-frame
clipcli generate input.mp4 --out outputs/my-video --broll --broll-reference source-frame-left
clipcli generate input.mp4 --out outputs/my-video --broll --broll-reference source-frame-center
clipcli generate input.mp4 --out outputs/my-video --broll --broll-reference source-frame-right
clipcli generate input.mp4 --out outputs/my-video --broll --broll-reference source-frame:0.12
clipcli generate input.mp4 --out outputs/my-video --broll --broll-reference none
```

For fal.ai:

```env
SEEDDANCE_PROVIDER=fal
FAL_KEY=your_fal_key
SEEDDANCE_MODEL=bytedance/seedance-2.0/text-to-video
```

For Ark/Volcengine:

```env
SEEDDANCE_PROVIDER=ark
SEEDDANCE_API_KEY=your_api_key
SEEDDANCE_MODEL=doubao-seedance-2-0-260128
```

Provider model IDs can change by account and region. Override `SEEDDANCE_MODEL` when your provider exposes a different endpoint.

## Reuse Stages

Write transcript and plan only:

```bash
clipcli generate input.mp4 --out outputs/my-video --no-render
```

Normalize a WhisperX JSON transcript:

```bash
clipcli normalize-transcript whisperx-result.json --out transcript.json
```

Ask Gemini to plan clips from an existing transcript:

```bash
clipcli plan transcript.json --out plan.json --clips 5
```

Or plan locally with Gemma 4 on MLX, passing the source so it can listen to the audio when the transcript is noisy:

```bash
clipcli plan transcript.json --out plan.json --clips 5 --planner gemma --source input.mp4
```

Validate a raw Gemini JSON response or saved plan:

```bash
clipcli validate-plan plan.json
```

Render using existing transcript and plan:

```bash
clipcli generate input.mp4 \
  --transcript transcript.json \
  --plan plan.json \
  --out outputs/reuse
```

## CLI Reference

Every command prints its full option list with `--help`:

```bash
clipcli --help                      # list all commands
clipcli generate --help             # clip pipeline options
clipcli promo --help                # montage options (assets, --doc, voiceover, music)
clipcli storyboard --help           # build from a plan alone, no source footage
clipcli motion --help               # render one built scene from HTML
clipcli capture --help              # record a running web app as footage
clipcli still --help                # generate one still
clipcli plan --help                 # planning options (--planner gemini|gemma)
clipcli normalize-transcript --help
clipcli validate-plan --help
```

Show version:

```bash
clipcli --version
```

Most-used options at a glance:

| Option | Commands | Purpose |
|--------|----------|---------|
| `--out, -o` | all that write output | Output directory. |
| `--planner gemini\|gemma` | `generate`, `promo`, `plan` | Cloud Gemini or local Gemma 4 on MLX. |
| `--mode` | `generate`, `promo` | `vertical_auto` (default), `vertical_left/right`, `original`. |
| `--language` | `promo` | Voiceover + key-message language (e.g. `fr-CA`, `en`). |
| `--doc` | `promo` | Ground planning in a `.docx`/`.md`/`.txt`; extract its images as assets. |
| `--analyze/--no-analyze` | `promo`, `generate` | Understand the source first (one cached Gemini 4 pass over picture and sound) and ground planning on it. Default: on with `--planner gemini`, off with `gemma`. |
| `--understanding-model` | `promo`, `generate` | Model for that pass (default `gemini-4-hydrogen`). |
| `--analysis` | `plan` | An `analysis.json` to ground clip planning on. |
| `--method` | `analyze` | `video` (default): one pass over picture and sound. `frames`: carrier stills only. |
| `--frames` | `analyze` | Carrier-frame budget for `--method frames` and the fallback (default 32); redundant frames are evicted first. |
| `--plan` | `generate`, `promo` | Reuse/hand-edit a saved plan and skip planning. |
| `--transcript` | `generate`, `promo` | Reuse a transcript and skip transcription. |
| `--css` | `motion` | Project stylesheet layered over the motion kit; repeatable. |
| `--seconds` | `motion` | How long the built scene plays. |
| `--only` | `capture` | Record one shot; repeatable, and the manifest stays additive. |
| `--vo-provider` | `promo`, `storyboard` | `gemini` (default), `chatterbox` (local), `say` (offline). |
| `--vo-pace` | `promo`, `storyboard` | Target narration words per minute; retimes takes that drift off it. |
| `--video-provider` | `promo`, `storyboard` | `omni` (default, Gemini key) or `seedance` (fal/Ark) for generated video scenes. |
| `--no-scene-audio` | `promo`, `storyboard` | Drop generated scenes' own soundtracks instead of mixing them under the narration. |
| `--scene-audio-volume` | `promo`, `storyboard` | Level of that layer (default 0.18, after loudness matching, before ducking). |
| `--no-beat-sync` | `promo`, `storyboard` | Don't snap scene cuts onto the music's onsets. |
| `--music-provider` | `promo`, `storyboard` | `lyria` (generated, hosted), `acestep` (generated locally, composed at the edit's length), or `freesound` (licensed search). |

## Testing

Run the test suite:

```bash
python -m pytest -q
```

The tests mock external providers and focus on command construction, parsing, filtering, and pipeline behavior.

## Development Notes

- Keep generated media under `outputs/`; it is ignored by git.
- Keep provider credentials in `.env.local`; it is ignored by git.
- Prefer reusing `--transcript` and `--plan` during iteration.
- For product or healthcare clips, keep sound beds low and speech-forward.
- For commercial publishing, verify every downloaded sound's source page and license.

## Roadmap

- Additional sound providers with stronger commercial-license metadata.
- Better transcript cleanup before caption rendering.
- Multi-segment dynamic crop plans.
- More robust speaker tracking.
- Provider-specific SeedDance model presets.

## Related Projects

- SupoClip: https://github.com/FujiwaraChoki/supoclip
- WhisperX: https://github.com/m-bain/whisperX
- DeepFilterNet: https://github.com/Rikorose/DeepFilterNet
- Freesound API: https://freesound.org/docs/api/
- Gemini API: https://ai.google.dev/gemini-api/docs

## License

MIT. See [LICENSE](LICENSE).

## Current cloud model defaults

Verified November 2026 against the provider catalog and benchmarked on real footage:

| Purpose | Default |
| --- | --- |
| Video understanding (`analyze`) | `gemini-4-hydrogen` |
| Planning (clips and promo) | `gemini-4-neon` |
| Image generation (Nano Banana Pro) | `gemini-3-pro-image` |
| Narration | `gemini-3.8-flash-tts` |
| Video generation | `gemini-omni-1.1-flash` |
| Music generation | `lyria-3.5` |

Music takes are cached by model and full prompt, including requested duration. Changing the brief, model, or duration generates a new take while retaining the old raw audio. The active take's provenance is recorded in `music.json`. Existing `OMNI_MODEL` and `LYRIA_MODEL` environment overrides take precedence over defaults.

Provider reference: https://ai.google.dev/gemini-api/docs/models
