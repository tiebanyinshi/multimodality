---
name: programmatic-motion
description: Author deterministic typography, data-driven animations, and brand films as HTML/CSS/SVG + GSAP timelines using OpenMotion / HyperFrames, with live Studio preview and headless Chrome MP4 export.
---

# Programmatic Motion — Code-Driven Video (`OpenMotion / HyperFrames`)

## 1. When to Choose Code-Driven Motion Over Diffusion Video

- **Use `programmatic-motion`** when exact vector logos, crisp multi-line CJK/Latin typography, data charts, UI walkthroughs, or frame-exact kinetic grids are required (diffusion video warps small text and brand geometry).
- **Hybrid Pattern**: Render clean text-free background plates via `image-studio` / `video-synthesis`, generate a BPM-locked stereo score via `music-scoring/scripts/procedural_score.mjs`, and composite vector typography + scene transitions deterministically in HyperFrames.

## 2. Minimal Project Anatomy (`workflows/openmotion/`)

```text
project_dir/
├── hyperframes.json          # Resolution (1920x1080), fps (30), duration, entry html, audio track
├── brand-kit.json            # Color tokens, approved open-source font stacks, safe-zone margins
├── index.html                # Root timeline mounting modular scenes + GSAP master timeline
└── assets/                   # SVG vectors, self-hosted fonts (.woff2/.ttf), clean background plates, score.wav
```

## 3. Motion & Compliance Guardrails (Verified Pitfalls)

1. **Deterministic Frame Clock**: Drive every animation through the HyperFrames / GSAP timeline (`tl.to(...)`), **never** via `setTimeout`, `requestAnimationFrame` wall-clock deltas, or CSS infinite animations—headless frame capture renders faster or slower than real-time.
2. **100% Self-Hosted Fonts & Zero External CDNs**: Bundle open-source commercial-safe fonts locally (e.g., `HarmonyOS Sans SC`, `Noto Serif SC`, `Inter`) so headless Chrome renders identical glyphs offline and across regions without network stalls.
3. **Audio-Visual Hit-Point Table**: Define explicit timestamp anchors (e.g., `t = 3.00s` bowl strike → grid split; `t = 10.80s` sub impact → logo lockup) shared between `procedural_score.mjs` and the GSAP timeline.
4. **Logo Lockup Integrity**: Keep graphic marks and wordmarks in separate SVG groups with enforced clear-space padding; never distort aspect ratios during scale/clip reveals.

## 4. Preview & Deterministic Render Commands

```bash
# 1. Live interactive preview in browser Studio
npx hyperframes preview workflows/openmotion

# 2. Headless frame-exact MP4 render (uses env binaries from .env)
HYPERFRAMES_FFMPEG_PATH="${MM_FFMPEG_BIN:-ffmpeg}" \
HYPERFRAMES_FFPROBE_PATH="${MM_FFPROBE_BIN:-ffprobe}" \
HYPERFRAMES_BROWSER_PATH="${MM_CHROME_BIN:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}" \
npx hyperframes render workflows/openmotion --quality looks -o ./output/motion_master_1080p.mp4
```
Always run `python3 scripts/validate_media.py ./output/motion_master_1080p.mp4 --expect-width 1920 --expect-height 1080 --expect-fps 30 --require-audio` after export.
