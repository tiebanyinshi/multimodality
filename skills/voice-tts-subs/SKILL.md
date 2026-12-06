---
name: voice-tts-subs
description: Synthesize expressive Chinese/English voiceovers on Apple Silicon MLX (Qwen3-TTS) or Gemini TTS, align cues to an exact target duration without time-stretching speech, and export synced SRT/ASS subtitles or transcriptions.
---

# Voice Synthesis, Exact-Duration Pacing & Subtitles

## 1. Engine Routing

| Need | Preferred Tool | Notes & Guardrails |
| :--- | :--- | :--- |
| Long-form consistent CN/EN narration (offline, free) | `Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit` (`mlx-audio`) | Runs natively on Apple Metal; lock `HF_HOME=$MM_HF_CACHE` **before** importing `mlx_audio` / `huggingface_hub` so weights stay off the boot drive. |
| Fast cloud TTS / multi-speaker dialogue | `gemini-api tts "..." -v Kore --out line.wav` | Uses `gemini-3.8-flash-tts` (24kHz WAV). Check `gemini-api whoami` if `GEMINI_API_KEY` is exported. |
| Audio/video transcription to SRT/JSON | `gemini-api transcribe -i input.mp4 --format srt --out subs.srt` | Uses `gemini-3.5-transcribe` with speaker labels & timestamps (up to 30m). |

## 2. Qwen3-TTS Anti-Robotic Prompting & Pitfalls

1. **Natural Persona `instruct` (Avoid Broadcast Cliché)**: Explicitly forbid commercial/radio announcer cadence and exaggerated gasps. Proven Chinese calm/companion template (`speaker="vivian"` or `"serena"`, `temperature=0.68–0.72`, `top_p=0.88–0.90`, `repetition_penalty=1.05`):
   > `"自然真诚的成年女性声音，温柔清澈、平静舒缓、毫无刻意表演感。用缓慢、舒服、像日常轻声陪伴一样的语气讲述，声音松软平稳，不要播音腔，不要夸张耳语。"`
2. **Runaway Tail Retry Guard**: Autoregressive TTS occasionally stalls or stretches trailing syllables. Enforce a soft ceiling of `max(7.8, len(text) * 0.50 + 1.8)` seconds per line; if exceeded, increment `seed + 77` and retry automatically (up to 4 attempts).
3. **Zero Speech Time-Stretching for Exact Video Length**: Never use `atempo` on narration to hit a fixed video duration (e.g., `300.000s`). Instead:
   - Trim only pure leading/trailing digital silence (`-46 dBFS`, keeping `0.14s` breath pad + `30ms` micro-fades);
   - Normalize per-line loudness to `-21 dBFS RMS` (`-2 dBFS` peak ceiling) + gentle `75 Hz` high-pass & early-reflection warmth;
   - Distribute `remaining_seconds = target_seconds - sum(speech_durations)` proportionally across each cue's `gap_weight` (enforcing `min_gap_s`), locking sample count to exact `int(target_seconds * 48000)`.

## 3. Exact-Duration Voice & Subtitle CLI (`tts_timeline_builder.py`)

```bash
# Audition 3 speaker/instruct variants first
python3 skills/voice-tts-subs/scripts/tts_timeline_builder.py --audition "欢迎来到正念呼吸练习，慢慢闭上双眼。" --out-dir ./output/audition

# Build sample-accurate 48kHz voice stem + SRT + ASS + timeline_manifest.json
python3 skills/voice-tts-subs/scripts/tts_timeline_builder.py \
  --cues cues_example.json --duration 60.0 --out-dir ./output/voice_build
```

Input `cues.json` format:
```json
[
  {"idx": 1, "subtitle": "闭上双眼 · 全身放松", "text": "找一个安静舒适的位置，轻轻闭上双眼。", "gap_weight": 1.5, "min_gap_s": 2.5, "seed": 42},
  {"idx": 2, "subtitle": "自然呼吸 · 保持觉察", "text": "感受每一次呼吸的自然起伏。", "gap_weight": 2.0, "min_gap_s": 3.0, "rest_subtitle": "静心安住", "seed": 43}
]
```
Add `--self-test` to verify exact sample pacing and SRT/ASS generation without loading model weights.
