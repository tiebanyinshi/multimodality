---
name: music-scoring
description: Generate BPM-locked EDM/club tracks with ACE-Step 1.5, synthesize 100% royalty-free procedural stereo scores with Node.js/SciPy, call Lyria 3.5 via Gemini CLI, and mix voiceovers with sidechain ducking.
---

# Music Generation, Procedural Scoring & Sidechain Mastering

## 1. Music Engine Selection Matrix

| Use Case | Preferred Engine | License / Safety | Execution Path |
| :--- | :--- | :--- | :--- |
| BPM-locked club / techno / pop drop (120–150 BPM) | `ACE-Step 1.5 Turbo AIO` (`ace_step_1.5_turbo_aio.safetensors`) | **Apache-2.0** (Commercial Green) | ComfyUI API graph `workflows/comfyui/audio/acestep_15_bpm_club_drop.json` (8 steps `euler`, AuraFlow `shift=3`). |
| 100% copyright-free brand film / motion cue score | Deterministic Node.js Synthesizer (`procedural_score.mjs`) | **Zero-Dependency Public Domain** | `node skills/music-scoring/scripts/procedural_score.mjs --duration 30 --bpm 120 --out score.wav` |
| Long-form ambient / meditation bed + voiceover mix | Python Pentatonic Synth + Smooth Sidechain Ducker (`duck_and_mix.py`) | **Zero-Sample Original** | `python3 skills/music-scoring/scripts/duck_and_mix.py --voice voice.wav --out mix.wav` |
| Rapid cloud genre exploration | `Lyria 3.5` (`gemini-api`) | Cloud API Terms | `gemini-api music "124 BPM melodic progressive house instrumental" --out track.wav` |

## 2. ACE-Step 1.5 & Club Audio Rules (Verified Pitfalls)

1. **Exact Integer Beat Grid**: Pair `bpm` in `TextEncodeAceStepAudio1.5` with video frame math before generating:
   - `128 BPM` → 1 beat = `0.46875s`, 8 beats (2 bars) = `3.75s` (`90f @ 24fps`).
   - `150 BPM` → 1 beat = `0.40000s`, 16 beats (4 bars) = `6.40s` (`192f @ 30fps`).
2. **Instrumental Lock**: For clean VJ / commercial beds without hallucinated gibberish vocals, pass `"instrumental"` at the end of `tags` and set `lyrics: "[Instrumental]\n[Drop]"`.
3. **Sub-Bass Envelope Extraction for 3D / Shaders**: Extract `30–145 Hz` low-pass RMS envelope via FFT when driving Blender emission/scale keyframes so strobes hit on the kick drum rather than hi-hats.

## 3. Procedural Synthesis & Sidechain Ducking CLIs

### A. Zero-Dependency Stereo Score & Hit-Point Synth (Node 18+)
Generates 48kHz 16-bit stereo PCM WAV with warm detuned pads, harmonic singing bowls, water/string plucks, sub impacts, and filtered noise swells synced to BPM:
```bash
node skills/music-scoring/scripts/procedural_score.mjs \
  --duration 24.0 --bpm 120 --preset cinematic --out ./output/brand_score.wav
```

### B. Pentatonic Ambient Bed + Automatic Voiceover Sidechain Ducking
Synthesizes a warm D-major pentatonic stereo pad (low-passed below `980 Hz` to leave vocal midrange crystal clear) or loads a custom `--bgm`, applies smooth attack/release sidechain ducking (`-4.2 dB` when speech is active), and brickwall-limits peaks to `-1.5 dBFS`:
```bash
python3 skills/music-scoring/scripts/duck_and_mix.py \
  --voice ./output/voice_build/voice_only_exact.wav \
  --duck-db -4.2 --out ./output/voice_build/mix_master.wav
```
Run with `--self-test` to validate stereo synthesis, ducking envelope, and peak headroom offline.
