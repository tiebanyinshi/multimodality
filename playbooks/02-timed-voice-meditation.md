# Playbook 02 · 精确秒级口播跟练与冥想长视频管线

> **适用场景**：5–15 分钟呼吸冥想跟练、课程讲解、有声绘本——要求总时长精确到毫秒（如 `300.000s`），人声自然松弛零变速，底乐随人声自动闪避，字幕精准对齐。
> **调用模块**：`voice-tts-subs` → `music-scoring` → `image-studio` / `video-synthesis` → `validate_media.py`。

## 1. 核心铁律：留白伸缩，绝不变速人声

传统做法把整轨人声用 `atempo` 强拉到目标秒数，会产生机械抖动与呼吸畸变。本管线采用**样点级留白权重分配**：
1. 逐句生成自然语速 WAV，仅裁除首尾低于 `-46 dBFS` 的纯数字静音（保留 `0.14s` 呼吸气口）；
2. 计算剩余总留白 `budget = target_seconds - lead_in - tail_out - sum(speech) - sum(min_gap)`；
3. 按每句 `gap_weight` 比例分配沉浸留白，在 `48000 Hz` 采样率下精确落位到 `target_seconds * 48000` 个采样点。

## 2. 四步执行流

1. **人设试听定调**：
   ```bash
   python3 skills/voice-tts-subs/scripts/tts_timeline_builder.py \
     --audition "轻轻闭上双眼，感受每一次平稳自然的呼吸。" \
     --out-dir ./output/meditation/audition
   ```
2. **精确排轴与双格式字幕生成**：
   编写 `cues.json` 后生成精确时长的 `voice_only_exact.wav`、`subtitles.srt`、`subtitles.ass` 与 `timeline_manifest.json`：
   ```bash
   python3 skills/voice-tts-subs/scripts/tts_timeline_builder.py \
     --cues cues.json --duration 300.0 --speaker vivian \
     --out-dir ./output/meditation/audio_build
   ```
3. **五声静心底乐合成与平滑侧链闪避混音**：
   自动生成低通 `< 980 Hz`（避让人声中高频）的温暖立体声底乐，人声出现时平滑闪避 `-4.2 dB`，峰值锁在 `-1.5 dBFS`：
   ```bash
   python3 skills/music-scoring/scripts/duck_and_mix.py \
     --voice ./output/meditation/audio_build/voice_only_exact.wav \
     --duck-db -4.2 --out ./output/meditation/audio_build/mix_master_300s.wav
   ```
4. **视觉循环底片与软/硬字幕封装**：
   将舒缓无缝循环视频片段（由 `video-synthesis` 或 `cloud-gpu-render` 生成）按 `timeline_manifest.json` 的段落锚点切换，叠入 `.ass` 柔白淡入淡出字幕与 `mix_master_300s.wav`，通过 `validate_media.py --expect-duration 300.0 --duration-tol 0.05` 验收。
