# Multimodality Harness

面向 AI Agents（Claude Code / Codex / Gemini / Antigravity / Cursor）与创作者的**个人多模态创作底座与实验工程库**。

本仓库基于 **Self-Harness（最小注意力预算 + 确定性 CLI 调度 + 结构化交接 + 双层门禁）** 原则构建，将**图像、音画同步视频、中文语音排轴与字幕、音乐生成与侧链混音、3D 角色重建与舞台光追、编程动效（Code-to-Video）、Apple Silicon 本地部署与云端 GPU 重算力渲染**统一内化为一套开箱即用的标准化工作台。

---

## 1. 为什么采用 Self-Harness 架构？

传统多模态仓库把几万字的 Prompt 教程和杂乱脚本堆在一起，导致 Agent 上下文注意力稀释、跨工具参数串台、抽卡结果无法复现。本库严格执行四条工程纪律：

1. **一屏路由与渐进披露**：根入口 [`AGENTS.md`](./AGENTS.md)（`CLAUDE.md` 与 `GEMINI.md` 软链同源）严格控制在 **80 行以内**；Agent 仅按当前子任务加载对应的单个 `skills/<domain>/SKILL.md`（均 `< 120` 行），不写大模型天生已知的废话，只写**实测硬件契约与反直觉避坑**。
2. **CLI 原子化执行 + Manifest 交接**：所有媒体生成与后期环节均封装为支持 `--seed`、`--dry-run` 或 `--self-test` 的确定性脚本，跨环节通过 [`schemas/production_manifest.schema.json`](./schemas/production_manifest.schema.json) 传递精确帧数、BPM、采样点与文件路径。
3. **机器硬门禁 + 四态验收**：通过 [`scripts/validate_media.py`](./scripts/validate_media.py) 自动校验分辨率、10-bit 编码、毫秒级时长漂移、无缝循环首尾帧 RMSE 像素差并生成 `3×3` 九宫格抽帧图；严格区分 `ui_openable` → `backend_validated` → `rendered` → `publish_ready` 四态。
4. **固定基准集演进**：内置 [`evals/benchmark_tasks.yaml`](./evals/benchmark_tasks.yaml) 6 大跨模态冒烟任务，每次改规则、增删 Skill 或升级基座模型均做单变量对比，没提升即做减法。

---

## 2. 三十秒快速启动（Agent & 人类通用）

```bash
# 1. 复制环境变量契约并按本机路径配置（.env 已被 gitignore 保护）
cp -n .env.example .env

# 2. 一键探测本机 ComfyUI、FFmpeg、Blender、Node、MLX 与云端 CLI 就绪状态
python3 scripts/doctor.py

# 3. 运行离线自测套件（无需 GPU 权重即可验证视频母版、TTS 排轴、混音闪避与门禁管线）
python3 scripts/validate_media.py --self-test
python3 skills/video-synthesis/scripts/master_seamless_4k.py --self-test
python3 skills/voice-tts-subs/scripts/tts_timeline_builder.py --self-test
python3 skills/music-scoring/scripts/duck_and_mix.py --self-test
node skills/music-scoring/scripts/procedural_score.mjs --duration 4 --bpm 120 --out /tmp/mm_score_test.wav
```

其他 AI Agent 接入本项目时，只需打开仓库根目录——Agent 会自动读取 `AGENTS.md` / `CLAUDE.md` / `GEMINI.md` 完成环境探测与模块路由。

---

## 3. 八大内化能力域一览

| 模块目录 | 核心能力沉淀 | 关键脚本 / 工作流模板 |
| :--- | :--- | :--- |
| [`skills/local-comfy-infra`](./skills/local-comfy-infra/SKILL.md) | Apple Silicon (32GB) 本地部署、外置盘权重映射、量化选型与许可证审计、队列空闲 `/free` 释放、双模型同种子 A/B 横向对照 | `comfy_ab_compare.py` · `ab_moss_vs_qwen21.json` |
| [`skills/image-studio`](./skills/image-studio/SKILL.md) | `Z-Image Turbo` 极速基准帧、`FLUX.2 Klein 4B` 纯正面指令锁人物/空间一致改图、中文海报排版、`Real-ESRGAN` 4K 等比超分 | `render_image.py` · `workflows/comfyui/image/*.json` |
| [`skills/video-synthesis`](./skills/video-synthesis/SKILL.md) | `MiniMax H3` Metal 本地音画生成（`17n+5` 黄金帧与 128 BPM 锁拍）、`A→B + B→A` 无缝循环、裸眼 3D 静态护框破框、Apple MPS 流式 4K 10-bit (`hvc1`) 双母版封装 | `master_seamless_4k.py` · `nodes/local_h3_*` · `h3_ab_ba_seamless_loop.json` |
| [`skills/voice-tts-subs`](./skills/voice-tts-subs/SKILL.md) | `Qwen3-TTS` (`mlx-audio`) 本地多人设试听、**零语速畸变按留白权重精确锁死目标总秒数**、48kHz 暖声柔化、同步生成 `.srt`/`.ass` 与时间轴清单、Gemini TTS/转写 | `tts_timeline_builder.py` |
| [`skills/music-scoring`](./skills/music-scoring/SKILL.md) | `ACE-Step 1.5 Turbo` 8 步锁 BPM 电音大模型、零依赖 Node.js 立体声声画锚点合成器、Python 五声静心底乐 + 人声自动侧链闪避（`-4.2 dB`）混音、Lyria 3.5 | `procedural_score.mjs` · `duck_and_mix.py` · `acestep_15_bpm_club_drop.json` |
| [`skills/3d-blender-vj`](./skills/3d-blender-vj/SKILL.md) | `Hunyuan3D-2.1`「全身底模 + 2K 特写头雕」颈环双轨嫁接、分区胶囊刚性防穿模绑定、音频 FFT `30–145Hz` 底鼓驱动几何/灯光、四屏光学舞台映射、`pack_all` 单文件打包 | `workflows/blender/audio_fft_vj_tunnel.py` |
| [`skills/cloud-gpu-render`](./skills/cloud-gpu-render/SKILL.md) | Colab Pro+ (`G4 96GB Blackwell` / `A100`) 持久化工作台、Blender 5.3 OptiX **七大连乘提速杠杆**、单镜头隔离 60fps 光流补帧、`gemini-omni-1.2-flash` (`v1beta`) 并发批跑 | `Colab_3D_VJ_Workbench.ipynb` · `build_colab_workbench.py` · `run_omni_batch.py` |
| [`skills/programmatic-motion`](./skills/programmatic-motion/SKILL.md) | OpenMotion (`HyperFrames` + `GSAP`) 代码驱动高精矢量字标、网格排版与品牌概念片，支持浏览器实时预览与无头 Chrome 帧级确定性导出 | `workflows/openmotion/` |

---

## 4. 跨模态端到端实战配方（Playbooks）

- [**Playbook 01 · 大屏 4K 10-Bit 无缝循环与四屏裸眼 3D 破框管线**](./playbooks/01-led-4k-seamless-loop.md)
- [**Playbook 02 · 精确秒级口播跟练与冥想长视频管线**](./playbooks/02-timed-voice-meditation.md)
- [**Playbook 03 · 11 步 3D 角色电影级短片管线（本地装配 + Colab 重算力）**](./playbooks/03-3d-char-cinematic-mv.md)
- [**Playbook 04 · 开放世界第三人称连续巡游分镜管线**](./playbooks/04-3rd-person-patrol-cg.md)

---

## 5. 公开库安全、版权与隐私边界

- **零私密数据入库**：`.gitignore` 默认拦截 `.env`、API 密钥、个人/商业实拍原片、`.blend`/`.mp4`/`.wav` 二进制产物及模型权重；大型公开演示产物建议通过 GitHub Release 配合 SHA-256 清单分发。
- **模型许可证分级**：商业交付前请核对 [`skills/local-comfy-infra/SKILL.md`](./skills/local-comfy-infra/SKILL.md) 中的许可证矩阵，严格区分 `Apache-2.0`（如 `Z-Image Turbo`、`FLUX.2 Klein 4B`、`Qwen-Image 2512`、`Wan 2.2`、`ACE-Step 1.5`）与带地域或营收门槛的社区许可证（如 `MiniMax H3`、`HunyuanVideo`、`LTX-2.5`）。
