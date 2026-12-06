# Playbook 01 · 大屏 4K 10-Bit 无缝循环与四屏裸眼 3D 破框管线

> **适用场景**：舞台/酒吧/展厅 LED 主屏 4K 无缝循环视觉、多屏（前/顶/左/右）同毫秒卡点联动、裸眼 3D 出屏破框特效。
> **调用模块**：`image-studio` → `music-scoring` → `video-synthesis` → （可选）`3d-blender-vj` / `cloud-gpu-render`。

## 1. BPM 与帧格锁定（开工前必算）

先锁死整数循环帧格，杜绝播控软件循环百次后产生毫秒漂移：
- **128 BPM 黄金档**：`2 小节 (8 拍) × 24 fps = 精确 90 帧 (3.75s)` —— 恰好吻合 `MiniMax H3` 原生 `17×5 + 5 = 90` 帧。
- **150 BPM 高能档**：`4 小节 (16 拍) × 30 fps = 精确 192 帧 (6.40s)` —— 每拍精确 12 帧。
- **96 / 80 BPM 慢速叙事档**：双段 `124 帧 × 2` 或 `141 帧 × 2` 去重后通过环形光流插帧对齐精确 `10.00s` 或 `12.00s` @ 30fps。

## 2. 标准五步流水线

1. **锚定首尾基准帧 `KF_A`（`image-studio`）**：
   - 使用 `Z-Image Turbo` 生成无文字、构图居中的 `16:9` 基准帧 `KF_A`（如需裸眼 3D 破框，四周预留高对比雕塑/建筑实体画框）。
2. **一致派生中段高潮帧 `KF_B`（`FLUX.2 Klein 4B`）**：
   - 严禁从纯文本独立生成 `KF_B`。将 `KF_A` 输入 `render_image.py edit`，纯正面指令锁死背景柱列、地面反射与人物五官衣着，仅描述高潮动势（如披风外扬、光束收拢或双手突破画框前伸）。
3. **双向闭环视频生成（`video-synthesis`）**：
   - 加载 `workflows/comfyui/video/h3_ab_ba_seamless_loop.json`，分别渲染前段 `S1 (A→B)` 与后段 `S2 (B→A)`。
   - 若制作裸眼 3D 破框：对静态画框区域应用高斯羽化像素锚定，对突破边框的前景高帧差像素自动放行压盖。
4. **4K 10-Bit 流式超分与环形母版封装**：
   ```bash
   python3 skills/video-synthesis/scripts/master_seamless_4k.py \
     --shot1 S1_AB.mp4 --shot2 S2_BA.mp4 \
     --duration 10.0 --fps 30 --upscale realesrgan \
     --out-dir ./output/led_master
   ```
5. **（可选）四屏联动光学实景预演（`3d-blender-vj`）**：
   - 用 `ACE-Step 1.5` 生成同 BPM 舞曲并提取 `30–145 Hz` 底鼓 FFT 包络驱动顶屏/左右副屏高光；
   - 在 Blender 5.3 Cycles 中将 4 路 MP4 贴为自发光视频材质，配合体积雾与湿黑反射地面渲染真实舞台光学交互。

## 3. 交付门禁

```bash
python3 scripts/validate_media.py ./output/led_master/master_4k_h265_10bit.mp4 \
  --expect-width 3840 --expect-height 2160 --expect-fps 30 --expect-duration 10.0 \
  --loop-check --max-loop-rmse 12.0 --contact-sheet ./output/led_master/qa_sheet.jpg
```
