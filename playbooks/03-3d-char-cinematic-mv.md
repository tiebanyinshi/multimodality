# Playbook 03 · 11 步 3D 角色电影级短片管线（本地装配 + Colab 重算力）

> **适用场景**：高精度 3D 原创角色 MV、赛博舞台概念片、60fps 光追镜头序列——任何轻薄本均可编排，重算力交由云端 GPU 一站式渲染。
> **调用模块**：`image-studio` → `cloud-gpu-render` (`Hunyuan3D-2.1`) → `3d-blender-vj` → `cloud-gpu-render` (`Colab OptiX`)。

## 1. 十一阶段标准目录契约

每个复杂 3D 短片工程按阶段建立子目录，跨阶段通过 `production_manifest.json` 传递状态：
`01_concept` → `02_modeling_uv` → `03_materials_pbr` → `04_scene_layout` → `05_lighting_hdri` → `06_rigging` → `07_animation` → `08_camera` → `09_playblast` → `10_formal_render` → `11_post_master`。

## 2. 五步极速闭环 SOP

1. **双参考图生成（`01_concept`）**：
   - 用 `image-studio` 生成同一角色的 **平光无影灰底（`#E6E8EC`）对称 A-Pose 全身图** + **1:1 紧密裁剪头颈正视图**（四周留 10% 边距）。
2. **云端双轨 3D 重建（`02_modeling_uv`）**：
   - 在 Colab GPU 运行 `Hunyuan3D-2.1`（锁定 `transformers==4.46.3`，Stage 1 后清空显存再加载 Stage 2），10 分钟分别产出全身 `.obj + 2K PBR` 与专属 2K 特写头雕。
3. **本机颈环嫁接、分区胶囊绑定与快检（`03`–`09`）**：
   - 在颈环/衣领分界线嫁接高精头雕，双网格执行 `Merge by Distance` 消除鼻梁 UV 接缝法线硬边；校准 `AgX` 皮肤 `Roughness 0.48–0.58` + 微量 `BURLEY` SSS；
   - 分区胶囊刚性/柔体绑定（头颈与手掌 100% 刚性锁死 + `Preserve Volume`）；材质发光/眨眼直接对节点打关键帧；
   - 按 BPM 编排非等长快慢交替镜头（三分法偏轴 + 前景虚化遮挡 + `14°–26°` 荷兰角），渲染 16 采样 `4×3` 预览总览图确认无穿模后，执行 `bpy.ops.file.pack_all()` 保存压缩单文件 `.blend`。
4. **Colab OptiX 七杠杆并发渲染与分镜隔离 60fps 补帧（`10`–`11`）**：
   - 上传单文件 `.blend` 至 Google Drive，打开 `workflows/colab/Colab_3D_VJ_Workbench.ipynb`（选 `A100` 或 `G4`）；
   - 自动拉起同版本 Blender 5.3 Linux 多进程、`OPTIX + OPENIMAGEDENOISE`、75% 分辨率光追 + Lanczos 超分、**单镜头内部隔离 30→60fps 光流插帧**（跨镜头硬切零鬼影）及胶片颗粒/辉光封装。
5. **验片与云端算力销毁**：
   - 同步成品 MP4 回本地跑 `validate_media.py`，立即在 Colab 执行 **`Disconnect and delete runtime`**（确认 `0 active sessions`）。
