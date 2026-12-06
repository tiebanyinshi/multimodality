---
name: 3d-blender-vj
description: Build high-detail 3D characters via Hunyuan3D-2.1 body+head grafting, rig penetration-free armatures, and generate audio-FFT-reactive seamless VJ loops or 4-screen club LED stage optics in Blender 5.3.
---

# 3D Character Grafting, Penetration-Free Rigging & Blender VJ Stage

## 1. Architecture: Local Light Assembly + Cloud Heavy Raytracing

- **Local Mac / Workstation**: Modeling cleanup, neck-ring head grafting, capsule rigging, camera/BPM animation baking, 16-sample `4×3` playblast check, and single-file packing.
- **Portability Iron Law**: Always pack every external texture before saving or uploading to cloud GPUs, and keep local & cloud Blender versions strictly identical (e.g., `5.3.0`):
  ```python
  bpy.ops.file.pack_all()
  bpy.ops.wm.save_as_mainfile(filepath=out_blend, compress=True)
  ```

## 2. Cinema-Grade 3D Character Method (`Hunyuan3D-2.1` Dual-Track Graft)

Avoid commercial 3D SaaS export paywalls and low-res single-pass faces:
1. **Full-Body Base Mesh**: Feed a symmetric A-pose, flat-lit neutral gray (`#E6E8EC`) full-body sheet into `Hunyuan3D-2.1` (Stage 1 shape + Stage 2 `2048×2048` PBR) to capture silhouette, garment folds, and boots (40k–50k faces).
2. **Dedicated 2K Head Sculpt**: Feed a **1:1 tightly cropped front head + neck + collar portrait** (no shoulders, 10% margin, flat light) into a second `Hunyuan3D-2.1` pass—allocating **100% of 45k faces and an entire 2K PBR map** to iris, eyelashes, lips, and hair strands.
3. **Seamless Neck-Ring Graft & Seam Weld**: Slice the blurry head off the body mesh above the clavicle/choker line, align and join the 2K head sculpt, run `Remove Doubles / Merge by Distance` on both `.obj` imports (eliminates vertical UV-seam normal creases on nose/chin), and apply 2–3 light vertex smooth passes on bare skin.
4. **Anti-Plastic PBR Calibration (`AgX` / `ACES`)**: Skin `Roughness = 0.48–0.58` with restrained `BURLEY` SSS (`Weight ≈ 0.20, Scale ≈ 0.007`); matte fabric `0.72–0.88`; leather/metal `0.35–0.45`.

## 3. Penetration-Free Rigging & Headless Animation Rules (Verified Pitfalls)

1. **Partitioned Capsule Weights > `ARMATURE_AUTO`**: Enable `use_deform` only on anatomical bones; lock vertices above neck **100% rigid to `head`**, beyond wrists **100% rigid to `hand_l/r`**, and split legs strictly by `X` sign. Enable Armature `Preserve Volume` (Dual-Quaternion) + 3–4 Laplacian smooth passes.
2. **Half-Space Clip Plane for Props**: For props emerging from bodies/walls, attach a shader local half-space transparency clip plane to the parent bone instead of intersecting geometry.
3. **No Cross-Object Python Drivers in Headless CLI**: Keyframe shader node inputs (`Emission Strength`, blink masks, color shifts) directly via `socket.keyframe_insert("default_value", frame=f)`—Python drivers frequently get blocked or desynced in `-b` background renders.
4. **Mathematical Loop Harmonics**: Drive wind, floating debris, and camera sway exclusively with integer-period harmonics `sin(2π * k * frame / N)` so frame `0` and frame `N` match in position and velocity.

## 4. Audio-FFT Reactive VJ Tunnel & Control-Pass Generator

Generates a seamless looping 3D scene driven by real `30–145 Hz` kick-drum FFT energy (or exact BPM curves), exporting `.blend`, `keyframe_0001.png` (anchor), `beauty`, `depth` (for H3 ControlNet 2.0), and `clay` (for H3 Ref2VA):

```bash
"$MM_BLENDER_BIN" -b --python workflows/blender/audio_fft_vj_tunnel.py -- \
  --mode control_passes --bpm 128 --bars 2 --fps 24 --res 1280x720 --out ./output/vj_passes
```
For multi-screen venue pre-vis (front/top/left/right LED walls), map finished loop MP4s as **Emissive Movie Textures** inside a dark volumetric Cycles hall with a glossy floor so screens physically illuminate fog and reflections.
