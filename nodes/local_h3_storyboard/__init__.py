"""Generate consecutive local H3 shots with automatic tail-frame continuity and gapless A/V muxing."""

from __future__ import annotations

import re
import tempfile
import uuid
from contextlib import ExitStack
from fractions import Fraction
from heapq import merge
from pathlib import Path

import av
import folder_paths
import nodes
import numpy as np
import torch
from comfy import model_management
from comfy_api.latest import InputImpl
from PIL import Image, ImageOps


def stream_layout(path: Path) -> list:
    with av.open(str(path)) as source:
        return [
            (s.type, s.codec_context.name, s.codec_context.width, s.codec_context.height, str(s.average_rate))
            if s.type == "video"
            else (s.type, s.codec_context.name, s.codec_context.sample_rate, s.codec_context.layout.name)
            for s in source.streams
            if s.type in ("video", "audio")
        ]


def join_audio(paths: list[Path], destination: Path) -> bool:
    with av.open(str(paths[0])) as source:
        streams = source.streams.audio
        if not streams:
            return False
        rate = streams[0].codec_context.sample_rate
        layout = streams[0].codec_context.layout.name
    with av.open(str(destination), "w") as out:
        encoder = out.add_stream("aac", rate=rate)
        encoder.layout = layout
        frame_clock = 0
        for path in paths:
            with av.open(str(path)) as source:
                for frame in source.decode(audio=0):
                    frame.pts = frame_clock
                    frame.time_base = Fraction(1, rate)
                    frame_clock += frame.samples
                    for packet in encoder.encode(frame):
                        out.mux(packet)
        for packet in encoder.encode(None):
            out.mux(packet)
    return True


def join_shots(paths: list[Path], dest: Path) -> None:
    expected = stream_layout(paths[0])
    if any(stream_layout(p) != expected for p in paths[1:]):
        raise ValueError("Shot dimensions, FPS, or audio layout differ across segments.")
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        work = Path(tmp)
        for i, path in enumerate(paths):
            (work / f"shot{i}.mp4").symlink_to(path.resolve())
        spec = work / "shots.ffconcat"
        spec.write_text("ffconcat version 1.0\n" + "".join(f"file shot{i}.mp4\n" for i in range(len(paths))))
        audio = work / "audio.m4a"
        has_audio = join_audio(paths, audio)
        with ExitStack() as stack:
            video = stack.enter_context(av.open(str(spec), format="concat", options={"safe": "1"}))
            sources = [(video, video.streams.video[0])]
            if has_audio:
                sound = stack.enter_context(av.open(str(audio)))
                sources.append((sound, sound.streams.audio[0]))
            out = stack.enter_context(av.open(str(work / "joined.mp4"), mode="w", options={"movflags": "+faststart"}))

            def packets(src, stream, target):
                for pkt in src.demux(stream):
                    if pkt.dts is not None:
                        ts = pkt.dts * pkt.time_base
                        pkt.stream = target
                        yield ts, pkt

            streams = [packets(c, s, out.add_stream_from_template(s)) for c, s in sources]
            for _, pkt in merge(*streams, key=lambda entry: entry[0]):
                out.mux(pkt)
        (work / "joined.mp4").replace(dest)


def last_frame(path: Path) -> torch.Tensor:
    with av.open(str(path)) as video:
        frame = None
        for frame in video.decode(video=0):
            pass
        if frame is None:
            raise ValueError("Previous shot contains no video frames.")
        rgb = frame.to_ndarray(format="rgb24")
    return torch.from_numpy(rgb).float().div(255).unsqueeze(0)


def ref_batch(frames: list[torch.Tensor], width: int, height: int) -> torch.Tensor:
    resized = []
    for frame in frames:
        rgb = (frame[0, :, :, :3].detach().cpu().clamp(0, 1) * 255).round().byte().numpy()
        pic = ImageOps.pad(Image.fromarray(rgb), (width, height), method=Image.Resampling.LANCZOS, color=(127, 127, 127))
        resized.append(torch.from_numpy(np.array(pic)).float().div(255))
    return torch.stack(resized)


class LocalH3Storyboard:
    CATEGORY = "Video/MiniMax H3"
    RETURN_TYPES = ("VIDEO",)
    FUNCTION = "generate"
    DESCRIPTION = "Separate 1-15 shot prompts with blank lines. Chains tail frames or multi-reference identity."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "shots": ("STRING", {"multiline": True, "default": "A ceramic teacup sits on a sunlit oak table as warm steam rises softly.\n\nCamera glides gently right; morning light catches drifting steam."}),
                "continuity": (["tail_frame_chain", "multi_reference_identity"],),
                "width": ("INT", {"default": 512, "min": 128, "max": 1344, "step": 32}),
                "height": ("INT", {"default": 288, "min": 128, "max": 1344, "step": 32}),
                "frames_per_shot": ("INT", {"default": 39, "min": 5, "max": 362, "step": 17}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 2**53 - 1}),
            },
            "optional": {f"reference_{n}": ("IMAGE",) for n in range(1, 6)},
        }

    def generate(self, shots, continuity, width, height, frames_per_shot, seed, **references):
        prompts = [s.strip() for s in re.split(r"\n\s*\n", shots.strip()) if s.strip()]
        if not 1 <= len(prompts) <= 15:
            raise ValueError("Provide 1 to 15 shot prompts separated by blank lines.")
        refs = [references[k] for k in sorted(references) if references[k] is not None]
        if any(ref.shape[0] != 1 for ref in refs):
            raise ValueError("Each reference input must have batch size 1.")
        guided = continuity == "multi_reference_identity"
        if (guided and not refs) or (not guided and len(refs) > 1):
            raise ValueError("tail_frame_chain accepts at most 1 initial frame; multi_reference_identity requires 1-5 refs.")

        engine = nodes.NODE_CLASS_MAPPINGS["LocalH3MetalVideo"]()
        run = Path(folder_paths.get_output_directory()) / "multimodality" / "h3_storyboard" / uuid.uuid4().hex[:12]
        run.mkdir(parents=True, exist_ok=True)
        files: list[Path] = []
        previous = None
        for i, prompt in enumerate(prompts):
            model_management.throw_exception_if_processing_interrupted()
            if guided:
                ordered = refs + ([previous] if previous is not None else [])
                hint = {"reference_image": ref_batch(ordered, width, height)}
                labels = ", ".join(f"<Picture {j + 1}>" for j in range(len(refs)))
                cont = f"Use <Picture {len(ordered)}> to continue the previous shot." if previous is not None else ""
                desc = (
                    f"subject_definitions: Preserve the subjects and scene in {labels}.\n"
                    f"summary: [reference generation] {prompt}\n"
                    f"retention_analysis: Keep the identities and visual details shown in the references. {cont}\n"
                    f"detailed_description: [Shot 1] {prompt}"
                )
                preset = "LightX2V Ref2VA 8-Step"
            else:
                hint = {"first_frame": previous if previous is not None else (refs[0] if refs else None)}
                prefix = (
                    "For the target video, at 0.00 seconds into the target video, "
                    "<Picture 1> (from [Shot 1]) is fully referenced.\n\n"
                ) if hint["first_frame"] is not None else ""
                desc = prefix + prompt
                preset = "FastH3 4-Step"

            (result,) = engine.generate(desc, preset, width, height, frames_per_shot, (seed + i) % (2**53), **hint)
            seg = run / f"{i + 1:02d}.mp4"
            result.save_to(str(seg))
            files.append(seg)
            if i + 1 < len(prompts):
                previous = last_frame(seg)

        merged = run / "storyboard_merged.mp4"
        join_shots(files, merged)
        return (InputImpl.VideoFromFile(str(merged)),)


class LocalH3JoinShots:
    CATEGORY = "Video/MiniMax H3"
    RETURN_TYPES = ("VIDEO",)
    FUNCTION = "join"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"first": ("VIDEO",), "second": ("VIDEO",)}}

    def join(self, first, second):
        tmp = Path(folder_paths.get_temp_directory())
        dest = tmp / f"h3-joined-{uuid.uuid4().hex}.mp4"
        with tempfile.TemporaryDirectory(dir=tmp) as work:
            parts = [Path(work) / "01.mp4", Path(work) / "02.mp4"]
            for clip, p in zip((first, second), parts):
                clip.save_to(str(p))
            join_shots(parts, dest)
        return (InputImpl.VideoFromFile(str(dest)),)


NODE_CLASS_MAPPINGS = {
    "LocalH3Storyboard": LocalH3Storyboard,
    "LocalH3JoinShots": LocalH3JoinShots,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "LocalH3Storyboard": "MiniMax H3 · Storyboard Tail-Chain & Mux",
    "LocalH3JoinShots": "MiniMax H3 · Gapless Join Two Clips",
}
