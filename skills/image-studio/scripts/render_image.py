#!/usr/bin/env python3
"""Environment-decoupled ComfyUI CLI for text-to-image, reference edit, and 4K upscale."""

from __future__ import annotations

import argparse
import hashlib
import json
import mimetypes
import os
import re
import secrets
import struct
import sys
import time
import uuid
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import ProxyHandler, Request, build_opener

ROOT = Path(__file__).resolve().parents[3]
TEMPLATES = ROOT / "workflows" / "comfyui" / "image"
HTTP = build_opener(ProxyHandler({}))
MODES = ("text", "edit", "upscale")
MODEL_INPUTS = {
    "ckpt_name": "checkpoints",
    "unet_name": "diffusion_models",
    "clip_name": "text_encoders",
    "vae_name": "vae",
    "lora_name": "loras",
    "model_name": "upscale_models",
}


def load_dotenv() -> None:
    env_file = ROOT / ".env"
    if not env_file.is_file():
        return
    for raw in env_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip("'\""))


def api_base() -> str:
    return os.environ.get("MM_COMFY_URL", "http://127.0.0.1:8188").rstrip("/")


def comfy_output_dir() -> Path:
    if os.environ.get("MM_COMFY_OUTPUT"):
        return Path(os.environ["MM_COMFY_OUTPUT"]).expanduser()
    if os.environ.get("MM_COMFY_ROOT"):
        return Path(os.environ["MM_COMFY_ROOT"]).expanduser() / "output"
    return ROOT / "output"


def api(path: str, data: dict | bytes | None = None, content_type: str = "application/json") -> dict:
    body = json.dumps(data).encode("utf-8") if isinstance(data, dict) else data
    req = Request(api_base() + path, data=body, headers={"Content-Type": content_type})
    try:
        with HTTP.open(req, timeout=45) as resp:
            return json.load(resp)
    except HTTPError as exc:
        msg = exc.read(8192).decode(errors="replace")
        raise RuntimeError(f"ComfyUI {path}: HTTP {exc.code} {msg}") from exc


def load_template(mode: str) -> dict:
    return json.loads((TEMPLATES / f"{mode}.json").read_text(encoding="utf-8"))


def upload_image(image_path: str) -> str:
    path = Path(image_path).expanduser()
    content = path.read_bytes()
    suffix = path.suffix.lower()
    if not re.fullmatch(r"\.[a-z0-9]+", suffix):
        suffix = ".img"
    filename = hashlib.sha256(content).hexdigest() + suffix
    mime = mimetypes.guess_type(filename)[0] or "application/octet-stream"
    boundary = uuid.uuid4().hex
    head = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="subfolder"\r\n\r\n'
        f"multimodality-studio\r\n--{boundary}\r\n"
        f'Content-Disposition: form-data; name="image"; filename="{filename}"\r\n'
        f"Content-Type: {mime}\r\n\r\n"
    ).encode("utf-8")
    uploaded = api(
        "/upload/image",
        head + content + f"\r\n--{boundary}--\r\n".encode("utf-8"),
        f"multipart/form-data; boundary={boundary}",
    )
    return "/".join(filter(None, (uploaded.get("subfolder"), uploaded["name"])))


def size_arg(value: str) -> tuple[int, int]:
    m = re.fullmatch(r"(\d+)[xX×](\d+)", value)
    if not m:
        raise argparse.ArgumentTypeError("use WIDTHxHEIGHT, e.g. 1024x576")
    w, h = map(int, m.groups())
    if w <= 0 or h <= 0:
        raise argparse.ArgumentTypeError("dimensions must be positive")
    return w, h


def build_graph(args: argparse.Namespace, job_id: str) -> tuple[dict, int | None]:
    graph = load_template(args.command)
    save_id = "150" if args.command == "edit" else "9"
    graph[save_id]["inputs"]["filename_prefix"] = f"multimodality/{args.command}-{job_id}"
    seed = None if args.command == "upscale" else args.seed

    if args.command in ("text", "edit"):
        seed = secrets.randbits(53) if seed is None else seed
        if not 0 <= seed <= 2**64 - 1:
            raise ValueError("seed must fit an unsigned 64-bit integer")
        if not args.prompt.strip():
            raise ValueError("prompt must contain text")
        if args.steps is not None and args.steps < 1:
            raise ValueError("steps must be positive")

    if args.command == "text":
        graph["27"]["inputs"]["text"] = args.prompt
        graph["3"]["inputs"]["seed"] = seed
        if args.size:
            graph["13"]["inputs"]["width"], graph["13"]["inputs"]["height"] = args.size
        if args.steps:
            graph["3"]["inputs"]["steps"] = args.steps
    elif args.command == "edit":
        graph["74"]["inputs"]["text"] = args.prompt
        graph["73"]["inputs"]["noise_seed"] = seed
        graph["151"]["inputs"]["image"] = "<dry-run-input>" if args.dry_run else upload_image(args.input)
        if args.size:
            w, h = args.size
            graph["80"]["inputs"]["megapixels"] = round(w * h / (1024 * 1024), 4)
        if args.steps:
            graph["62"]["inputs"]["steps"] = args.steps
    else:
        if args.long_edge <= 0:
            raise ValueError("long-edge must be positive")
        graph["5"]["inputs"]["image"] = "<dry-run-input>" if args.dry_run else upload_image(args.input)
        graph["4"]["inputs"]["largest_size"] = args.long_edge

    return graph, seed


def collect_images(entry: dict) -> list[dict]:
    out_root = comfy_output_dir().resolve()
    result = []
    for node in entry.get("outputs", {}).values():
        for item in node.get("images", []):
            if item.get("type") != "output":
                continue
            rel = Path(item.get("subfolder", "")) / item["filename"]
            path = (out_root / rel).resolve()
            info: dict = {"relative_path": str(rel), "path": str(path)}
            if path.is_file():
                header = path.read_bytes()[:24]
                if header[:8] == b"\x89PNG\r\n\x1a\n" and header[12:16] == b"IHDR":
                    info["width"], info["height"] = struct.unpack(">II", header[16:24])
            result.append(info)
    return result


def job_status(job_id: str) -> dict:
    queue = api("/queue")
    for key, state in (("queue_running", "running"), ("queue_pending", "pending")):
        if any(item[1] == job_id for item in queue.get(key, [])):
            return {"state": state, "prompt_id": job_id}
    entry = api("/history/" + job_id).get(job_id)
    if entry:
        status = entry.get("status", {})
        if status.get("status_str") == "error":
            errors = [
                d.get("exception_message", kind)
                for kind, d in status.get("messages", [])
                if kind in ("execution_error", "execution_interrupted")
            ]
            return {"state": "failed", "prompt_id": job_id, "errors": errors}
        files = collect_images(entry)
        if files:
            return {"state": "completed", "prompt_id": job_id, "images": files}
        return {"state": "failed", "prompt_id": job_id, "errors": ["Completed without saved output"]}
    return {"state": "unknown", "prompt_id": job_id}


def wait_for_job(job_id: str, timeout: int) -> dict:
    deadline = time.monotonic() + timeout
    while True:
        cur = job_status(job_id)
        if cur["state"] in ("completed", "failed", "unknown"):
            return cur
        rem = deadline - time.monotonic()
        if rem <= 0:
            return {**cur, "timed_out": True}
        time.sleep(min(3.0, rem))


def doctor() -> dict:
    system = api("/system_stats")
    exec_info = api("/prompt").get("exec_info", {})
    available_classes = set(api("/object_info"))
    inventories: dict[str, set[str]] = {}
    checks = {}
    for mode in MODES:
        graph = load_template(mode)
        missing = []
        for node in graph.values():
            if node["class_type"] not in available_classes:
                missing.append("node " + node["class_type"])
            for field, category in MODEL_INPUTS.items():
                val = node["inputs"].get(field)
                if not isinstance(val, str):
                    continue
                if category not in inventories:
                    inventories[category] = set(api("/models/" + quote(category)))
                if val not in inventories[category]:
                    missing.append(f"{category}/{val}")
        checks[mode] = {"ready": not missing, "missing": sorted(set(missing))}
    return {
        "service": api_base(),
        "output_dir": str(comfy_output_dir()),
        "comfyui": system["system"]["comfyui_version"],
        "devices": [d["name"] for d in system["devices"]],
        **exec_info,
        "workflows": checks,
        "ready": all(c["ready"] for c in checks.values()),
    }


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="command", required=True)
    cmds.add_parser("doctor", aliases=["status"], help="Verify ComfyUI nodes and model weights")
    job = cmds.add_parser("job", help="Query or wait on an existing prompt_id")
    job.add_argument("prompt_id", type=uuid.UUID)
    job.add_argument("--wait", action="store_true")
    job.add_argument("--timeout", type=int, default=1800)

    for mode in MODES:
        sub = cmds.add_parser(mode)
        if mode in ("text", "edit"):
            sub.add_argument("--prompt", required=True)
            sub.add_argument("--seed", type=int)
            sub.add_argument("--size", type=size_arg, metavar="WIDTHxHEIGHT")
            sub.add_argument("--steps", type=int)
        if mode != "text":
            sub.add_argument("--input", required=True, help="Local source image path")
        if mode == "upscale":
            sub.add_argument("--long-edge", type=int, default=3840)
        sub.add_argument("--dry-run", action="store_true", help="Build and print API graph offline")
        sub.add_argument("--no-wait", action="store_true")
        sub.add_argument("--timeout", type=int, default=1800)

    args = parser.parse_args()
    if args.command in ("doctor", "status"):
        result = doctor()
    elif args.command == "job":
        jid = str(args.prompt_id)
        result = wait_for_job(jid, args.timeout) if args.wait else job_status(jid)
    else:
        jid = str(uuid.uuid4())
        graph, seed = build_graph(args, jid)
        if args.dry_run:
            result = {"dry_run": True, "mode": args.command, "seed": seed, "node_count": len(graph), "graph": graph}
        else:
            reply = api("/prompt", {"prompt": graph, "prompt_id": jid})
            result = {"prompt_id": reply["prompt_id"], "state": "submitted", "seed": seed}
            if not args.no_wait:
                result.update(wait_for_job(result["prompt_id"], args.timeout))

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return int(result.get("ready") is False or result.get("timed_out") or result.get("state") in ("failed", "unknown"))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, RuntimeError, URLError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        sys.exit(1)
