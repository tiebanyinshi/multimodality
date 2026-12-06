#!/usr/bin/env python3
"""Sequential A/B model comparison runner for local ComfyUI.

Splits a dual-branch `ImageStitch` API workflow into isolated sub-graphs, frees unified
memory between runs so 32GB hosts never OOM, and stitches a side-by-side sheet.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
import uuid
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

ROOT = Path(__file__).resolve().parents[3]
HTTP = build_opener(ProxyHandler({}))


def comfy_url() -> str:
    return os.environ.get("MM_COMFY_URL", "http://127.0.0.1:8188").rstrip("/")


def comfy_output() -> Path:
    env = os.environ.get("MM_COMFY_OUTPUT")
    if env:
        return Path(env).expanduser()
    comfy_root = os.environ.get("MM_COMFY_ROOT")
    if comfy_root:
        return Path(comfy_root).expanduser() / "output"
    return ROOT / "output"


def request_api(endpoint: str, payload: dict | None = None) -> dict:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = Request(f"{comfy_url()}/{endpoint.lstrip('/')}", data=data, headers={"Content-Type": "application/json"})
    try:
        with HTTP.open(req, timeout=30) as resp:
            raw = resp.read()
            return json.loads(raw) if raw else {}
    except HTTPError as exc:
        raise RuntimeError(exc.read().decode(errors="replace")) from exc


def extract_branch(graph: dict, link: list) -> dict:
    sub: dict = {}

    def visit(node_id: str) -> None:
        if node_id in sub:
            return
        node = graph[node_id]
        sub[node_id] = json.loads(json.dumps(node))
        for val in node.get("inputs", {}).values():
            if isinstance(val, list) and len(val) == 2 and str(val[0]) in graph:
                visit(str(val[0]))

    visit(str(link[0]))
    return sub


def wait_and_free() -> None:
    while any(request_api("queue").values()):
        time.sleep(3)
    request_api("free", {"unload_models": True, "free_memory": True})
    time.sleep(1.5)


def run_branch(label: str, graph: dict, out_root: Path) -> Path:
    prompt_id = str(uuid.uuid4())
    request_api("prompt", {"prompt_id": prompt_id, "prompt": graph, "client_id": "mm-ab-compare"})
    absent = 0
    while True:
        hist = request_api(f"history/{prompt_id}").get(prompt_id)
        if hist:
            break
        q = request_api("queue")
        present = any(item[1] == prompt_id for bucket in q.values() for item in bucket)
        absent = 0 if present else absent + 1
        if absent >= 3:
            raise RuntimeError(f"Branch {label} ({prompt_id}) vanished from queue without history")
        time.sleep(3)

    if not hist.get("status", {}).get("completed"):
        raise RuntimeError(f"Branch {label} failed: {hist.get('status')}")
    img = next(i for v in hist.get("outputs", {}).values() for i in v.get("images", []))
    rel = Path(img.get("subfolder", "")) / img["filename"]
    full = out_root / rel
    if not full.is_file():
        raise FileNotFoundError(f"Expected output file missing on disk: {full} (set MM_COMFY_OUTPUT)")
    return rel


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--graph",
        type=Path,
        default=ROOT / "workflows/comfyui/image/ab_moss_vs_qwen21.json",
        help="Path to dual-branch ImageStitch API JSON",
    )
    parser.add_argument("--prompt", help="Override shared multiline prompt")
    parser.add_argument("--seed", type=int, default=74465, help="Shared KSampler seed")
    parser.add_argument("--dry-run", action="store_true", help="Validate branch extraction offline")
    args = parser.parse_args()

    graph = json.loads(args.graph.read_text(encoding="utf-8"))
    if args.prompt:
        for node in graph.values():
            if node.get("class_type") == "PrimitiveStringMultiline":
                node["inputs"]["value"] = args.prompt
    for node in graph.values():
        if node.get("class_type") == "KSampler":
            node["inputs"]["seed"] = args.seed

    stitch_id, stitch = next((k, v) for k, v in graph.items() if v.get("class_type") == "ImageStitch")
    left_sub = extract_branch(graph, stitch["inputs"]["image1"])
    right_sub = extract_branch(graph, stitch["inputs"]["image2"])

    if args.dry_run:
        print(json.dumps({
            "dry_run": True,
            "stitch_node": stitch_id,
            "left_branch_nodes": len(left_sub),
            "right_branch_nodes": len(right_sub),
            "seed": args.seed,
        }, indent=2))
        return 0

    out_root = comfy_output()
    request_api("system_stats")
    prefix = f"multimodality/ab/{dt.datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}/"
    composite: dict = {"1": {"class_type": "ImageStitch", "inputs": dict(stitch["inputs"])}}

    for key, label, load_id, branch_graph in [
        ("image2", "right", "2", right_sub),
        ("image1", "left", "3", left_sub),
    ]:
        wait_and_free()
        link = stitch["inputs"][key]
        branch_graph["1000"] = {"class_type": "SaveImage", "inputs": {"images": link, "filename_prefix": prefix + label}}
        rel_path = run_branch(label, branch_graph, out_root)
        composite[load_id] = {"class_type": "LoadImage", "inputs": {"image": rel_path.as_posix() + " [output]"}}
        composite["1"]["inputs"][key] = [load_id, 0]

    composite["4"] = {"class_type": "SaveImage", "inputs": {"images": ["1", 0], "filename_prefix": prefix + "side_by_side"}}
    final_rel = run_branch("composite", composite, out_root)
    wait_and_free()
    print(json.dumps({"state": "completed", "path": str(out_root / final_rel), "seed": args.seed}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
