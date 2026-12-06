#!/usr/bin/env python3
"""Environment readiness probe for the Multimodality Harness.

Checks local binaries (ffmpeg, ffprobe, blender, node, gemini-api), Python packages
(mlx_audio), and loopback ComfyUI service + installed model categories without mutating state.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

ROOT = Path(__file__).resolve().parents[1]


def load_dotenv(env_path: Path) -> None:
    if not env_path.is_file():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        os.environ.setdefault(key.strip(), val.strip().strip("'\""))


def check_binary(name_or_path: str, version_flag: str = "--version") -> dict:
    resolved = shutil.which(name_or_path) or (name_or_path if Path(name_or_path).is_file() else None)
    if not resolved:
        return {"available": False, "path": None}
    try:
        proc = subprocess.run(
            [resolved, version_flag],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        first_line = (proc.stdout or proc.stderr).strip().splitlines()[0] if (proc.stdout or proc.stderr) else ""
        return {"available": True, "path": resolved, "version": first_line[:120]}
    except Exception as exc:
        return {"available": True, "path": resolved, "version": f"probe_error: {exc}"}


def check_python_module(mod_name: str) -> bool:
    try:
        __import__(mod_name)
        return True
    except Exception:
        return False


def probe_comfyui(base_url: str) -> dict:
    opener = build_opener(ProxyHandler({}))
    try:
        req = Request(f"{base_url.rstrip('/')}/system_stats")
        with opener.open(req, timeout=3) as resp:
            stats = json.load(resp)
        model_counts = {}
        for cat in ("checkpoints", "diffusion_models", "unet", "text_encoders", "vae", "loras", "upscale_models"):
            try:
                with opener.open(Request(f"{base_url.rstrip('/')}/models/{cat}"), timeout=3) as mresp:
                    items = json.load(mresp)
                    model_counts[cat] = len(items) if isinstance(items, list) else 0
            except Exception:
                model_counts[cat] = 0
        return {
            "reachable": True,
            "url": base_url,
            "comfyui_version": stats.get("system", {}).get("comfyui_version"),
            "devices": [d.get("name") for d in stats.get("devices", [])],
            "model_counts": model_counts,
        }
    except (URLError, TimeoutError, OSError, ValueError) as exc:
        return {"reachable": False, "url": base_url, "reason": str(exc)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")

    comfy_url = os.environ.get("MM_COMFY_URL", "http://127.0.0.1:8188")
    ffmpeg_bin = os.environ.get("MM_FFMPEG_BIN", "ffmpeg")
    ffprobe_bin = os.environ.get("MM_FFPROBE_BIN", "ffprobe")
    blender_bin = os.environ.get("MM_BLENDER_BIN", "blender")
    h3_runtime = os.environ.get("MM_H3_RUNTIME", "")

    report = {
        "host": {
            "os": platform.system(),
            "arch": platform.machine(),
            "python": sys.version.split()[0],
            "env_file_present": (ROOT / ".env").is_file(),
        },
        "binaries": {
            "ffmpeg": check_binary(ffmpeg_bin, "-version"),
            "ffprobe": check_binary(ffprobe_bin, "-version"),
            "node": check_binary("node", "--version"),
            "blender": check_binary(blender_bin, "--version"),
            "gemini_api_cli": check_binary("gemini-api", "--version"),
            "h3_metal_runtime": {"available": bool(h3_runtime and Path(h3_runtime).is_file()), "path": h3_runtime or None},
        },
        "python_Capabilities": {
            "mlx_audio": check_python_module("mlx_audio"),
            "numpy": check_python_module("numpy"),
            "scipy": check_python_module("scipy"),
            "google_genai": check_python_module("google.genai"),
        },
        "services": {
            "comfyui": probe_comfyui(comfy_url),
        },
        "cloud_keys_configured": {
            "GEMINI_API_KEY": bool(os.environ.get("GEMINI_API_KEY")),
            "HF_TOKEN": bool(os.environ.get("HF_TOKEN")),
        },
    }

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(f"=== Multimodality Harness Doctor ({report['host']['os']} {report['host']['arch']}) ===")
        for name, info in report["binaries"].items():
            mark = "OK" if info.get("available") else "MISSING"
            print(f"  [Binary]  {name:<18}: {mark}")
        c = report["services"]["comfyui"]
        c_status = f"ONLINE (v{c.get('comfyui_version')}, models={c.get('model_counts')})" if c["reachable"] else f"OFFLINE ({c.get('reason')})"
        print(f"  [Service] comfyui           : {c_status}")
        print(f"  [Python]  mlx_audio={report['python_Capabilities']['mlx_audio']} | google_genai={report['python_Capabilities']['google_genai']}")
        print(f"  [Cloud]   GEMINI_API_KEY={report['cloud_keys_configured']['GEMINI_API_KEY']} | HF_TOKEN={report['cloud_keys_configured']['HF_TOKEN']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
