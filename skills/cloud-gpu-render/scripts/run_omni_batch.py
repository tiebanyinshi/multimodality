#!/usr/bin/env python3
"""Async/sequential batch video runner for Gemini (`gemini-omni-1.2-flash` over v1beta).

Enforces google-genai `v1beta` API version required by Interactions video generation,
validates local synthetic keyframe inputs before upload, and writes structured run logs.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path


def validate_jobs(jobs: list[dict]) -> list[str]:
    errors: list[str] = []
    for idx, job in enumerate(jobs):
        jid = job.get("id", f"job_{idx}")
        if not job.get("prompt", "").strip():
            errors.append(f"{jid}: missing non-empty 'prompt'")
        for key in ("first_frame", "last_frame"):
            if job.get(key):
                p = Path(job[key]).expanduser()
                if not p.is_file():
                    errors.append(f"{jid}: {key} file not found: {p}")
    return errors


def run_batch(jobs: list[dict], out_dir: Path, model_id: str) -> list[dict]:
    from google import genai
    from google.genai import types

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set in environment")

    client = genai.Client(api_key=api_key, http_options=types.HttpOptions(api_version="v1beta"))
    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []

    for job in jobs:
        jid = job["id"]
        target_mp4 = out_dir / f"{jid}.mp4"
        if target_mp4.is_file() and not job.get("overwrite", False):
            results.append({"id": jid, "state": "skipped_existing", "path": str(target_mp4)})
            continue

        t0 = time.time()
        cfg_kwargs: dict = {
            "aspect_ratio": job.get("aspect_ratio", "9:16"),
        }
        if job.get("last_frame"):
            last_bytes = Path(job["last_frame"]).expanduser().read_bytes()
            cfg_kwargs["last_frame"] = types.Image(image_bytes=last_bytes, mime_type="image/png")

        first_img = None
        if job.get("first_frame"):
            first_bytes = Path(job["first_frame"]).expanduser().read_bytes()
            first_img = types.Image(image_bytes=first_bytes, mime_type="image/png")

        op = client.models.generate_videos(
            model=model_id,
            prompt=job["prompt"],
            image=first_img,
            config=types.GenerateVideosConfig(**cfg_kwargs),
        )
        while not op.done:
            time.sleep(8)
            op = client.operations.get(op)

        vid = op.response.generated_videos[0].video
        client.files.download(file=vid)
        vid.save(str(target_mp4))
        results.append({
            "id": jid,
            "state": "completed",
            "path": str(target_mp4),
            "elapsed_sec": round(time.time() - t0, 2),
        })
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=Path, required=False, help="JSON file containing list of shot jobs")
    parser.add_argument("--model", default="gemini-omni-1.2-flash")
    parser.add_argument("--out-dir", type=Path, default=Path("./output/omni_batch"))
    parser.add_argument("--dry-run", action="store_true", help="Validate jobs schema and input files offline")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        sample = [{"id": "shot_01", "prompt": "Smooth camera tracking along sunlit corridor", "aspect_ratio": "9:16"}]
        assert validate_jobs(sample) == []
        print(json.dumps({"self_test": "passed", "validated_jobs": len(sample)}))
        return 0

    if not args.jobs or not args.jobs.is_file():
        parser.error("Provide --jobs <path.json> or --self-test")

    jobs = json.loads(args.jobs.read_text(encoding="utf-8"))
    errs = validate_jobs(jobs)
    if errs:
        print(json.dumps({"valid": False, "errors": errs}, ensure_ascii=False, indent=2), file=sys.stderr)
        return 2

    if args.dry_run:
        print(json.dumps({"dry_run": True, "valid": True, "job_count": len(jobs), "model": args.model}, indent=2))
        return 0

    summary = run_batch(jobs, args.out_dir, args.model)
    print(json.dumps({"state": "completed", "results": summary}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
