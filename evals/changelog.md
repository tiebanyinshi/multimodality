# Multimodality Harness — Evolution & A/B Changelog

> **Maintenance Cadence**:
> - **Before adding any Skill / rule**: Run affected tasks in `evals/benchmark_tasks.yaml` (With vs. Without); keep only if quality or pass-rate improves measurably.
> - **Monthly**: Prune stale rules and redundant prompt instructions.
> - **On model upgrade**: Re-run `T01`–`T06` and **delete** rules that the newer model handles natively.

| Date | Version | Variable Changed | Tasks Tested | Outcome & Metric Delta | Decision |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 2026-12-06 | `v0.1.0` | Initial Self-Harness architecture (`<80`-line `AGENTS.md` + 8 orthogonal skills + CLI `--self-test` gates) | `doctor.py` + `validate_media` + `master_seamless_4k` + `tts_timeline` + `duck_and_mix` + `procedural_score` + `omni_batch` | Offline deterministic self-tests 100% green; root context budget reduced under 80 lines with zero hardcoded host paths | **Keep (Baseline)** |
