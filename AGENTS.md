# AGENTS.md

## Project Rules

- Always prefer small, incremental, verifiable changes.
- Before changing code, inspect repository structure and existing files.
- Keep scripts simple and reproducible.
- Default training recommendation is `yolo26s.pt` unless explicitly changed.
- Never hardcode absolute local paths.
- Expect dataset paths to come from `configs/data.yaml` or CLI args.
- Use Python entry scripts that are readable and easy to edit.
- For Python changes, add concise docstrings and explicit type hints for functions.
- Run `ruff format` and `ruff check --fix` after Python edits.
- Log all key settings before training.
- Save outputs under `runs/train` or configurable output dirs.
- Validate after training and summarize main metrics.
- If something is missing, implement the safest sensible default and document it.

## Working Approach

- Reuse `src/utils.py` helpers instead of duplicating path/config logic.
- Keep CLI flags explicit and discoverable with `--help`.
- Prefer deterministic commands with config files + explicit overrides.
- Treat `configs/data.yaml` and `configs/train.yaml` as the default source of truth.

## Baseline Defaults

- Task: object detection
- Initial class: `cracker`
- Baseline model: `yolo26s.pt`
- Image size: `640`
- Transfer learning: enabled (`pretrained: true`)
