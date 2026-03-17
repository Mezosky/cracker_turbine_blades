---
name: python-docs-and-typing
description: Use when creating or editing Python files in this repository. Ensure modules and functions are documented, function signatures have explicit type hints, and Ruff formatting plus linting are run before finishing.
---

# Python Docs And Typing

Use this skill whenever you touch Python code in `scripts/` or `src/`.

Required standards:

- Add a short module docstring for new Python modules.
- Add concise function docstrings that explain purpose and behavior.
- Add explicit parameter and return type hints for top-level functions and new helpers.
- Keep `Any` limited to library boundaries where strict typing is impractical.
- Prefer readable signatures and wrapped help strings over long one-line definitions.

Validation commands:

```bash
.venv/bin/ruff format scripts src
.venv/bin/ruff check scripts src --fix
python -m py_compile scripts/*.py src/*.py
```

When the change affects only one or two files, targeted Ruff commands are acceptable, but repo-wide checks are the default.
