# Contributing to TerminaLLM

Thanks for your interest.

## Development setup

```bash
git clone https://github.com/nixfeo-root/terminallm
cd terminallm
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Before opening a pull request

```bash
ruff check .
pytest
```

The test suite uses a fake Bedrock client: it needs no AWS account and makes no network call. New behaviour should come with a test; see `tests/conftest.py` for the fake client and `tests/test_agent.py` for examples.

## Adding a built-in skill

Create `terminallm/builtin_skills/<name>/SKILL.md`:

```markdown
---
name: my-skill
description: When to use it, in one line
icon: 🎯
---

Instructions for the model...
```

Names are lowercase letters, digits, `-` and `_`. The description is what the model sees when deciding whether to load the skill, so make it say when the skill applies.

## Adding a tool

In `terminallm/tools.py`: add a spec to `TOOL_SPECS`, a method on `ToolBox`, and register it in `ToolBox.__init__`. Rules:

- resolve every path with `ToolBox.safe_path`;
- anything that changes files or runs code must go through `Permissions.approve`;
- raise `ToolError` for failures the model should see.

## Conventions

- Python 3.11+, type hints
- English for code, UI text and documentation
- No new dependency without discussion
- Credentials never appear in code, logs, config or tests; the tool must not read or write AWS credential files (it shows the names of the profiles, which it asks of the AWS library)
- Keep the Bedrock code model-agnostic (Converse API)
- One bug fix per pull request; open an issue first for a feature

## Reporting a bug

Open an issue with:

1. What you ran and what you expected
2. The full error message (remove account IDs and anything sensitive)
3. OS, Python version (`python3 --version`), `terminallm --version`, model ID and region

## Discuss first

- Architecture changes
- New dependencies
- Changes to the memory or config file formats
