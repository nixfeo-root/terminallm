# TerminaLLM

An agent CLI for [Amazon Bedrock](https://aws.amazon.com/bedrock/). Run `terminallm` in a project folder and work with a model that can read, search and edit your files and run commands, with your approval.

The default model is `us.amazon.ergo-1.0`. Any Bedrock model that supports the Converse API works; file and shell tools need a model that supports tool use.

![Python](https://img.shields.io/badge/python-3.11+-blue)
![License](https://img.shields.io/badge/license-MIT-green)

> Status: alpha. Interfaces and file formats may still change.

## Install

Requires Python 3.11+.

```bash
git clone https://github.com/nixfeo-root/terminalllm
cd terminalllm
pipx install .          # or: pip install .
```

This installs the `terminallm` command and its short form `tllm`.

```bash
terminallm --version
```

## AWS access

TerminaLLM never asks for, reads or stores AWS keys. It uses the standard AWS credential chain, so whatever already works with the AWS CLI works here:

- IAM Identity Center: `aws configure sso`, then `aws sso login`
- a named profile: `terminallm --profile my-profile` (or `AWS_PROFILE`)
- environment variables, or an IAM role
- a Bedrock API key in `AWS_BEARER_TOKEN_BEDROCK`

Your identity needs permission to invoke the model, and model access must be enabled in the account and region:

```json
{
  "Effect": "Allow",
  "Action": ["bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream"],
  "Resource": [
    "arn:aws:bedrock:*::foundation-model/*",
    "arn:aws:bedrock:*:*:inference-profile/*"
  ]
}
```

Narrow `Resource` to the models you use. `/models` additionally needs `bedrock:ListFoundationModels` and `bedrock:ListInferenceProfiles`; everything else works without them.

## Use

```bash
cd my-project
terminallm                                   # interactive session in this folder
terminallm --continue                        # pick up the last conversation in this folder
terminallm --model <model-id> --region eu-west-1
terminallm -p "Summarize what this repo does"          # one prompt, answer on stdout
terminallm -p "Fix the failing test" --yes             # also allow edits and commands
```

| Option | Effect |
|---|---|
| `-p, --print PROMPT` | Run one prompt non-interactively and exit. File changes and shell commands are refused unless `--yes` is given. |
| `-c, --continue` | Continue the last conversation held in this folder. |
| `--yes` | With `--print`: allow file changes and shell commands without asking. |
| `--model`, `--profile`, `--region` | Override the saved setting for this run. |
| `--no-tools` | Plain chat, no file or shell tools. |

### Tools

| Tool | What it does | Approval |
|---|---|---|
| `read_file`, `list_dir`, `search_files` | Read, list and search inside the working directory | none |
| `edit_file`, `write_file` | Change or create files; a diff is shown first | yes / no / always for this session |
| `run_shell` | Run a shell command in the working directory | yes / no / always for this command prefix |

File tools refuse any path outside the folder where `terminallm` was started. Searches skip `.git`, `node_modules`, virtual environments and, in a git repository, everything in `.gitignore`.

`run_shell` runs a real shell and is **not sandboxed**: an approved command can do anything your user can. Read commands before approving them, and be careful with `--yes`.

### Writing a message

- `@path/to/file` attaches that file to your message. Tab completes paths.
- Tab also completes slash commands and skill names.
- Alt+Enter (or Esc, then Enter) starts a new line; pasted text keeps its line breaks.
- Ctrl+C interrupts a response without leaving the session.

### Your own commands

A command is a prompt you reuse. Save it as `.terminallm/commands/<name>.md` in a project, or `~/.terminallm/commands/<name>.md` for all projects, and run it with `/<name>`:

```markdown
---
description: Prepare a release
---
Run the tests. If they pass, write release notes for version $ARGUMENTS from the git log.
```

`/release 1.4.0` sends that text with `$ARGUMENTS` replaced by `1.4.0`.

### Skills

A skill is a folder with a `SKILL.md` file: a short description, then instructions.

```markdown
---
name: changelog
description: Write a changelog entry for this project
---

Entries go in CHANGELOG.md, newest first, one line each: `<date> - <summary>`.
```

| Where | Scope |
|---|---|
| `.terminallm/skills/<name>/SKILL.md` in a project | that project (commit it to share with your team) |
| `~/.terminallm/skills/<name>/SKILL.md` | all your projects |
| built in | `code`, `review`, `explain`, `shell`, `architect`, `debug` |

A project skill overrides a user skill of the same name, which overrides a built-in one. Only names and descriptions are sent with every request; the model loads a skill's instructions when a task matches its description, so write the description as "when to use this". `/skill <name>` pins a skill for the whole session.

### Project instructions

Put standing instructions for a project in `TERMINALLM.md` at its root (`AGENTS.md` is used if there is no `TERMINALLM.md`): conventions, commands to run tests, things never to touch. Your own instructions for every project go in `~/.terminallm/TERMINALLM.md`. Both are sent with every request.

Skills and instruction files are instructions to the model. In a repository you did not write, read `TERMINALLM.md`, `AGENTS.md` and `.terminallm/skills/` before starting `terminallm` there.

### Long conversations

The conversation is summarised automatically when it grows past `compact_threshold` tokens (default 100,000; set it below your model's context window, or to 0 to disable). `/compact` does it on demand, and `/compact <focus>` tells the summary what to keep in detail.

### Commands

| Command | Description |
|---|---|
| `/help` | List commands |
| `/skill`, `/skill <name>`, `/skill off` | List skills, pin one for the session, unpin |
| `/compact [focus]` | Replace the conversation with a summary |
| `/models [filter]` | List models and inference profiles in the region |
| `/skill custom <prompt>` | One-off custom skill |
| `/system <prompt>`, `/system off` | Session system prompt |
| `/tools on\|off` | Enable or disable tools |
| `/file <path>` | Send a file's content to the model |
| `/paste` | Multi-line input (finish with `@@`) |
| `/memory`, `/memory clear [all]` | Show or clear project memory |
| `/history` | Recent sessions in this project |
| `/usage` | Token usage for the session |
| `/config`, `/setup` | Show settings; set AWS profile, region and model |
| `/model <id>`, `/tokens <n>` | Change model or max output tokens |
| `/clear` | Clear screen and conversation |
| `/exit` | Quit (also Ctrl+D). Ctrl+C interrupts a response. |

## Memory and privacy

- Within a session, the full conversation including tool calls and results stays in context.
- When a session ends, the model writes a short summary. Summaries are kept **per working directory** and added to the system prompt of later sessions in the same folder.
- For `terminallm --continue`, the last conversation of each working directory is kept in full, **including tool results** (file contents, command output), in `~/.terminallm/memory/resume/` with owner-only permissions. It is replaced at each turn and deleted by `/clear`.
- Everything is stored locally in `~/.terminallm/` (override with `TERMINALLM_HOME`). Session history keeps the text of the conversation, not tool results. Conversation content is sent to Amazon Bedrock in your AWS account, and nowhere else.
- Turn all of this off with `"memory_enabled": false` in `~/.terminallm/config.json`.

## Settings

`~/.terminallm/config.json`, also shown by `/config`:

| Key | Default | Meaning |
|---|---|---|
| `model_id`, `region`, `profile` | `us.amazon.ergo-1.0`, `us-east-1`, none | Model and AWS access (`/setup`) |
| `max_tokens` | 4096 | Max output tokens per model call |
| `max_turns` | 50 | Model calls allowed per message |
| `shell_timeout` | 120 | Default timeout for `run_shell`, seconds |
| `compact_threshold` | 100000 | Context size that triggers auto-compaction; 0 = never |
| `prompt_caching` | false | Add explicit cache points; enable only for models that support them. Some models cache automatically without it |
| `tools_enabled`, `memory_enabled`, `streaming` | true | Feature switches |

## Project layout

```
terminallm/
├── cli.py       # arguments, REPL, slash commands
├── agent.py     # agent loop: model call, tools, repeat
├── bedrock.py   # Bedrock Converse client (streaming, tool use)
├── tools.py     # file and shell tools, permissions
├── memory.py    # per-project sessions and summaries
├── skills.py    # SKILL.md discovery, project instructions, system prompt
├── builtin_skills/<name>/SKILL.md
├── config.py    # ~/.terminallm/config.json
└── ui.py        # terminal rendering (Rich, prompt_toolkit)
tests/           # pytest suite, no network access needed
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[MIT](LICENSE)
