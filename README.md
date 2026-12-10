# ErgoTerminal

An agent CLI for [Amazon Bedrock](https://aws.amazon.com/bedrock/). Run `ergo` in a project folder and work with a model that can read, search and edit your files and run commands, with your approval.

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

## AWS access

ErgoTerminal never asks for, reads or stores AWS keys. It uses the standard AWS credential chain, so whatever already works with the AWS CLI works here:

- IAM Identity Center: `aws configure sso`, then `aws sso login`
- a named profile: `ergo --profile my-profile` (or `AWS_PROFILE`)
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

Narrow `Resource` to the models you use.

## Use

```bash
cd my-project
ergo                                   # interactive session in this folder
ergo --model <model-id> --region eu-west-1
ergo -p "Summarize what this repo does"          # one prompt, answer on stdout
ergo -p "Fix the failing test" --yes             # also allow edits and commands
```

| Option | Effect |
|---|---|
| `-p, --print PROMPT` | Run one prompt non-interactively and exit. File changes and shell commands are refused unless `--yes` is given. |
| `--yes` | With `--print`: allow file changes and shell commands without asking. |
| `--model`, `--profile`, `--region` | Override the saved setting for this run. |
| `--no-tools` | Plain chat, no file or shell tools. |

### Tools

| Tool | What it does | Approval |
|---|---|---|
| `read_file`, `list_dir`, `search_files` | Read, list and search inside the working directory | none |
| `edit_file`, `write_file` | Change or create files; a diff is shown first | yes / no / always for this session |
| `run_shell` | Run a shell command in the working directory | yes / no / always for this command prefix |

File tools refuse any path outside the folder where `ergo` was started. Searches skip `.git`, `node_modules`, virtual environments and, in a git repository, everything in `.gitignore`.

`run_shell` runs a real shell and is **not sandboxed**: an approved command can do anything your user can. Read commands before approving them, and be careful with `--yes`.

### Commands

| Command | Description |
|---|---|
| `/help` | List commands |
| `/skill`, `/skill <name>`, `/skill off` | List, activate or deactivate a skill (`code`, `review`, `explain`, `shell`, `architect`, `debug`) |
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
- Everything is stored locally in `~/.ergoterminal/` (override with `ERGOTERMINAL_HOME`). Saved sessions keep the text of the conversation, not tool results. Conversation content is sent to Amazon Bedrock in your AWS account, and nowhere else.
- Turn memory off with `"memory_enabled": false` in `~/.ergoterminal/config.json`.

## Project layout

```
ergoterminal/
├── cli.py       # arguments, REPL, slash commands
├── agent.py     # agent loop: model call, tools, repeat
├── bedrock.py   # Bedrock Converse client (streaming, tool use)
├── tools.py     # file and shell tools, permissions
├── memory.py    # per-project sessions and summaries
├── skills.py    # built-in skills, system prompt assembly
├── config.py    # ~/.ergoterminal/config.json
└── ui.py        # terminal rendering (Rich, prompt_toolkit)
tests/           # pytest suite, no network access needed
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[MIT](LICENSE)
