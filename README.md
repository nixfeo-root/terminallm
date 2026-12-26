# TerminaLLM

An agent CLI for [Amazon Bedrock](https://aws.amazon.com/bedrock/). Run `terminallm` in a project folder and work with a model that can read, search and edit your files and run commands, with your approval.

The default model is `us.amazon.ergo-1.0`. Any Bedrock model that supports the Converse API works; file and shell tools need a model that supports tool use.

![Python](https://img.shields.io/badge/python-3.11+-blue)
![License](https://img.shields.io/badge/license-MIT-green)

> Status: alpha. Interfaces and file formats may still change.

A one-page overview of everything it does, and how far each part has been checked, is in [docs/FEATURES.md](docs/FEATURES.md).

## Install

The simplest way works on a machine with nothing installed, whatever Python it has (a Mac out of the box has Python 3.9, which is too old). [uv](https://docs.astral.sh/uv/) fetches a suitable Python by itself:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh     # installs uv; skip if you have it
uv tool install terminallm
```

On Windows, install uv with `powershell -c "irm https://astral.sh/uv/install.ps1 | iex"`, then run the same `uv tool install terminallm`.

Open a new terminal, then check:

```bash
terminallm --version
terminallm doctor       # tells you what is missing on the AWS side
```

If the command is not found, run `uv tool update-shell` and open a new terminal.

Something else goes wrong? [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) lists the messages you can meet, install and AWS side, with what to do for each.

Already have Python 3.11 or later? `pipx install terminallm` or `pip install terminallm` work too. If `pip` answers `Requires-Python >=3.11`, your Python is too old: use the uv way above.

You get the `terminallm` command and its short form `tllm`. To update later: `uv tool upgrade terminallm` (or `pipx upgrade terminallm`); `terminallm update` tells you whether there is anything newer. To run from the source code instead, see [CONTRIBUTING.md](CONTRIBUTING.md).

Developed on macOS; the test suite also runs on Linux and Windows. On Windows, shell commands go through `cmd.exe`, and interactive use has not been checked by hand yet.

## AWS access

TerminaLLM never asks for, reads or stores AWS keys. It uses the standard AWS credential chain, as the AWS CLI does:

- IAM Identity Center: `aws configure sso`, then `aws sso login`
- a named profile: `terminallm --profile my-profile` (or `AWS_PROFILE`)
- environment variables, or an IAM role
- a Bedrock API key in `AWS_BEARER_TOKEN_BEDROCK`

A profile is a name in the AWS files of your machine, not the name of an IAM user: `aws configure --profile work` makes one from access keys, `terminallm --profile work` uses it for one run, and `/setup` saves it (answer `-` there to go back to none). When the profile asked for does not exist, TerminaLLM lists the ones that do and gives the command that makes it. A profile made with `aws login` needs a recent AWS library and one more component of it: when the component is missing, TerminaLLM gives the command that adds it to your copy, for example `uv tool install terminallm --with "botocore[crt]"`. When a single sign-on session is missing or has run out, it gives the `aws sso login` command for the profile in use, or for the one it takes its credentials from.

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

Some refusals are not about your identity at all. When AWS answers `Error 002: Access to Bedrock models is not allowed for this account`, it refuses model calls for the whole account: changing the user, the key, the model or the region does not help. TerminaLLM says so; only AWS can lift it, and [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) says which case to open.

### In scripts

With `--print`, the answer goes to stdout and tool activity to stderr; the exit code is 0 when the answer is complete. Add `--json` to get one JSON object on stdout instead, written at the end:

```bash
terminallm -p "Which file defines the CLI arguments?" --json | jq -r .result
```

```json
{
  "ok": true,
  "result": "The arguments are defined in terminallm/cli.py.",
  "error": null,
  "model": "us.amazon.ergo-1.0",
  "stop_reason": "end_turn",
  "model_calls": 2,
  "usage": {"input_tokens": 3250, "output_tokens": 64, "cache_read_tokens": 0, "cache_write_tokens": 0},
  "cost_usd": null,
  "tools": [{"name": "search_files", "error": false}]
}
```

`ok` is false, with the reason in `error`, when the request failed or stopped at `max_turns`; the exit code is then 1. `cost_usd` is filled when you set a price for the model (see Costs). `tools` lists the tool calls in order; those of a sub-agent are not included.

### Checking your set-up

```bash
terminallm doctor
```

It checks, one line each: your settings file, hooks and MCP declarations, AWS credentials, that the model answers, that streaming works, that the model calls a tool when asked, and whether your identity may list models. Whatever is wrong comes with what to do about it. The model checks send three small requests (a few hundred tokens at most). The exit code is 1 when something essential fails, so it can be used in a script. `/doctor` does the same from inside a session.

### Staying up to date

```bash
terminallm update
```

It asks pypi.org for the latest version and compares it with yours. When a newer one exists, it gives the command for the way your copy was installed (uv, pipx or pip); it installs nothing itself. The request is made only when you type the command, never at start-up, and carries nothing about you or your project. The exit code is 1 when pypi.org could not be asked.

## Use

```bash
cd my-project
terminallm                                   # interactive session in this folder
terminallm --continue                        # pick up the last conversation in this folder
terminallm --resume                          # choose among the conversations saved for this folder
terminallm --model <model-id> --region eu-west-1
terminallm -p "Summarize what this repo does"          # one prompt, answer on stdout
terminallm -p "Fix the failing test" --yes             # also allow edits and commands
```

| Option | Effect |
|---|---|
| `-p, --print PROMPT` | Run one prompt non-interactively and exit. File changes and shell commands are refused unless `--yes` is given. |
| `-c, --continue` | Continue the last conversation held in this folder. |
| `--resume` | Show the conversations saved for this folder and ask which one to continue. |
| `--yes` | With `--print`: allow file changes and shell commands without asking. |
| `--json` | With `--print`: write one JSON object on stdout instead of text (below). |
| `--model`, `--profile`, `--region` | Override the saved setting for this run. |
| `--no-tools` | Plain chat, no file or shell tools. |
| `--plan` | Start in plan mode (see below). |

### Tools

| Tool | What it does | Approval |
|---|---|---|
| `read_file`, `list_dir`, `search_files` | Read, list and search inside the working directory | none |
| `edit_file`, `write_file` | Change or create files; a diff is shown first | asked |
| `run_shell` | Run a shell command in the working directory | asked, per command prefix |
| `web_fetch` | Read a public web page as text | asked, per site |
| `run_subagent` | Give a self-contained task to a separate conversation and get one report back | its own actions are asked as usual |
| `update_todos` | Keep a visible task list during multi-step work | none |
| `load_skill` | Read a skill's instructions | none |
| MCP tools | Whatever your MCP servers provide | asked, per tool |

File tools refuse any path outside the folder where `terminallm` was started. Searches skip `.git`, `node_modules`, virtual environments and, in a git repository, everything in `.gitignore`.

`run_shell` runs a real shell and is **not sandboxed**: an approved command can do anything your user can. Read commands before approving them, and be careful with `--yes`.

`web_fetch` only reaches public http(s) addresses: localhost, private networks and cloud metadata endpoints are refused, redirects included. What a page says is treated as information, not instructions, but no model is immune to a hostile page; approve sites you have a reason to trust.

### Approvals

Each approval prompt offers four answers:

| Answer | Effect |
|---|---|
| `y` | Allow this once |
| `n` | Refuse; the model is told and adapts |
| `a` | Always allow this kind of action until you quit |
| `p` | Always allow it in this project, in later sessions too |

An answer is one of those letters, then Enter. No approval question has an answer by default: Enter alone is not one, whatever is asked. The question then says `Enter alone is not an answer: type y, n, a or p.` (`type y or n.` where only those two are offered) and is asked again.

"This kind of action" is all file changes, one shell command prefix (`git status`, `pytest`), one website, or one MCP tool. Commands containing shell operators (`;`, `|`, `&&`, `$(...)`) are always asked individually. `/permissions` lists the rules, `/permissions clear` removes them.

In a terminal, what you typed before a question is printed never answers it: Enter typed while the model was working approves nothing. On macOS and Linux that text is kept for the input line, and the question says so (see [Typing while the model works](#typing-while-the-model-works)); on Windows, and in a terminal that says it is `dumb`, it is discarded. A key pressed once the question is there counts. When several questions follow one another, answer them one at a time. When the input is not a terminal (a pipe, `ssh` without `-t`), nothing is discarded: an empty line is not an answer there either, and when the input has ended the answer is no. A script that answers questions waits for `Allow?`, then writes one letter by itself: lines written earlier, in one go with a message, are mostly read by the input line as later messages; a line written in one go with an answer is read by the next question as its answer; and after an empty line the question is asked again and takes the line written next as its answer. With `-p` nothing is asked.

On macOS and Linux a paste does not answer a question either. A terminal holds only so much typed text (about 1,000 characters on macOS), so a long paste made while the model was working is still arriving when the question comes. When something was typed, TerminaLLM asks only once the keyboard has been quiet for a tenth of a second. And an answer counts only if no text and no other key follows it within a tenth of a second (Enter pressed again does not count): a line with something right behind it is a line of a paste, the question says so and is asked again. The text that came with it is kept for the input line too (discarded in a terminal that says it is `dumb`); a line that reads as an answer says nothing of its own and is dropped. This rests on timing: text that arrives in pieces about a tenth of a second apart or more, as over a slow connection, can still answer when a line that holds nothing but one of the letters arrives by itself. An empty line never answers.

Rules saved with `p` live in `~/.terminallm/permissions.json`, keyed by folder, never inside the project, so a repository you clone cannot grant itself anything. They also apply to `--print` runs in that folder.

### Undoing changes

`/undo` puts back every file the model changed in the last turn: edited files get their previous content, files it created are removed. Type it again to go one turn further back (up to 20 turns of the current session). A file that changed again since, by you or by a command, is left alone. Only the file tools are covered: what a shell command or an MCP tool did is not undone. The model is told about the undo with your next message in the conversation where it made the change.

### Plan mode

`/plan` (or `terminallm --plan`) lets the model read, search and run the commands you approve, but refuses every file change. It investigates and proposes a plan; `/plan off` lets it carry the plan out. The prompt shows `[plan]` while it is on.

### Sub-agents

For broad exploration ("find every place that calls this API"), the model can hand the task to a sub-agent: a separate conversation with the same tools and none of the history. Only its final report comes back, which keeps the main conversation small. Its tool calls are shown indented, and it needs your approval for the same things.

### MCP servers

[MCP](https://modelcontextprotocol.io) servers add tools: databases, issue trackers, browsers and so on. Declare yours in `~/.terminallm/mcp.json`:

```json
{
  "mcpServers": {
    "files":  { "command": "npx", "args": ["-y", "some-mcp-server"], "env": { "API_KEY": "${MY_API_KEY}" } },
    "remote": { "url": "https://example.com/mcp", "headers": { "Authorization": "Bearer ${MY_TOKEN}" } },
    "signin": { "url": "https://example.com/mcp", "auth": "oauth" }
  }
}
```

- `command` starts a local server (stdio); `url` connects to a remote one (Streamable HTTP), with optional static headers or an OAuth sign-in (below).
- `${NAME}` is replaced from your environment, so secrets stay out of the file.
- `/mcp` shows each server, its tools, or why it failed to start. A local server's error output goes to `~/.terminallm/logs/mcp-<name>.log`.
- A project can propose servers in `.mcp.json` at its root. Because that file can make your machine run any command, each server in it is shown to you and started only if you approve; if its command later changes, you are asked again. Ctrl+C at that question refuses the server it asks about, like `n`.

#### Signing in to a remote server (OAuth)

Add `"auth": "oauth"` to a remote server in your own `mcp.json` when it expects you to sign in instead of sending a fixed token.

- At the first interactive start, TerminaLLM shows an address, opens it in your browser if it can, and waits up to five minutes for you to sign in there. The browser comes back to a local address (`127.0.0.1`) that only listens during that wait. Ctrl+C skips that server.
- The tokens are kept in `~/.terminallm/mcp-tokens.json`, readable by you only (on macOS and Linux; on Windows the file relies on your user folder's protection). They are never shown or logged, and are sent only to the server address they were issued for. Later starts reuse them and renew them without asking.
- `terminallm --print` never opens a sign-in: it uses the tokens already there, and otherwise reports the server as not started. Sign in once interactively first.
- `/mcp logout <name>` forgets a server's tokens.
- Only your own `mcp.json` can ask for a sign-in. A server with `"auth": "oauth"` in a project's `.mcp.json` is ignored.

This has been checked against a test server only, not yet against a public service; reports are welcome.

### Hooks

A hook is a command of yours that runs before or after tool calls: a guard that refuses some commands whatever the model or the approval mode says, a linter after each edit, a log of what was done. Declare them in `~/.terminallm/hooks.json`:

```json
{
  "before_tool": [
    { "tools": ["run_shell"], "command": "python3 /path/to/guard.py" }
  ],
  "after_tool": [
    { "tools": ["edit_file", "write_file"], "command": "ruff check .", "timeout": 60 }
  ]
}
```

- `tools` is a tool name or a list of names; `*` is a wildcard (`mcp__*` for every MCP tool). Without it the hook runs for every tool. `timeout` is in seconds (default 30, at most 600).
- The command runs through the shell, in the working directory. It receives the call as JSON on standard input: `event`, `tool`, `input`, `workdir`, plus `result` and `is_error` after the call. `TERMINALLM_HOOK_EVENT` and `TERMINALLM_TOOL` are set in its environment.
- A `before_tool` hook that exits with 0 lets the call go on. Any other exit code, a timeout or a command that cannot start **blocks the call**: the tool does not run, you are not asked to approve it, and the model is told why with whatever the hook printed. This also holds with `--yes` and for sub-agents.
- An `after_tool` hook cannot undo the call. When it exits with 0 its output is dropped; otherwise its output is added to what the model reads, which is how a linter's findings reach it.
- Hooks are read once at start-up; `/hooks` lists them. If `hooks.json` is there but wrong, TerminaLLM refuses to start: a guard is never skipped silently.
- Only your own file counts. A project cannot bring hooks, and a `hooks.json` inside one is ignored.

A guard that refuses `rm -rf` and `git push`:

```python
import json, sys

command = json.load(sys.stdin)["input"].get("command", "")
for banned in ("rm -rf", "git push"):
    if banned in command:
        print(f"'{banned}' is not allowed here.")
        sys.exit(1)
```

### Status line

Under the prompt, one line shows where you are: the model, the size of the conversation and how close it is to automatic compaction, the estimated cost of the session when you set prices, and `plan mode` or `tools off` when they apply. It is there while you type and is updated after each answer. Right after `--continue` or `/resume` it says `conversation continued` with the number of messages: the size is known once the model has answered.

### Writing a message

- `@path/to/file` attaches that file to your message. Tab completes paths.
- `@screenshot.png` attaches an image (png, jpeg, gif, webp, up to 3.75 MB) for models that accept images. The default model does not.
- Tab also completes slash commands and skill names.
- Alt+Enter (or Esc, then Enter) starts a new line; pasted text keeps its line breaks.
- Ctrl+C interrupts a response without leaving the session.

### Typing while the model works

You can type your next message while the model works. Nothing reads the keyboard during that time: the terminal keeps what you type, and TerminaLLM takes it out when a question comes and when the answer ends.

- One line of plain text ended with Enter is sent when the answer ends, under a line that says so: `Typed ahead, sent now:`.
- Anything else waits in the input line until you press Enter, and Ctrl+C drops it. A line above it says why: several lines or a paste (they make one message), a slash command (it is not run by itself), what you typed before or at a question, a line that was very long or had keys that are not text (arrow keys, Esc, Ctrl keys: their effect is not replayed), and whatever you typed during an answer that did not end normally: it failed, was cut off, said nothing, was withheld or stopped at the step limit. A line you had not ended is simply there, as you typed it, for you to go on with.
- What you typed after a slash command waits for the input line that follows it: Enter runs the command, then that text is there. Ctrl+C at the command drops both. A line you were still typing behind the command is shown with it, for you to go on with: Enter still runs the command alone, and that line comes next.
- What you typed before an approval question is not its answer: the question says it is kept, and it is in the input line when the turn ends. One of the question's own answers typed too early (a lone `y` or `n`, and `a` or `p` where the question offers them) is discarded, and the question says so.
- While the model works the terminal itself prints your keys where the cursor is: they show up in the answer being drawn, and Enter can leave a stray line on screen. None of that reaches the model.
- Ctrl+C during an answer also drops what you typed during it: the terminal throws away what it was holding. What a question said it kept is still in the input line.

TerminaLLM takes what was typed once the keyboard has been quiet for a tenth of a second. Text that arrives more slowly than that, as a paste over a slow connection can, is taken in pieces, and a piece that is one whole line is sent like a line you typed. Of a very long text, more than a megabyte, only the start is kept, and the line above the input line says so.

None of this applies on Windows, when the input is not a terminal, or in a terminal that says it is `dumb` or `unknown` (the console of some editors), where the input line cannot be shown with a text already in it: what you type is read by the input line as before, each line a message. On Windows and in a dumb terminal what you typed before a question is discarded; an input that is not a terminal is read as it is written.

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

The conversation is summarised automatically when it grows past `compact_threshold` tokens (default 100,000; set it below your model's context window, or to 0 to disable). This is checked before each of your messages and between the steps of a long task, which then goes on from the summary. The summary calls are counted in `/usage`. `/compact` does it on demand, and `/compact <focus>` tells the summary what to keep in detail.

### Coming back to a conversation

The ten most recent conversations of a folder are kept. `terminallm --continue` goes on with the last one. `terminallm --resume` lists them, with when each was last used and how it started, and asks which one to continue. Inside a session, `/resume` does the same and `/resume <number>` chooses at once; the conversation you leave stays saved. The conversation you choose becomes the last one, the one `--continue` goes on with. `/clear` removes the saved copy of the conversation in progress, and `/resume clear` forgets the others.

If the same conversation is open in two terminals, or continued in the meantime by a `terminallm --continue -p` run, the first to save it goes on in place: the first to get an answer, or a terminal that chooses it in the list of `/resume` when it is not the most recent one. The other is told the next time it saves (at its own next answer), and goes on from there as a conversation of its own, so that neither replaces the other. (Two answers saved in the very same instant are the exception: the later one can replace the earlier.) `/clear` in one terminal does not remove what the other saved in the meantime. In the list of `/resume`, a conversation that another session went on with is marked as such and can be chosen like the others.

### Keeping a conversation

`/export` writes the conversation to a Markdown file in the working directory: your messages, the model's answers, the tools it called and the first 2,000 characters of what each one returned. The file is named `terminallm-conversation-<date>-<time>.md`, or what you ask for (`/export notes/review.md`; a folder works too, and `.md` is added to a name that has no extension). An existing file is never replaced, and nothing is written outside the working directory. The file holds what the model read and ran, so look it over before you share or commit it.

### Commands

| Command | Description |
|---|---|
| `/help` | List commands |
| `/skill`, `/skill <name>`, `/skill off` | List skills, pin one for the session, unpin |
| `/compact [focus]` | Replace the conversation with a summary |
| `/export [file]` | Write the conversation to a Markdown file in the working directory |
| `/resume [number]`, `/resume clear` | Continue another saved conversation of this folder; forget the others |
| `/models [filter]` | List models and inference profiles in the region |
| `/skill custom <prompt>` | One-off custom skill |
| `/system <prompt>`, `/system off` | Session system prompt |
| `/tools on\|off` | Enable or disable tools |
| `/file <path>` | Send a file's content to the model |
| `/paste` | Multi-line input (finish with `@@`) |
| `/memory`, `/memory clear [all]` | Show or clear project memory |
| `/history` | Recent sessions in this project |
| `/usage` | Token usage for the session, and its estimated cost when you set prices |
| `/config`, `/setup` | Show settings; set AWS profile, region and model |
| `/model <id>`, `/tokens <n>` | Change model or max output tokens |
| `/plan`, `/plan off` | Plan mode on or off |
| `/todos` | Show the model's task list |
| `/undo` | Put back the files changed in the last turn |
| `/permissions`, `/permissions clear` | Show or remove "always allow" rules |
| `/mcp`, `/mcp logout <name>` | Show MCP servers and their tools; forget an OAuth sign-in |
| `/hooks` | Show your hooks |
| `/doctor` | Check AWS access, the model and your settings |
| `/clear` | Clear screen and conversation |
| `/exit` | Quit (also Ctrl+D). Ctrl+C interrupts a response. |

## Memory and privacy

- Within a session, the full conversation including tool calls and results stays in context.
- When a session ends, the model writes a short summary. Summaries are kept **per working directory** and added to the system prompt of later sessions in the same folder.
- For `--continue` and `/resume`, the ten most recent conversations of each working directory are kept in full, **including tool results** (file contents, command output), in `~/.terminallm/memory/resume/`, each in a file readable by you only (on macOS and Linux; on Windows the files rely on your user folder's protection). The one in progress is replaced at each turn and removed by `/clear`; `/resume clear` removes the others.
- OAuth tokens of remote MCP servers you signed in to are in `~/.terminallm/mcp-tokens.json`, owner-only; `/mcp logout <name>` removes them.
- Everything is stored locally in `~/.terminallm/` (override with `TERMINALLM_HOME`). Session history keeps the text of the conversation, not tool results. Conversation content is sent to Amazon Bedrock in your AWS account, and nowhere else.
- Turn all of this off with `"memory_enabled": false` in `~/.terminallm/config.json`. No summary, session or conversation is saved from then on; what was saved before stays until you remove it, and `/resume clear` and `/memory clear` still work.
- What you type at the prompt is kept in `~/.terminallm/input_history`, for the up-arrow key and the suggestions, in a file readable by you only (on macOS and Linux; on Windows it relies on your user folder's protection). A file left there by an older version is made so when a session starts. With `"memory_enabled": false` nothing is added to that file and it is not read: the up-arrow key then only brings back the lines of the session. Delete the file to forget what it holds.
- `terminallm update` asks pypi.org for the latest version number, only when you type it; the request carries nothing about you, your project or your conversations.
- `/export` is apart from all of this: it writes a file only when you ask, in the working directory, with ordinary file permissions. The file contains tool results, shortened.

## Settings

`~/.terminallm/config.json`, also shown by `/config`:

| Key | Default | Meaning |
|---|---|---|
| `model_id`, `region`, `profile` | `us.amazon.ergo-1.0`, `us-east-1`, none | Model and AWS access (`/setup`) |
| `max_tokens` | 4096 | Max output tokens per model call |
| `max_turns` | 50 | Model calls allowed per message |
| `shell_timeout` | 120 | Default timeout for `run_shell`, seconds |
| `compact_threshold` | 100000 | Context size that triggers auto-compaction; 0 = never |
| `prompt_caching` | false | Add explicit cache points (after the system prompt and after the tool list), for models that support them; checked with Amazon Nova. A model that only takes the first one keeps it. A model that refuses them gets the request again without them, and the option is turned off for the session with a warning. Some models cache automatically without it |
| `tools_enabled`, `memory_enabled`, `streaming` | true | Feature switches |
| `prices` | none | Your prices per model, to see costs (below) |

### Costs

TerminaLLM carries no price list: Bedrock prices change and differ by region and by contract. Write the ones that apply to you in `config.json`, in US dollars per million tokens, under the model ID you use:

```json
"prices": {
  "us.amazon.ergo-1.0": { "input": 3.00, "output": 15.00, "cache_read": 0.30, "cache_write": 3.75 }
}
```

The figures above are placeholders, not real prices. `input` and `output` are required; without `cache_read` or `cache_write`, cached tokens count at the input price, which can only overestimate. Restart after editing the file.

With a price set, the line after each answer ends with `about $0.04`, and `/usage` gives the estimate for the session, following the model used for each call. Without one, only tokens are shown: a cost is never guessed. It is an estimate: the summary written when you quit is not counted, and your AWS bill is the reference.

## Project layout

```
terminallm/
├── cli.py       # arguments, REPL, slash commands
├── agent.py     # agent loop: model call, tools, repeat
├── bedrock.py   # Bedrock Converse client (streaming, tool use)
├── tools.py     # file, shell, web, task-list and sub-agent tools; permissions
├── web.py       # safe page fetching for web_fetch
├── mcp_client.py  # MCP servers: configuration, connection, tool calls
├── mcp_oauth.py   # OAuth sign-in for remote MCP servers, token file
├── doctor.py    # terminallm doctor: set-up checks
├── update.py    # terminallm update: is there a newer version on PyPI
├── pricing.py   # cost estimates from your own prices
├── hooks.py     # your hooks: commands run before and after tool calls
├── memory.py    # per-project sessions, summaries and saved conversations
├── export.py    # /export: the conversation as a Markdown file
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
