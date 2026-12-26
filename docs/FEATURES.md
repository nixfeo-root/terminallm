# TerminaLLM: what it does

A feature reference for people who present TerminaLLM: site, launch material, demos, answers to prospects. It describes version **0.19.1** (26 December 2026). The README is the user manual; this document says what exists, what it is good for, and how far each claim has been checked.

## In one paragraph

TerminaLLM is a command-line agent for Amazon Bedrock. A developer starts `terminallm` (or `tllm`) in a project folder and works with a model that can read, search and edit the files there, run commands, read web pages and use external tools, asking for approval before anything that changes something. It runs on the developer's machine, with their own AWS account: conversations go to Amazon Bedrock in that account and nowhere else.

## Facts to get right

| Topic | The fact |
|---|---|
| Status | Alpha. Interfaces and file formats may still change. |
| Licence | MIT, copyright Nixfeo. |
| Language and requirements | Python 3.11 or later. |
| Installation | From PyPI since version 0.13.0. The way to show first is `uv tool install terminallm`: it works on a machine without a recent Python (a Mac out of the box has Python 3.9, too old). `pipx install terminallm` and `pip install terminallm` need Python 3.11 or later already there. |
| Source code | Public on GitHub: `nixfeo-root/terminallm`. |
| Platforms | Developed and used on macOS. The automated tests also pass on Linux and Windows. Interactive use on Windows has not been tried by hand. |
| Models | Built on Bedrock's Converse API, so it is not tied to one model. Default: `us.amazon.ergo-1.0`. A small agent task (read a file, write a file, run a command) has been run for real on 13 models from 9 providers; see the table of checked models below. File and shell work needs a model that supports tool use. |
| AWS access | Uses the standard AWS credential chain (SSO, profiles, environment variables, roles, Bedrock API key). TerminaLLM never asks for, reads or stores AWS keys. A profile made with `aws login` needs a recent AWS library and one more component of it: when the component is missing, TerminaLLM names it and gives the command that adds it. |
| Where data goes | To Amazon Bedrock in the user's own AWS account. Settings, memory and history are files on the user's machine, under `~/.terminallm`. No TerminaLLM server, no telemetry. |

## What it can do

### Work in a project

| Capability | What the user gets |
|---|---|
| Read, list and search files | The model explores the project by itself. Searches skip `.git`, `node_modules`, virtual environments and whatever `.gitignore` excludes. |
| Edit and create files | Every change is shown as a diff first and needs approval. |
| Run shell commands | Tests, builds, git: each command is shown and approved before it runs. |
| Read web pages | Public pages only, approved per site. Local and private network addresses are refused. |
| Task list | For work with several steps, the model keeps a visible list of what is done and what is left. |
| Sub-agents | A broad search ("find every place that calls this API") can be handed to a separate conversation that returns one report, which keeps the main conversation small. |
| Attach files and images | `@path` in a message attaches a file; images work with models that accept them (the default model does not). |

File tools cannot leave the folder where TerminaLLM was started.

### Stay in control

| Capability | What the user gets |
|---|---|
| Approvals | Four answers to each request: yes once, no, always for this session, always for this project. Rules are listed and removed with `/permissions`. The answer is a letter that has to be typed: no approval question has an answer by default, and Enter alone approves nothing and refuses nothing (0.19.0). In a terminal, what was typed before an approval question is printed never answers it: Enter typed while the model was working approves nothing. On macOS and Linux that text is kept for the input line (not in a terminal that says it is `dumb`). On macOS and Linux a line of a paste does not answer it either: the question is asked once the keyboard is quiet, and a line with more text right behind it is not an answer (the limit is under "What not to claim"). |
| Plan mode | `/plan`: the model investigates and proposes a plan, and cannot change any file until the user turns plan mode off. |
| Undo | `/undo` puts back the files the model changed in the last turn, and again to go further back (20 turns of the session). |
| Hooks | The user's own commands run before or after tool calls: a guard that refuses `rm -rf` or `git push` whatever the model says, a linter after each edit, a log. A guard that fails blocks the call; it is never skipped silently. |
| A project cannot grant itself rights | Saved approvals and hooks live in the user's own folder, never in the repository. A cloned repository cannot pre-approve commands, bring hooks, or ask for a sign-in. Servers it proposes are shown and need approval. |

### Extend it

| Capability | What the user gets |
|---|---|
| MCP servers | Tools from the Model Context Protocol ecosystem (databases, issue trackers, browsers and so on), local or remote. |
| OAuth sign-in for remote MCP servers | Sign in once in the browser; tokens are kept in an owner-only file, renewed without asking, removed with `/mcp logout`. |
| Skills | A folder with a `SKILL.md`: instructions the model loads when a task matches. Six are built in (`code`, `review`, `explain`, `shell`, `architect`, `debug`); teams add theirs per project, users per machine. |
| Custom commands | A reusable prompt saved as a file becomes `/<name>`, with arguments. |
| Project instructions | `TERMINALLM.md` (or `AGENTS.md`) at the root of a project: conventions and rules sent with every request. |

### Long sessions and memory

| Capability | What the user gets |
|---|---|
| Automatic compaction | A conversation that grows too large is summarised automatically, including in the middle of a long task, which then continues. |
| Continue later | `terminallm --continue` picks up the last conversation held in the folder. `terminallm --resume`, or `/resume` inside a session, lists the ten most recent conversations of the folder and continues the one chosen. |
| Export | `/export` writes the conversation to a Markdown file in the project folder: the messages, the answers, the tools called and a shortened view of what they returned. It never replaces a file. |
| Project memory | A short summary of each session is kept per folder and given to later sessions there. It can be shown, cleared, or turned off entirely. What is typed at the prompt is kept for the up-arrow key in a file readable by its owner only (macOS and Linux), and is neither kept nor read when memory is turned off (0.19.1). |

### Tuned for heavy use

People who run long tasks can change the limits. All of it is in one settings file, `~/.terminallm/config.json`, read at start-up.

| Setting | Default | What it does | For long, heavy sessions |
|---|---|---|---|
| `max_turns` | 50 | Model calls allowed for one message. When it is reached the work stops with a message, and the next message lets it continue. | 100 to 150 for large tasks |
| `compact_threshold` | 100000 | Conversation size, in tokens, that triggers the automatic summary. 0 turns it off. | Lower (60000 for example): each call is cheaper and faster, but details are forgotten sooner. Keep it below the model's context window. |
| `max_tokens` | 4096 | Longest answer the model may give in one call. | 8192 when the model writes large files in one go and gets cut off |
| `shell_timeout` | 120 | Longest a shell command may run, in seconds. | 300 to 600 for long builds and test suites |

An example:

```json
{
  "max_turns": 120,
  "compact_threshold": 80000,
  "max_tokens": 8192,
  "shell_timeout": 300
}
```

Three habits go with these settings:

- **Watch the cost.** With the user's prices in `prices`, the status line shows the estimated cost of the session as it grows.
- **Fewer questions.** Answering "always" to an approval (for the session, or for the project) stops the same kind of action from being asked again.
- **Split the work.** `/clear` between unrelated tasks, or `/compact <what to keep>` when changing subject: a short conversation costs less and the model loses its way less often.

The suggested values are starting points, not measured optima. A higher `max_turns` lets the model work longer, and spend more, before the user steps in; Ctrl+C interrupts it at any time and the conversation stays usable.

### Know what it costs and where you are

| Capability | What the user gets |
|---|---|
| Token usage | Shown after each answer and for the session with `/usage`. |
| Cost estimate | With the user's own prices per model in the settings, each answer and `/usage` show an estimate in US dollars. TerminaLLM ships no price list and never guesses a cost. |
| Status line | Under the prompt: model, conversation size, estimated session cost, plan mode. |
| Typing ahead | The next message can be typed while the model works: one line is sent when the answer ends, under a line that says so. Anything else typed then waits in the input line for Enter, with a line saying why: several lines or a paste (one message), a slash command, what was typed before an approval question, what was typed during an answer that failed or was cut short. A line not ended yet simply goes on there. macOS and Linux, in a terminal that does not say it is `dumb`. |

### Get started and automate

| Capability | What the user gets |
|---|---|
| `terminallm doctor` | Eight checks (settings, hooks, MCP declarations, AWS credentials, model answer, streaming, a real tool call, model listing), each with what to do when it fails. |
| `terminallm update` | Says whether a newer version is on PyPI and gives the command for the way the copy was installed (uv, pipx or pip). It installs nothing, and asks pypi.org only when the command is typed. |
| Clear Bedrock errors | Access denied, unknown model, throttling, expired credentials: each is translated into a sentence that says what to do. A profile that does not exist comes with the profiles that do and the command that makes one. A refusal of the whole AWS account (`Error 002`) is said to be one, with the case to open with AWS Support; the other answers AWS gives for a restriction on an account say that it is not about the identity, and to try another model before writing to AWS. A single sign-on profile whose session is missing or has run out comes with the command that signs in. |
| Switch model | `/model <id>` during a session, `--model` for one run, `/models` to list what the account can see. |
| Scripts and CI | `terminallm -p "..."` runs one prompt and exits; changes are refused unless `--yes` is given. `--json` returns one JSON object with the answer, usage, estimated cost and the tools called. |

## How far each claim has been checked

"Live" means run for real against Amazon Bedrock with the default model, on macOS, in a terminal driven by a script. "Automated" means covered by the test suite (995 tests, run on Linux, Windows and macOS with Python 3.11 and 3.12 at every change; 135 of them need a pseudo-terminal and are skipped on Windows, and 6 need the shells of Windows and run only there).

| Area | Automated | Live | Not checked yet |
|---|---|---|---|
| File tools, shell, approvals, plan mode | yes | yes | |
| Keys typed before an approval question do not answer it (0.17.1) | yes | yes on macOS, in a simulated terminal, without a model answering: the tool's own question with keys typed before it appeared; a session started in a project that proposes an MCP server, with `y` and Enter typed ahead; a session with a stand-in for the model, with Enter pressed twice while it worked, before a file change. With the default model (0.19.0): text typed while it worked, before the question about a file change, kept for the input line and not taken as an answer | Windows, where the tests use a simulated console |
| A line of a paste does not answer an approval question (0.17.2, macOS and Linux) | yes | yes on macOS, in a simulated terminal where a program stands in for the terminal application, without a model answering: the tool's own question after a paste of up to 20,000 characters with an empty line in it, and with text given a line or a key at a time; sessions with a stand-in for the model and a paste of 3,000 characters, made while it worked or once the question was on screen, before a file change. With the default model (0.19.0): three lines given in one go at the question about a file change, one of them `y`, told not to be an answer and kept for the input line | a real terminal application; Linux beyond the automated tests; Windows, where a paste is not looked for: the console is only emptied before the question, and again each time it is asked again |
| Typing while the model works (0.18.0, macOS and Linux) | yes | yes on macOS, in a simulated terminal, with a stand-in for the model: 71 sessions covering one line, several lines, pastes, slash commands, text typed before and after approval questions, a paste made at a question, keys that are not text, errors, Ctrl+C, the step limit, a sub-agent, start-up, and a terminal that says it is `dumb`. With the default model (0.19.0): a line typed while it answered, sent when the answer ended and answered; a line begun before an approval question, left in the input line after the turn and gone on with | a real terminal application; Linux beyond the automated tests; Windows, where what is typed is read as before |
| No answer by default at an approval question (0.19.0) | yes | yes on macOS, in a simulated terminal. With a stand-in for the model: Enter alone at the question of a file change, of a command with a shell operator and of a plain command, each time told so and asked again with nothing written, run or refused, then the letter typed; Enter pressed while the stand-in worked, and three times in one go at the question. With no model at all: the real command started in a project that proposes an MCP server, Enter alone, then `n`, and in another run `y`; and in a project that proposes two, Ctrl+C at the question about the first, with and without Enter alone before it: no traceback, the second is asked about, the session starts. With the default model: Enter alone at the question about a file change and about a command with a shell operator, each time told so with the letters of that question and asked again, then `y` and the file written, `n` and the command refused | Linux beyond the automated tests; Windows, where the tests use a simulated console (a key held down, which repeats, has not been tried there); a real terminal application |
| What is typed at the prompt: a file of its owner's only, and nothing kept or read with memory off (0.19.1) | yes | yes on macOS, in a simulated terminal, with the default model: a file left with ordinary modes made its owner's only before anything is typed; a line typed found in it, and brought back by the up-arrow key in a second session; with memory off nothing of the file brought back and the line typed not added to it; a file its owner had made read-only kept read-only and closed to the others. With a stand-in for the model: with memory off, no file made when there is none | a real terminal application; Linux beyond the automated tests; Windows, which has no such modes: the tests do not look at them there, and nothing was tried by hand |
| Undo | yes | yes | |
| Hooks | yes | yes | |
| Sub-agents, task list, skills, custom commands | yes | yes | |
| Compaction, memory | yes | yes | |
| `--continue` | yes | yes up to 0.16.0; with the storage rewritten in 0.17.0, `terminallm --continue` run in a simulated terminal without a model answering: the conversation kept by an older version taken over (one file before, one conversation after), its four messages loaded, the status line saying "conversation continued (4 messages)". With the default model (0.19.0): a conversation taken up with `--continue`, the model knowing what was said in the earlier session | |
| `--resume`, `/resume` | yes | yes, in a simulated terminal, without a model answering: three saved conversations listed and two of them chosen in turn, one being the conversation taken over from an older version; `/resume clear` and `/clear`; two interactive sessions on the same conversation, the second having chosen it with `/resume`: the first lists it as "(continued in another session)", `/clear` there leaves the saved copy, a message refused by the service changes nothing, and that copy can be chosen from the list. With the default model (0.19.0): with two conversations kept for a folder, the second of the list of `--resume` chosen, which is not the most recent one; then `/resume` typed in a session that has a conversation of its own in progress: three listed, that one marked as in progress, the last one chosen. Each time the model answers with the word given in the conversation chosen, not with the other's | the warning when two sessions both get an answer in the same conversation (automated tests only); a folder with ten conversations; Windows and Linux |
| `/export` | yes | yes, in a simulated terminal, on a conversation held with Amazon Nova Lite in an earlier real session and resumed with `--continue` (no model answered during the check) | an export in the session where the model answered; a conversation held with the default model; a long conversation; how the file looks on sites that display Markdown |
| `doctor` | yes | yes (all green, unknown model, unknown profile, a model that never calls tools; the tool check agrees with the agent task on all 15 models below) | streaming refused, tools refused |
| What is said when AWS stands in the way (0.18.1, 0.18.2) | yes | yes on macOS, on 25 December 2026: a profile that does not exist and a profile made with `aws login` without its component (the credential check of `doctor`, no model call); made-up single sign-on profiles without a session, one of each kind and one that takes a role from the first (`doctor` for each, one prompt for the first: the AWS library stops before anything is sent); `/setup` in a simulated terminal (a profile chosen, kept with Enter, removed with `-`, and one that does not exist); the commands that add the component, each run as the tool gives it in copies installed for the test: with `uv tool` (a fresh copy, an older one, and an upgrade afterwards), with pipx (a fresh copy, one with an older AWS library, one with an older component, and an upgrade afterwards), and in an environment made by uv and one made with pip (each with an older AWS library) | a profile made with `aws login` once the component is added and the session signed in; a single sign-on session that ran out, and `aws sso login` itself; the answers AWS gives when it refuses an account or a model (`Error 002`, `Operation not allowed`, any other message that holds `not allowed for this account`, a model it does not offer to the account): none can be produced on demand, so they are held by the automated tests with made-up answers (the words for `Error 002` follow public reports of it, those for `Operation not allowed` and for a model that is not offered follow AWS's help pages, and the other messages get the words of `Operation not allowed`, on the strength of one public report about the models of one provider); Windows by hand: there, the only check of the spelling of a profile name in the command is six automated tests that hand it to cmd.exe and PowerShell; they run on Windows alone, which so far means on the CI |
| `update` | yes | yes: against pypi.org, in copies installed for the test with `uv tool`, `uv pip`, pipx and pip (the right command each time), in a copy installed from a file, and with the connection refused or the name not resolved | Windows and Linux by hand; a real release newer than the user's (the test used copies with a lowered version number); a network that drops packets silently |
| Cost estimate | yes | yes, with placeholder prices | real prices |
| Status line | yes | yes, in a simulated terminal | its look in real terminal applications |
| `--print`, `--json` | yes | yes | |
| MCP servers, local (stdio) | yes | yes | |
| MCP servers, remote with OAuth | yes | yes, against a local test server | a public service, a real browser |
| Web page reading | yes | yes | |
| Image input | yes | yes: seven models accepted a test image, four named its colour correctly | larger, real-world images |
| `/models` listing | yes | the listing call, through `doctor` (191 entries) | the `/models` screen itself |
| Explicit prompt caching option | yes (including the fallback) | yes: cache reads reported with Amazon Nova Lite and Nova 2 Lite, which had none without the option; fallback on Kimi K3 and GLM 5 | the saving on a long session |
| Models other than the default | | yes, 12 models (table below) | the models this account may not call |
| Windows, interactive | tests only | | by hand |
| Linux, interactive | tests only | | by hand |

### Models checked on 19 December 2026

One small task per model, in `us-east-1`: read a file, write the result to another file, run a shell command, report. "Image" is a single test picture (a red square) sent with a question about its colour.

| Model | Agent task | Image |
|---|---|---|
| `us.amazon.ergo-1.0` (default) | yes | not accepted by the model |
| `us.amazon.nova-lite-v1:0` | yes (the `<thinking>` notes it writes before its answers are hidden since 0.14.1) | correct |
| `us.amazon.nova-2-lite-v1:0` | yes | accepted, but the model said it could not see it |
| `zai.glm-5` | yes | not accepted by the model |
| `zai.glm-4.7-flash` | yes | not tried (text only) |
| `us.moonshotai.kimi-k3` | yes, after one "service unavailable" from Bedrock | correct |
| `moonshotai.kimi-k2.5` | yes | correct |
| `mistral.mistral-large-3-675b-instruct` | yes | accepted, wrong colour |
| `deepseek.v3.2` | yes | not tried (text only) |
| `qwen.qwen3-coder-next` | yes | not tried (text only) |
| `minimax.minimax-m2.5` | yes | not tried (text only) |
| `nvidia.nemotron-nano-12b-v2` | yes | accepted, answered "orange" |
| `openai.gpt-oss-120b-1:0` | yes on the second run; the first time it stopped to ask for permission | not tried (text only) |
| `google.gemma-3-12b-it`, `google.gemma-3-27b-it` | **no**: the model chats but never calls a tool | correct (12b) |

Not checked, because the test account may not call them: Anthropic Claude, OpenAI GPT (other than the open-weight models), xAI Grok, `zai.glm-5.4`, Meta Llama.

## What not to claim

- **Not "secure" or "sandboxed" without the caveat.** Shell commands run in a real shell with the user's rights; the protection is that each one is shown and approved, plus the user's own guard hooks. `--yes` removes the approval step.
- **Not "works with every Bedrock model".** It has been run on 13 models from 9 providers (table above), each with one small task, not a long working session. Some models cannot do file and shell work at all (Gemma 3 never calls a tool), and several families have not been tried.
- **Not "Windows supported" without nuance.** The test suite passes there; nobody has used it interactively on Windows yet.
- **Not "nothing but your own key can approve".** On macOS and Linux a line of a paste is not taken as an answer when the rest of the paste follows within a tenth of a second. Text that arrives in pieces about that far apart or more, as over a slow connection, can still answer; a key pressed once the question is shown counts, and so does one pressed in the instant before; and on Windows a paste is not looked for at all. What can still answer that way is a line that holds nothing but one of the letters: an empty line never does (0.19.0).
- **Not "what you type is readable by you only".** That is true of the input history file (0.19.1, macOS and Linux). The sessions kept as a project's memory (the text of each conversation, without tool results, and their summaries) are files with ordinary modes.
- **Do not show `pip install terminallm` alone as the install line.** It fails on a Mac out of the box (Python 3.9). Lead with the uv way.
- **No Bedrock Guardrails support.** Considered, not built.
- **Undo is not a time machine.** It covers files changed through the file tools during the current session, not what a shell command or an MCP tool did.
- **The cost is an estimate** from prices the user types in; the AWS bill is the reference.
- **`terminallm update` does not update.** It says whether a newer version exists and what to type; it never installs anything and never checks by itself.
- **No "unlimited" or "runs for hours on its own".** The limits can be raised, not removed; the values suggested for heavy use have not been measured on a long real session, and nothing has been measured about how long it can work unattended.
- **The status line is shown while typing**, not while the model is answering.
- **Not "a queue of messages".** One line typed while the model works is sent when its answer ends; several lines wait together, as one message, for Enter. Nothing shows what is waiting while the answer is drawn: the keys typed show up in the answer itself, as the terminal prints them. On Windows, and in a terminal that says it is `dumb`, what is typed while the model works is read as in earlier versions, each line a message.
- **No "first", "only", user numbers or testimonials**: none of that has been measured.

## Words for the main ideas

These are accurate and can be reused as they are.

- An agent CLI for Amazon Bedrock: your terminal, your project folder, your AWS account.
- It asks before it changes anything, and `/undo` puts files back.
- Your conversations go to Bedrock in your own account, and nowhere else.
- A repository you clone cannot grant itself anything.
- Your own guard commands have the last word, even over `--yes`.
- No price list inside: you see costs from the prices you actually pay.
- `terminallm doctor` tells you what is wrong with your AWS set-up and what to do about it.

## Where to look for more

| Need | Document |
|---|---|
| Exact commands, options and settings | `README.md` |
| When it does not work: messages and what to do | `docs/TROUBLESHOOTING.md` |
| The manual test checklist | `TESTING.md` |
| Reporting a security problem | `SECURITY.md` |
| How the code is organised and its rules | `AGENTS.md` |
