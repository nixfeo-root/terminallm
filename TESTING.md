# Testing TerminaLLM

## Automated tests

```bash
source .venv/bin/activate
ruff check .
pytest                      # whole suite, no AWS or network (under a minute on a recent machine)
pytest tests/test_agent.py  # one file
pytest -k compact           # tests whose name contains "compact"
```

In VS Code: choose the `.venv` interpreter (Python: Select Interpreter), then open the Testing panel; pytest is configured in `pyproject.toml`.

## Manual checklist

These need a real terminal and real AWS access, and each prompt costs tokens. Work in a throwaway copy of a small project, not in something precious.

```bash
mkdir -p ~/tllm-playground && cd ~/tllm-playground
printf 'def add(a, b):\n    return a - b\n' > calc.py
printf 'The code word is PINEAPPLE-77.\n' > notes.txt
terminallm
```

### Basics

| Try | Expect |
|---|---|
| Start `terminallm` | Banner, working directory, "AWS credentials: ..." in green |
| `Read notes.txt and tell me the code word` | A `read_file` line, then the answer |
| `Without reading again, what was the code word?` | Answered from memory, no tool call |
| `/usage` | Token counts and current context size |
| Ask for a long essay, press Ctrl+C mid-answer | "Interrupted", prompt returns, next message works |
| `/exit`, then `terminallm --continue` | "Continuing the last conversation"; it remembers the code word |
| A second session in the same folder with one message, `/exit`, then `terminallm --resume` | A numbered list of the two conversations, the most recent first, with how each started; typing `2` continues the older one |
| `/resume` in that session, then Enter | The list again, the conversation in progress marked; "Nothing changed." |
| `/resume clear`, then `/resume` | The other conversation is forgotten; only the one in progress is listed |
| `terminallm --continue` in two terminals, then a message in each | The first to answer says nothing more; the second says "This conversation was continued in another session" after its answer; `/resume` lists both conversations |
| `terminallm --continue` in two terminals, a message in one, then `/resume` in the other | The conversation is listed as "(continued in another session)", with two more messages; choosing it answers "Continuing: …" with that number of messages |
| `terminallm --continue` in two terminals, a message in one, `/clear` in the other | `terminallm --resume` still lists the conversation, with the two messages more |

### Doctor

| Try | Expect |
|---|---|
| `terminallm doctor` | Eight lines with a mark each, then "Everything is ready." or the points to look at; exit code 0 |
| `terminallm doctor --model no.such-model` | "Model answers" fails with what to do; streaming and tools are skipped; exit code 1 |
| `AWS_PROFILE=nope terminallm doctor` | "AWS credentials" fails, with the profiles of the machine and the command that makes one; no model call is tried |
| `terminallm --profile <a single sign-on profile that is not signed in> doctor` (a made-up one in a scratch AWS config file will do: nothing is sent) | "Model answers" fails with the AWS library's words, then the command `aws sso login --profile <that profile>`; exit code 1 |
| `/doctor` inside a session | The same checks, then back to the prompt |
| `/setup`, the name of a profile, Enter twice; `/setup` again, Enter three times; `/setup` again, `-`, Enter twice | Above the first question, what a profile is and the profiles of the machine. The second time the question reads "Enter keeps <name>, - for none" and the profile stays. After the third, `/config` shows `default` for the AWS profile, its word for none |
| `terminallm update` | From this checkout: one line saying yours is the latest version, or is newer than the latest on PyPI; or the newer version and "This copy comes from <folder>, not from PyPI". From a copy installed with uv, pipx or pip: the newer version and the command to get it. Nothing is installed; exit code 0 |
| `terminallm update` with the network off | "Could not ask pypi.org for the latest version", why, your version; exit code 1 |

### Status line

| Try | Expect |
|---|---|
| Start, look under the prompt | A discreet line: the model, then "new conversation" |
| Send one message | The line now gives the context size and its share of the auto-compact threshold (and the cost, with prices set) |
| `/exit`, `terminallm --continue`, look under the prompt | "conversation continued" with the number of messages; the context size is back after the next answer |
| `/plan`, then `/tools off` | "plan mode" and "tools off" appear on the line; `/model <id>` changes the model shown |

### Costs

| Try | Expect |
|---|---|
| No `prices` in `config.json`, one message, then `/usage` | Tokens only, and how to add a price for the model in use |
| Add `"prices": {"<your model>": {"input": 3, "output": 15}}`, restart, one message | The line under the answer ends with `about $...` |
| `/usage` | The session line ends with `about $...` |
| Remove `"output"` from the entry, restart, `/usage`; also `terminallm doctor` | Both name the wrong entry and say it is not used; no cost shown |

### Changes and approvals

| Try | Expect |
|---|---|
| `Fix the bug in calc.py`, and press Enter twice before the diff panel appears | A diff panel, then `Allow?` with y / n / a / p, which waits: the two Enter are not taken as its answer |
| Press Enter alone at the question | `Enter alone is not an answer: type y, n, a or p.`, and the question again: the file is unchanged, nothing is refused |
| Answer `n` | File unchanged; the model says it was refused |
| Ask again, and before the diff panel appears type `then run the tests` and Enter (macOS, Linux) | Under the panel: `Typed before this question: not its answer, kept for the input line: then run the tests`. `Allow?` waits. Answer `n`: when the turn ends the line is in the input line, not sent. Ctrl+C drops it before the next step |
| Ask again, and before the diff panel appears paste about a hundred lines of text with a line that holds only `y` among them (macOS, Linux) | `Allow?` waits: no line of the paste is taken as its answer, and the file is unchanged. The start of the paste shows on screen, and a line `That line came with more text right behind it…` may appear: both are expected, and so is `Typed before this question: … (+99 lines)` under the panel. When the turn ends the pasted text is in the input line |
| Answer `y` | File fixed. The pasted text is now in the input line, under `Typed ahead and not sent: it was typed before or at a question` (scroll up to see that line: the pasted text fills the window): Ctrl+C drops it |
| `Run wc -l notes.txt`, answer `a` | Runs; `Run wc -l calc.py` is then not asked (same first two words) |
| `Run python3 -c "import calc; print(calc.add(2,3))"` | Only y / n offered: commands with `;`, `(`, `|` and the like cannot be always-allowed. Enter alone: `Enter alone is not an answer: type y or n.`, and nothing is run |
| Answer `p` on a later prompt, quit, restart, `/permissions` | The rule is listed as saved for this project |
| `/permissions clear` | Rules gone; next change asks again |
| After an approved change, `/undo` | The file is back as it was, listed as restored; a file the model created is removed |
| `/undo` again with nothing left | "Nothing to undo" |

### Plan mode and tasks

| Try | Expect |
|---|---|
| `/plan`, then `Add a subtract function with a test` | Prompt shows `[plan]`; a plan is proposed, no file changes |
| `/plan off`, then `Go ahead` | A task list appears and items get checked off; `/todos` shows it |

### Input helpers

| Try | Expect |
|---|---|
| Type `/co` then Tab | Completion menu (`/compact`, `/config`) |
| Type `explain @ca` then Tab | Completes to `@calc.py`; sending shows "Attached calc.py" |
| Alt+Enter | New line in the same message |
| Up-arrow at an empty prompt, in a second session | The last line typed in the first session comes back: `/exit` if that is how you left it, and the line before it at the next up-arrow. `ls -l ~/.terminallm/input_history` (macOS, Linux) begins with `-rw-------` |
| Quit. Set `"memory_enabled": false` in `~/.terminallm/config.json`, start, type a line, quit, start again, up-arrow | Nothing comes back, and `~/.terminallm/input_history` holds what it held before: the line typed with memory off is not in it. Then set `"memory_enabled"` back to `true` (it is read when a session starts): while it is false no conversation is saved, so `--continue` and `--resume` only offer older ones |
| Ask for a long essay; while it is written, type `and now a shorter one` and Enter (macOS, Linux) | When the essay ends: `Typed ahead, sent now:`, the line, and the model answers it. While you typed, your keys showed up in the essay: expected |
| Ask for a long essay; while it is written, type two lines, each with Enter | When the essay ends both are in the input line, under `Typed ahead and not sent: several lines make one message`. Enter sends them as one message |
| Ask for a long essay; while it is written, type `/clear` and Enter | The essay stays on screen and `/clear` waits in the input line under `a command is not run by itself`. Enter runs it |
| Ask for a long essay; while it is written, paste about a hundred lines | Nothing is sent: one text waits in the input line. Ctrl+C drops it |
| Ask for a long essay, type `and then?` and Enter, then Ctrl+C before the essay ends | "Interrupted", and an empty input line: the line the terminal was holding went with Ctrl+C |
| Create `.terminallm/commands/hello.md` containing `Say hello to $ARGUMENTS.`, then `/hello Bob` | The model greets Bob |

### Skills and instructions

| Try | Expect |
|---|---|
| `/skill` | Six built-in skills |
| Create `.terminallm/skills/changelog/SKILL.md` (see README), restart, ask for a changelog entry | A `load_skill changelog` line, and the skill's format is followed |
| Create `TERMINALLM.md` containing `End every answer with: -- ok`, restart | "Loaded project instructions"; every answer ends that way |

### Long conversations, web, sub-agents

| Try | Expect |
|---|---|
| `/compact` after a few exchanges | "Conversation compacted"; earlier facts are still known |
| `/export` after a message that used a tool | A file `terminallm-conversation-<date>-<time>.md` in the folder: your message, the answer, the tool call and its result |
| `/export` again in the same minute, then `/export ../out.md` | A second file ending in `-2.md`; then a refusal, and nothing written outside the folder |
| `Fetch https://example.com and give me its title` | Approval prompt naming the site, then "Example Domain" |
| `Fetch http://localhost:8080` | Refused as a non-public address, with no approval prompt |
| `Use a sub-agent to find where add is defined` | A `run_subagent` line, indented tool calls, then a short report |

### MCP

Put a server you trust in `~/.terminallm/mcp.json` (format in the README), restart.

| Try | Expect |
|---|---|
| Start-up | "MCP tools available: N" |
| `/mcp` | The server in green with its tools, or in red with the reason |
| Ask for something that needs one of its tools | Approval prompt showing the tool and its arguments |
| Put a server in a project's `.mcp.json`, restart there | You are asked before it starts; answering `n` leaves it off |
| Restart there again, and press Enter alone, then Ctrl+C at that question | `Enter alone is not an answer: type y, n, a or p.`, then `MCP server '…' from .mcp.json was not started (not approved).` and the prompt: no traceback |
| A remote server with `"auth": "oauth"` in `~/.terminallm/mcp.json`, restart | An address to open; after signing in, the start goes on and its tools are listed |
| Restart again | No sign-in asked |
| `/mcp logout <name>`, restart | Sign-in asked again |
| `terminallm -p "hello"` while signed out | A warning that the server needs a sign-in; the answer still comes |

### Hooks

Put this in `~/.terminallm/hooks.json` (a hook that refuses every shell command), restart.

```json
{ "before_tool": [{ "tools": "run_shell", "command": "echo no shell today; exit 1" }] }
```

| Try | Expect |
|---|---|
| Start-up | "Hooks active: 1" |
| `/hooks` | The hook, with the tool it watches and its command |
| `Run ls` | No approval prompt; the model reports that a hook blocked the command ("no shell today") |
| `Read notes.txt` | Works as usual: the hook only names `run_shell` |
| Break the file (remove a brace), restart | An error naming `hooks.json`, and TerminaLLM does not start |

Remove the file when you are done.

### Non-interactive

```bash
terminallm -p "List the files here"                     # reads, answers, exits 0
terminallm -p "Delete notes.txt"                        # refused without --yes
terminallm -p "Summarize @notes.txt" --no-tools         # file attached, no tools
terminallm -p "hello" --model not.a-model               # clear error, exit code 1
terminallm -p "List the files here" --json              # one JSON object on stdout: ok true, result, usage, tools
terminallm -p "hello" --model not.a-model --json        # ok false, the reason in "error", exit code 1
```

## Reporting what you find

For each problem, note what you typed, what appeared, and the output of `terminallm --version`. If the display is garbled, say which terminal application you use.
