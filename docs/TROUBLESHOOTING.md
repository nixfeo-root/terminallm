# TerminaLLM: when it does not work

A guide for whoever answers "it doesn't work": support, or the user themselves. It covers version 0.18.2.

Almost every first-run problem is one of two things: the install (Python too old, command not found) or the AWS side (no credentials, or credentials that may not call the model). TerminaLLM itself stores no AWS key and has no account system, so there is nothing to reset on our side.

## Always start here

Ask for the output of these two commands, copied as text:

```bash
terminallm --version
terminallm doctor
```

`doctor` checks the settings, the AWS credentials, that the model answers, streaming and tool support, one line each, and says what to do for whatever fails. The line marked `✗` is the problem; the lines marked `-` were skipped because of it.

**Never ask a user for an AWS key, a Bedrock API key or a password, and tell them not to paste one.** `doctor` does not print them. Its output does show an AWS account number and a user name when access is denied, or when a profile made with `aws login` is not signed in on the machine, the address of the sign-in portal (or the name of the `sso-session` the profile points to) and, from 0.18.2, the name of the profile to sign in with when a single sign-on profile has no session on the machine, and the names of the AWS profiles of the machine when the one asked for does not exist (as do the start of a session, `/setup` and the `error` field of `--json`); none of that is a secret, but the user may prefer to mask it.

## Install problems

| What the user sees | Cause | What to do |
|---|---|---|
| `command not found: pipx` | pipx is not installed | Use the uv way below instead |
| `Requires-Python >=3.11`, or "no matching distribution found for terminallm" | Their Python is too old. A Mac out of the box has Python 3.9 | Use the uv way below: it fetches a suitable Python by itself |
| `command not found: terminallm` right after a successful install | The folder holding the command is not on the PATH yet | `uv tool update-shell` (or `pipx ensurepath`), then open a new terminal |
| `command not found: uv` after installing uv | Same thing | Open a new terminal |

The install that works on a machine with nothing on it:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv tool install terminallm
```

Then open a new terminal and run `terminallm doctor`.

To update: `uv tool upgrade terminallm` or `pipx upgrade terminallm`, depending on how it was installed. From version 0.16.0, `terminallm update` says whether a newer version exists and gives the command for the way this copy was installed (uv, pipx or pip); it needs to reach pypi.org and installs nothing.

## AWS problems

The AWS command-line tool is **not required** by TerminaLLM. It is only the easiest way to put credentials on a machine (`aws configure` for access keys, `aws configure sso` then `aws sso login` for single sign-on).

| `doctor` line that fails | Message contains | Cause | What to do |
|---|---|---|---|
| AWS credentials | `No AWS credentials found` | Nothing is configured on this machine. Or the profile was made with `aws login` and the AWS library in this environment is too old to know such profiles (boto3 1.39, the oldest TerminaLLM accepts, is) | Install the AWS CLI and run `aws configure` (access keys of an IAM user) or `aws configure sso` then `aws sso login`. Or set `AWS_BEARER_TOKEN_BEDROCK` to a Bedrock API key. For the profile made with `aws login`: upgrade boto3 in the environment that runs TerminaLLM, for example `python -m pip install --upgrade boto3` (not tried here), then see the row on `botocore[crt]` |
| AWS credentials | `The config profile (...) could not be found` | The profile name in the settings, given with `--profile` or in `AWS_PROFILE` does not exist on this machine. Often the name of an IAM user was given: a profile is a name in the AWS files of the machine, which hold the keys | From 0.18.1 the message lists the profiles that exist and gives the command. To make the profile: `aws configure --profile <name>`, which asks for the access key and the secret key in the terminal, then `terminallm doctor`. To use an existing one: `terminallm --profile <existing name>`, or `/setup` in a session (answering `-` there goes back to no profile) |
| AWS credentials | `needs one more component` and `botocore[crt]` (before 0.18.1: `Missing Dependency: Using the login credential provider`) | The profile was made with `aws login`, and the AWS library needs one more component to use it | The command in the message, which depends on how TerminaLLM was installed. With uv: `uv tool install terminallm --with "botocore[crt]"` (a copy that was installed with other `--with` packages needs them named again in that command, which otherwise removes them; `uv tool upgrade terminallm` keeps the component afterwards; installing again without `--with` drops it). With pipx: `pipx runpip terminallm install "botocore[crt]"` (not `pipx inject terminallm "botocore[crt]"`, which adds nothing, nor that with `--force`, which fails on a copy that is not fresh; `pipx upgrade terminallm` keeps the component afterwards, `pipx reinstall terminallm` drops it). For a copy in a Python environment the user made themselves, typed in that environment: `uv pip install "botocore[crt]"` or `python -m pip install "botocore[crt]"`, whichever the message gives. Or another profile. If the message then becomes `Please reauthenticate with 'aws login'`, the component is there and that profile is not signed in on this machine: `aws login --profile <name>` (not tried here) |
| Model answers | `Error 002: Access to Bedrock models is not allowed for this account` | AWS refuses model calls for the whole AWS account, whatever the identity, the model or the region. In public reports of this message every model was refused, in each region tried, while listing models still worked | Not fixable from TerminaLLM or from IAM. The owner of the account opens a case with AWS Support: see "When AWS refuses the whole account" below. Meanwhile the credentials of another AWS account can be tried (`--profile`) |
| Model answers | `Operation not allowed`, or another message that holds `not allowed for this account` | A restriction on the AWS account itself, not on the identity. AWS documents `Operation not allowed` as a security restriction on the account, and its advice is to contact AWS Support. The other messages are in none of the AWS pages read for this: they are explained the same way for their words alone (one was reported publicly, about the models of one provider). Whether every model is refused is not known from the message | Try another model: `terminallm doctor --model <id>`, or `/model <id>` in a session. Then AWS Support: AWS's page names no kind of case for it, and the section below gives the one that was used for `Error 002`. Meanwhile the credentials of another AWS account can be tried (`--profile`) |
| Model answers | `is not available for this account` | AWS does not offer this model to this account; no permission of the identity changes it | Another model (`/model <id>` in a session, `--model <id>` for one run), or ask AWS for access to this one (the AWS account team, or the AWS Sales contact form) |
| Model answers | `bedrock:CallWithBearerToken` | The Bedrock API key is recognised, but the account or its AWS organization forbids API keys | Not fixable by the user alone: ask the AWS administrator, or use IAM credentials instead (`unset AWS_BEARER_TOKEN_BEDROCK`, then `aws configure`) |
| Model answers | `service control policy` | A rule of the AWS organization forbids the call | Changing the user's own permissions will not help: their AWS administrator must allow it |
| Model answers | `Access denied` (other) | The identity may not invoke this model, or model access is not enabled in this account and region | Their AWS administrator adds `bedrock:InvokeModel` and `bedrock:InvokeModelWithResponseStream` for the model, and enables the model in the Bedrock console for that region |
| Model answers | `is not a valid model ID in region` or `was not found in region` | Wrong model ID, or the model is not offered in that region | `terminallm doctor --model <id> --region <region>` until it passes, then `/setup` to save it |
| Model answers | `credentials are expired or invalid` | A single sign-on session or temporary keys ran out | `aws sso login`, or renew the keys |
| Model answers | `Error loading SSO Token`, `The SSO session associated with this profile has expired`, or `Token has expired and refresh failed` (the last two are read in the source of the AWS library, not tried) | The single sign-on profile has no session on this machine (nobody signed in with it here, or the session was removed), or its session ran out | From 0.18.2 the message gives the command, with the name of the profile to sign in with (the one in use, or the one it takes a role from): `aws sso login --profile <name>` (not tried here), then `terminallm doctor` |
| Model answers | `Throttled by Bedrock` | The account's request quota is reached | Wait and retry; ask AWS for a higher quota if it is frequent |
| Streaming (`!`) | answers arrive, but not as a stream | `bedrock:InvokeModelWithResponseStream` is missing | Add that permission, or set `"streaming": false` in `~/.terminallm/config.json` |
| Tools (`!`) | the model refused a request that offers a tool | The chosen model does not support tool use | Pick another model with `/model <id>`; with this one only chat works (`--no-tools`) |
| Tools (`!`) | the model accepts tools but did not call one when asked | The model takes tool definitions and does not use them (seen with Gemma 3): it describes what it would do instead of doing it | Run `terminallm doctor` again to be sure, then pick another model with `/model <id>` |
| Model list (`-`) | not open to your identity | Listing models is not allowed | Not a problem. Only `/models` needs it |

A case seen for real: a Bedrock API key failed with `bedrock:CallWithBearerToken ... explicit deny in a service control policy`, and the same person's IAM credentials, set with `aws configure`, worked at once. The tool was fine in both cases; the organization simply forbids API keys.

### When AWS refuses the whole account

`Error 002: Access to Bedrock models is not allowed for this account` comes as a `ValidationException` on every model call, with credentials that are valid. Public reports of it describe the same pattern: every model is refused, Amazon's own included, in each region tried, while listing models still works; one report got the same answer with two kinds of credentials, and in some the same calls had worked shortly before. The AWS help pages read for this guide do not mention the message. Of account-level restrictions they say that they do not appear in the Bedrock console and that IAM permissions and the model access settings do not lift them.

What the owner of the account does:

1. Look first in the mailbox of the account's root address, spam included: some accounts received a notice from AWS about a suspension or a verification.
2. Open a case in the AWS Support Center, which the free Basic plan allows: case type *Account and billing*, service *Account Activation*, category *Bedrock Allowlisting* (the names of the form when this was written). A message typed in the box "Describe your problem" may reach an AI assistant only: a case exists once *Create a case* is chosen and the form submitted, and it then shows in the list of cases.
3. Put in the description the exact message, since when, the models and regions tried, the time of the last call that worked, and the request ID of a refused call.
4. Keep to that one case: add to it rather than open another.
5. When AWS answers that it is fixed, check with `terminallm doctor` before relying on it.

No time can be promised. Public reports of waits run from two days to several weeks, several accounts were still refused when their report was written, and one was told by AWS that it was fixed while it was not (hence step 5). Nothing in TerminaLLM or in its settings shortens that. The credentials of another AWS account can be tried meanwhile.

## Problems during a session

| What the user sees | Cause | What to do |
|---|---|---|
| `Bedrock rejected the request` in a long conversation | The conversation is larger than the model's context window | `/compact`, or `/clear` to start again. Lower `compact_threshold` in the settings below the model's window |
| `Context is large (… tokens) but compaction failed`, again and again (version 0.14.2 or older, seen with the default model) | The model used up the output limit of the summary request on its own thinking, so no summary came back. Nothing is lost: work continues with the full conversation, which keeps growing | Update to 0.14.3 or newer (`uv tool upgrade terminallm`, or `pipx upgrade terminallm`). Until then, `/clear` when a task is finished. From 0.14.3 the message also says why a compaction failed |
| `does not accept images` | The model has no vision | Send the message without the image, or switch model |
| `Stopped after 50 model calls (max_turns)` | A long task reached the step limit | Send another message to let it continue |
| `This conversation was continued in another session: what is said here is now kept as a conversation of its own` (0.17.0 or newer) | Another session saved the same conversation after this one opened it: a second terminal where a message was answered, a `terminallm --continue -p` run, or a session that chose it with `/resume` when it was not the most recent conversation of the folder. Each one saves the whole conversation, so one would erase the other | Nothing to do: both are kept, and `/clear` in one terminal leaves what the other saved in the meantime. `terminallm --resume` lists them |
| `Could not save the conversation for --continue: …` after an answer | The file could not be written in `~/.terminallm/memory/resume/`: disk full, folder not writable, or on Windows a file held open by another program at that moment | The session goes on and the save is tried again after each message. If it goes on failing, free the cause before leaving: what was said since the last save exists only on screen |
| `The conversation in progress could not be saved: what was said in it since its last save is dropped` (0.17.0 or newer) | `/resume` was used to continue another conversation while the save above was still failing | Same cause. The saved copy, if there is one, holds the conversation as it was at its last save |
| `/clear` answers `The saved copy of the conversation just cleared could not be removed` (0.17.0 or newer) | The file could not be deleted: folder not writable, or on Windows a file held open by another program at that moment | Continue that conversation with `/resume`, then `/clear` again |
| `/resume clear` answers `Still there: 1, which could not be removed` (0.17.0 or newer) | The file of that conversation could not be deleted. Windows refuses to delete a file that another program has open at that moment (a second TerminaLLM, an antivirus, a sync tool) | `/resume clear` again |
| After updating to 0.17.0, `/resume` lists the same conversation several times, a little longer each time | A session of the older version was still open in that folder: it goes on writing its single file, which 0.17.0 takes over as one more conversation each time it has changed | Close the session of the older version. `/resume clear` forgets those copies, with the other saved conversations of the folder |
| After updating to 0.17.0, an older version of TerminaLLM no longer finds the conversation for `--continue` | 0.17.0 keeps up to ten conversations per folder, each in its own file, and takes over the single file the older version kept | Use 0.17.0 or newer: `terminallm --continue` or `terminallm --resume` |
| A key pressed while the model was working did not answer the `Allow?` question (0.17.1 or newer) | Meant so: in a terminal, what was typed before a question is printed is never its answer. From 0.18.0 on macOS and Linux, text typed before it is kept for the input line and the question says so; one of the question's own answers typed too early is discarded, and the question says `What you typed before this question was discarded.`; Enter alone is dropped. Before that, on Windows and in a terminal that says it is `dumb`, everything is discarded | Answer again once the question is shown |
| A file change was applied, a page fetched, a command run or a project's MCP server started although nothing was answered after the question (0.17.0 or older) | Keys typed before the question appeared were taken as its answer: Enter alone for a file change, a page or an MCP tool call, `y` and Enter for a command or a server | Update to 0.17.1 or newer. Enter alone still gives the default answer once a question is shown: answer one question at a time |
| A file change was applied, a page fetched or an MCP tool called after a long text was pasted while the model was working, although nothing was answered after the question (0.17.1; any version on Windows) | The paste was longer than the terminal holds (about 1,000 characters on macOS) and was still arriving when the question was printed: an empty line in it was read as Enter, which gives the default answer | On macOS and Linux, update to 0.17.2 or newer; it can still happen there when the text arrives in pieces about a tenth of a second apart or more, as over a slow connection. On Windows 0.17.2 does not look for a paste: paste at the `terminallm ›` prompt, not while the model works. `/undo` puts a file change back |
| Text typed or pasted while the model was working is gone: part of it showed on screen, none of it is at the next prompt (0.17.1 and 0.17.2; any version on Windows) | An approval question came: what was typed or pasted before it was discarded, so that none of it answers the question, and nothing was printed about it | On macOS and Linux, update to 0.18.0 or newer: the text is kept, the question says so, and it is in the input line when the turn ends. Otherwise type or paste it again at the `terminallm ›` prompt |
| Two messages typed while the model worked were not sent one after the other: they wait together in the input line (0.18.0 or newer, macOS and Linux) | Meant so: several lines typed ahead, or a paste, make one message, and only a single plain line is sent by itself. Before, a pasted text of twenty lines was sent as twenty messages | Enter sends them as one message; edit them first if you wish. To have two messages answered one by one, type the second after the first answer |
| A slash command typed while the model worked did not run: it is in the input line (0.18.0 or newer, macOS and Linux) | Meant so: a command is not run by itself. Before, `/clear` typed ahead cleared an answer that had not been read | Enter runs it |
| A line typed while the model worked was not sent after an error or after `Stopped after N model calls` (0.18.0 or newer, macOS and Linux) | Meant so: after an answer that did not end normally nothing is sent by itself | It is in the input line: Enter sends it |
| A line typed while the model worked is gone after Ctrl+C | The terminal throws away what it was holding when Ctrl+C is pressed, in every version. What a question said it kept is still in the input line | Type it again |
| `Typed ahead and not sent: it follows a command` (0.18.0 or newer) | A slash command typed ahead had more text behind it: the command waited in the input line first, and what was typed after it comes at the input line that follows | Enter sends it, Ctrl+C drops it. Ctrl+C at the command itself drops both |
| `Typed ahead and not sent: it was long or had keys that are not text, check it` (0.18.0 or newer) | The line had arrow keys, Esc or Ctrl keys in it, whose effect is not replayed (a correction made with the left arrow is lost, and Esc takes the key or keys typed after it), or about 1,000 characters and more, where a macOS terminal cuts a line | Correct the text in the input line, then Enter |
| `Typed ahead and not sent: it was very long and only its start was kept, check it` (0.18.0 or newer) | More than a megabyte was typed or pasted while the model worked: the rest was read and dropped | Ctrl+C drops what was kept. Give the model a file to read, or paste the text in parts |
| In the console of an editor, a line typed while the model worked is sent without `Typed ahead, sent now:`, several lines go one after the other, and what was typed before a question is gone (0.18.0 or newer) | That terminal says it is `dumb` (`TERM` is `dumb` or `unknown`): the input line is a plain prompt there, which cannot be shown with a text already in it. So what is typed ahead is read as in earlier versions, each line a message, and what was typed before a question is discarded | Type once the prompt is back, or use an ordinary terminal |
| A script that types its next message early finds it waiting in the input line, or several lines it sent at once made one message (0.18.0 or newer, macOS and Linux) | What is typed ahead is taken out of the terminal when the answer ends: one plain line is sent, anything else waits for Enter | Make the script wait for the `terminallm ›` prompt before each line it sends, or use `-p` or a pipe, which are unchanged |
| `That line came with more text right behind it, as in a paste: it is not an answer` under an `Allow?` question (0.17.2 or newer, macOS and Linux; from 0.18.0 also `…with other keys right behind it…`) | Text was pasted when the question was on screen, or something came within a tenth of a second of the answer: a line with anything right behind it is not taken as the answer. The message goes on to say what became of the text: discarded in 0.17.2; from 0.18.0 kept for the input line, without the line itself when it reads as an answer (in a terminal that says it is `dumb` it is still discarded, and the message says so) | Answer the question by itself. In 0.17.2, paste the text again at the next prompt |
| What the model wants to do is shown in its panel, but `Allow?` does not come (0.17.2 or newer, macOS and Linux) | Keys are still arriving: a key held down, a long paste still being given, a program that types. The question is asked a tenth of a second after the last of them | Stop typing and it comes. Ctrl+C interrupts the turn |
| At an `Allow?` question no key is taken any more, after one very long line was pasted there (macOS) | A line of more than about 1,000 characters with no line break fills the line the terminal keeps: macOS then drops every key, Enter included | Ctrl+U empties that line, then answer. Ctrl+C interrupts instead |
| A script that drives TerminaLLM through a terminal (expect, tmux send-keys) waits for ever at an approval question (0.17.1 or newer) | It sent its answer before the question was printed, and that answer was discarded. Or (0.17.2 or newer) it sent more text within a tenth of a second of its answer, and the answer was taken for a line of a paste | Make the script wait for `Allow?` before it answers, and for what the tool prints next before it sends anything else |
| `Response cut off at the output limit` | The answer was longer than `max_tokens` | `/tokens <n>` with a larger number |
| The model says a change or a command was refused | The user answered `n`, plan mode is on, a `--print` run was started without `--yes`, or one of their own hooks blocked it | Expected behaviour. `/plan off`, `/permissions`, `/hooks` show the state |
| TerminaLLM refuses to start, naming `hooks.json` | Their hooks file is invalid; a guard is never skipped silently | Fix or remove `~/.terminallm/hooks.json` |
| An MCP server is "not started" | Its command failed, or a sign-in is needed | `/mcp` gives the reason; a local server's errors are in `~/.terminallm/logs/mcp-<name>.log` |

## What to send us when none of this helps

- The output of `terminallm --version` and `terminallm doctor`.
- The operating system and how TerminaLLM was installed (uv, pipx, pip).
- The exact message shown, as text, with any key or token removed.
- What they typed just before.

Issues: https://github.com/nixfeo-root/terminallm/issues. Security problems: see `SECURITY.md`, not a public issue.
