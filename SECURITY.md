# Security

TerminaLLM runs shell commands and edits files on your machine at a model's request, so security reports are taken seriously.

## Reporting a vulnerability

Please do not open a public issue. Use GitHub's private reporting instead: on the repository page, **Security** → **Report a vulnerability**.

Include what you did, what happened, and the version (`terminallm --version`).

## What counts

- A file tool reading or writing outside the working directory
- A change or command running without the approval it should have required
- Credentials or conversation content written or sent somewhere undocumented

## What is by design

- `run_shell` is not sandboxed: a command you approve runs with your user's rights.
- `--yes` and "always allow" skip later prompts because you asked them to.
- `TERMINALLM.md`, `AGENTS.md` and `.terminallm/skills/` in a repository are instructions to the model; review them in repositories you did not write.
