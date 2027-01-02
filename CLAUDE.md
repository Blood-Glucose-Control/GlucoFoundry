@AGENTS.md

## Claude Code

- The rules for datasets, models and docs load when you open a matching file with
  Read, Edit or Write. Shell commands don't load them, so Read a file in that area
  before you change it with `sed` or a script.
- The files in `.claude/rules/` and `.claude/skills/` are links into `.github/`,
  which Copilot reads too. Edit the files in `.github/`.
- `.claude/hooks/check_gh_command.py` stops `gh issue create` without a type or a
  label, and asks the user before a Copilot review is requested. If it stops you,
  fix the command. Don't work around it.
