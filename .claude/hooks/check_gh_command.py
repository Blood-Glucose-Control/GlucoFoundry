#!/usr/bin/env python3
"""Claude Code hook: check `gh` commands before they run.

- `gh issue create` without a type or a label is stopped.
- A request for a Copilot review needs the user's approval, because reviews use
  their credits.

Claude Code passes the tool call as JSON on stdin and reads the decision from
stdout. A command that can't be parsed is let through: this is a reminder for a
careful agent, not a security boundary.
"""

from __future__ import annotations

import json
import re
import shlex
import sys

UPSTREAM = "blood-glucose-control/glucofoundry"

_HEREDOC = re.compile(r"(<<-?\s*(['\"]?)(\w+)\2[^\n]*\n)(.*?)(^\s*\3\b)", re.S | re.M)
_COMMENT_LINE = re.compile(r"^\s*#.*$", re.M)
_ASSIGNMENT = re.compile(r"\w+=")
# Words that can come before a command without being the command.
_PREFIXES = {"do", "then", "else", "if", "while", "until", "!", "{", "$"} | {
    "command",
    "env",
    "exec",
    "nohup",
    "time",
    "timeout",
}


def gh_calls(command: str) -> list[list[str]]:
    """Return the arguments of each `gh` call in a shell command.

    Args:
        command: The shell command as Claude wrote it.

    Returns:
        One list per call, without `gh` itself. Text inside quotes, heredocs and
        comment lines is not mistaken for a call.
    """
    text = _HEREDOC.sub(r"\1\5", command)
    text = _COMMENT_LINE.sub("", text).replace("\\\n", " ")
    lexer = shlex.shlex(text, posix=True, punctuation_chars="();<>|&\n")
    lexer.whitespace = " \t\r"
    lexer.whitespace_split = True
    lexer.commenters = ""

    segments: list[list[str]] = [[]]
    for token in lexer:
        if token and set(token) <= set("();|&\n"):
            segments.append([])
        else:
            segments[-1].append(token)

    calls = []
    for words in segments:
        while words and (
            words[0] in _PREFIXES
            or _ASSIGNMENT.match(words[0])
            or re.fullmatch(r"-.*|\d+[smh]?", words[0])
        ):
            words = words[1:]
        if words and words[0].rsplit("/", 1)[-1] == "gh":
            calls.append(words[1:])
    return calls


def option_values(args: list[str], *names: str) -> list[str]:
    """Return the values given to an option, written `--x v`, `--x=v` or `-xv`."""
    values = []
    for i, arg in enumerate(args):
        for name in names:
            if arg == name:
                values.append(args[i + 1] if i + 1 < len(args) else "")
            elif arg.startswith(f"{name}="):
                values.append(arg[len(name) + 1 :])
            elif len(name) == 2 and arg.startswith(name) and not arg.startswith("--"):
                values.append(arg[2:])
    return values


def missing_from_issue(args: list[str]) -> list[str]:
    """Return what a `gh issue create` call lacks. Other calls lack nothing."""
    if args[:2] not in (["issue", "create"], ["issue", "new"]):
        return []
    if {"--help", "-h", "--web", "-w"} & set(args):
        return []
    repos = option_values(args, "--repo", "-R")
    if repos and not repos[-1].lower().endswith(UPSTREAM):
        return []
    missing = []
    if not any(option_values(args, "--type")):
        missing.append("--type (Bug, Feature or Task)")
    if not any(option_values(args, "--label", "-l")):
        missing.append("--label (at least one area label)")
    return missing


def requests_copilot_review(args: list[str], command: str) -> bool:
    """Say whether a `gh` call asks Copilot for a review."""
    if args[:1] == ["pr"]:
        reviewers = option_values(args, "--add-reviewer", "--reviewer", "-r")
        return any("copilot" in value.lower() for value in reviewers)
    if args[:1] == ["api"]:
        asks_for_review = re.search(r"requested_reviewers|requestReviews", command)
        removes = "DELETE" in option_values(args, "--method", "-X")
        return bool(asks_for_review) and not removes and "copilot" in command.lower()
    return False


def decide(tool_name: str, command: str) -> tuple[str, str] | None:
    """Return the decision and its reason, or None to let the call through."""
    copilot = (
        "ask",
        "This requests a Copilot review, which uses the maintainer's credits.",
    )
    if tool_name.endswith("__request_copilot_review"):
        return copilot
    try:
        calls = gh_calls(command)
    except ValueError:
        return None
    for args in calls:
        missing = missing_from_issue(args)
        if missing:
            return (
                "deny",
                f"The issue needs {' and '.join(missing)}. AGENTS.md says which to use. "
                "Set Priority and Effort right after creating it; the github-issues "
                "skill has the command. If the issue is for a fork, name the fork "
                "with -R OWNER/REPO.",
            )
        if requests_copilot_review(args, command):
            return copilot
    return None


def main() -> None:
    """Read one tool call from stdin and print a decision if there is one."""
    call = json.load(sys.stdin)
    decision = decide(
        call.get("tool_name", ""), call.get("tool_input", {}).get("command", "")
    )
    if decision:
        output = {
            "hookEventName": "PreToolUse",
            "permissionDecision": decision[0],
            "permissionDecisionReason": decision[1],
        }
        print(json.dumps({"hookSpecificOutput": output}))


if __name__ == "__main__":
    main()
