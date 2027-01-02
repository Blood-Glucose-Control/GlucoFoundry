"""Tests for the Claude Code hook that checks `gh` commands."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
HOOK = REPO_ROOT / ".claude" / "hooks" / "check_gh_command.py"

_spec = importlib.util.spec_from_file_location("check_gh_command", HOOK)
assert _spec and _spec.loader
hook = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hook)


def decision(command: str, tool_name: str = "Bash") -> str | None:
    """Return the hook's decision for a command, or None if it lets it through."""
    result = hook.decide(tool_name, command)
    return result[0] if result else None


@pytest.mark.parametrize(
    "command",
    [
        "gh issue create --title x --body y",
        "gh issue new --title x --type Bug",
        "gh issue create --title x --label data",
        "gh issue create --title x --type '' --label data",
        "cd repo && gh issue create --title x",
        "URL=$(gh issue create --title x --type Bug)",
        "for n in 1 2; do gh issue create --title $n; done",
        "GH_TOKEN=abc timeout 60 /opt/bin/gh issue create --title x",
        "echo start\ngh issue create \\\n  --title x \\\n  --label data",
        "gh issue create --title x --body-file - <<'EOF'\nuse --type Bug --label data\nEOF",
        "gh issue create -R Blood-Glucose-Control/GlucoFoundry --title x",
    ],
)
def test_an_issue_without_type_or_label_is_stopped(command):
    assert decision(command) == "deny"


@pytest.mark.parametrize(
    "command",
    [
        "gh issue create --title x --type Bug --label data",
        "gh issue create --title x --type=Bug -l 'data,changes results'",
        "gh issue create --title x --type Bug \\\n  --label data",
        "gh issue create --title x --type Bug --label data --body \"$(cat <<'EOF'\nit's broken\nEOF\n)\"",
        "gh issue create --web",
        "gh issue create --help",
        "gh issue create -R someone/their-fork --title x",
        "gh issue list --search 'type:Bug'",
        "git commit -m 'docs: explain gh issue create'",
        "echo 'gh issue create --title x'",
        "cat > notes.md <<'EOF'\ngh issue create --title x\nEOF",
        "# gh issue create --title x\nls",
        "grep -rn 'gh issue create' .",
        "echo 'unclosed",
        "",
    ],
)
def test_other_commands_run(command):
    assert decision(command) is None


@pytest.mark.parametrize(
    "command",
    [
        "gh pr edit 12 --add-reviewer @copilot",
        "gh pr create --title x --body y --reviewer Copilot",
        "gh pr create --title x --body y -r alice,copilot",
        "gh api -X POST repos/o/r/pulls/1/requested_reviewers -f 'reviewers[]=copilot-pull-request-reviewer[bot]'",
        'gh api repos/o/r/pulls/1/requested_reviewers --input - <<\'EOF\'\n{"reviewers": ["copilot"]}\nEOF',
    ],
)
def test_a_copilot_review_needs_approval(command):
    assert decision(command) == "ask"


def test_a_copilot_review_through_an_mcp_tool_needs_approval():
    assert decision("", tool_name="mcp__github__request_copilot_review") == "ask"


@pytest.mark.parametrize(
    "command",
    [
        "gh pr edit 12 --add-reviewer alice",
        "gh pr create --title 'Copilot instructions' --body 'about copilot'",
        "gh api repos/o/r/pulls/1/requested_reviewers",
        "gh api -X DELETE repos/o/r/pulls/1/requested_reviewers -f 'reviewers[]=copilot'",
        "gh pr view 12 --json reviews --jq '.reviews[] | select(.author.login == \"copilot\")'",
    ],
)
def test_other_review_commands_run(command):
    assert decision(command) is None


def test_the_settings_run_the_hook_as_claude_code_does():
    """The registered command reads JSON on stdin and answers in the hook format."""
    settings = json.loads((REPO_ROOT / ".claude" / "settings.json").read_text())
    (entry,) = settings["hooks"]["PreToolUse"]
    command = entry["hooks"][0]["command"]
    call = {"tool_name": "Bash", "tool_input": {"command": "gh issue create -t x"}}

    result = subprocess.run(
        command.replace("${CLAUDE_PROJECT_DIR}", str(REPO_ROOT)).replace(
            "python3", sys.executable, 1
        ),
        shell=True,
        input=json.dumps(call),
        capture_output=True,
        text=True,
        check=True,
    )

    output = json.loads(result.stdout)["hookSpecificOutput"]
    assert output["hookEventName"] == "PreToolUse"
    assert output["permissionDecision"] == "deny"
    assert "--type" in output["permissionDecisionReason"]
    assert "--label" in output["permissionDecisionReason"]


@pytest.mark.parametrize("folder", ["rules", "skills"])
def test_the_links_to_the_shared_files_work(folder):
    """A link whose target was moved would drop a rule without any error."""
    links = list((REPO_ROOT / ".claude" / folder).iterdir())
    assert links
    for link in links:
        assert link.exists(), f"{link} points at a file that is not there"
