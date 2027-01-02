---
name: github-issues
description: Commands to open, label and find GitHub issues in this repository with a type, priority, effort and labels. Use before creating or triaging an issue.
---

# GitHub issues

What each type, priority, effort and label means is in `AGENTS.md`, under
"Issues". This page has the commands.

## Open an issue

1. Check that it isn't there already: `gh issue list --state all --search "words"`.
2. Create it with its type and labels:

   ```bash
   gh issue create --title "..." --body-file body.md --type Bug --label "data,changes results"
   ```

   Add `--parent NUMBER` if it is part of a larger issue, and
   `--blocked-by NUMBER` if it has to wait for another one.
3. Set Priority and Effort. `gh issue create` and `gh issue edit` have no option
   for them. Fields left out of the call keep their value.

   ```bash
   # 30772438 is Priority, 30772441 is Effort
   gh api -X POST 'repos/{owner}/{repo}/issues/NUMBER/issue-field-values' --input - <<'JSON'
   {"issue_field_values": [
     {"field_id": 30772438, "value": "High"},
     {"field_id": 30772441, "value": "Low"}
   ]}
   JSON
   ```

## Change an issue

```bash
gh issue edit NUMBER --type Task --add-label "needs decision" --remove-label "help wanted"
```

## Find issues

```bash
gh issue list --search 'type:Bug field.priority:High'
gh issue list --label "needs decision"
gh pr list --state merged --label "changes results"   # what changed the numbers
```

## Forks

Types, Priority and Effort belong to the Blood-Glucose-Control organisation, so a
fork doesn't have them. For an issue in a fork, name the fork with
`-R OWNER/REPO`.
