# Instructions for Claude in GlucoFoundry

## Issues and pull requests

Set the type, priority, effort and labels when you open an issue, not later.

**Type** (one)

- `Bug`: something fails or gives a wrong result
- `Feature`: a new capability, including a dataset loader
- `Task`: anything else (cleanup, docs, CI, audits, scoping a dataset)

**Priority**

- `Urgent`: stops current work. Ask the user before setting it.
- `High`: makes data or results wrong, or blocks a study run
- `Medium`: planned work, or a bug with a workaround
- `Low`: worth doing, but nothing depends on it

Don't change a priority that is already set. If it looks wrong, say why and ask.

**Effort**

- `Low`: one small pull request
- `Medium`: one large pull request, or a few small ones
- `High`: a series of pull requests

**Labels**

- At least one area: `data`, `models`, `experiments`, `infrastructure`,
  `documentation`, `tests`
- `changes results`: the fix alters processed data or model outputs, so something
  has to be rebuilt or rerun. Use it on the issue and on the pull request.
- `needs decision`: needs a decision or data access before work can start. Remove
  it once that is settled.
- `help wanted`: free for someone else to take. Remove it when a pull request
  opens.
- `clean up`: removes or simplifies code without adding anything
- Don't put `bug` or `enhancement` on an issue. The type says it.

**Pull requests** have no type or priority. When you open one, add the issue's
area labels, `changes results` if it applies, and one of `bug`, `enhancement`,
`clean up` or `documentation`.

### Commands

```bash
gh issue create --title "..." --body-file body.md --type Bug --label "data,changes results"
gh pr create --title "..." --body-file body.md --label "data,bug,changes results"
```

`gh issue create` and `gh issue edit` have no option for Priority or Effort. Set
them right after creating the issue. Fields left out of the call keep their value.

```bash
# 30772438 is Priority, 30772441 is Effort
gh api -X POST 'repos/{owner}/{repo}/issues/NUMBER/issue-field-values' --input - <<'JSON'
{"issue_field_values": [
  {"field_id": 30772438, "value": "High"},
  {"field_id": 30772441, "value": "Low"}
]}
JSON
```

To list issues by type and priority:

```bash
gh issue list --search 'type:Bug field.priority:High'
```
