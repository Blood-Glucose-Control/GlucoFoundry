---
name: github-api-fallback
description: Fallback for creating PRs and replying to/resolving PR review threads via the GitHub API when editor PR tools fail (for example "Head sha can't be blank" or "No commits between").
---

# GitHub API fallback

Use only when the editor's PR/review tools fail. Confirm the branch is pushed
first (`git push -u origin <branch>`).

## Token handling (hard rule)

Read the stored git credential into a shell variable and never print, log,
echo, or commit it:

```bash
TOKEN=$(printf 'protocol=https\nhost=github.com\n\n' | git credential fill | sed -n 's/^password=//p')
```

Run the API call in the same command as the assignment; don't pass the token
on a command line that gets echoed. Use `-sS` and print only the fields you need.

## Create a pull request (REST)

```bash
curl -sS -X POST "https://api.github.com/repos/<owner>/<repo>/pulls" \
  -H "Authorization: token $TOKEN" -H "Accept: application/vnd.github+json" \
  -d "$(jq -n --arg t "<title>" --arg h "<branch>" --arg b "main" --rawfile body /tmp/pr_body.md \
        '{title:$t, head:$h, base:$b, body:$body}')" | jq -r '.html_url // .message'
```

## List unresolved review threads (GraphQL)

Paginates until `hasNextPage` is false so unresolved threads on later pages
aren't missed; stops and prints `errors` if the query fails.

```bash
Q='query($o:String!,$r:String!,$n:Int!,$c:String){repository(owner:$o,name:$r){pullRequest(number:$n){reviewThreads(first:100,after:$c){pageInfo{hasNextPage endCursor} nodes{id isResolved path line comments(first:1){nodes{body}}}}}}}'
CURSOR=null
while :; do
  RESP=$(jq -n --arg q "$Q" --arg o "<owner>" --arg r "<repo>" --argjson n <number> --argjson c "$CURSOR" \
           '{query:$q, variables:{o:$o,r:$r,n:$n,c:$c}}' \
         | curl -sS https://api.github.com/graphql -H "Authorization: bearer $TOKEN" -d @-)
  if jq -e '.errors' <<<"$RESP" >/dev/null; then jq '.errors' <<<"$RESP"; break; fi
  jq '.data.repository.pullRequest.reviewThreads.nodes[] | select(.isResolved|not) | {id, path, line, body: .comments.nodes[0].body}' <<<"$RESP"
  jq -e '.data.repository.pullRequest.reviewThreads.pageInfo.hasNextPage' <<<"$RESP" >/dev/null || break
  CURSOR=$(jq '.data.repository.pullRequest.reviewThreads.pageInfo.endCursor' <<<"$RESP")
done
```

## Reply to and resolve a thread (GraphQL)

```bash
# reply
jq -n --arg id "<threadId>" --arg b "<reply>" \
  '{query:"mutation($id:ID!,$b:String!){addPullRequestReviewThreadReply(input:{pullRequestReviewThreadId:$id,body:$b}){comment{url}}}", variables:{id:$id,b:$b}}' \
  | curl -sS https://api.github.com/graphql -H "Authorization: bearer $TOKEN" -d @- | jq 'if .errors then .errors else .data end'

# resolve
jq -n --arg id "<threadId>" \
  '{query:"mutation($id:ID!){resolveReviewThread(input:{threadId:$id}){thread{isResolved}}}", variables:{id:$id}}' \
  | curl -sS https://api.github.com/graphql -H "Authorization: bearer $TOKEN" -d @- | jq 'if .errors then .errors else .data end'
```
