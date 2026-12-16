#!/usr/bin/env bash
# Used by .github/workflows/nightly-publish.yml after scripts/nightly.mjs.
#   nightly-merge.sh merge      commit, open a pull request into master, squash-merge it
#   nightly-merge.sh keep-open  commit and open a pull request, but leave it open (a check failed)
# Needs GH_TOKEN, REPO, DATE; COURSE and DIGEST are used in titles.
set -euo pipefail
mode="$1"
cd "$(git rev-parse --show-toplevel)"

git config user.name 'github-actions[bot]'
git config user.email '41898282+github-actions[bot]@users.noreply.github.com'

if [ -n "${COURSE:-}" ]; then
  msg="content: $DATE course \"$COURSE\" + daily digest"
  title="Daily content $DATE: $COURSE"
else
  msg="content: $DATE daily digest (course queue empty)"
  title="Daily content $DATE: digest only"
fi
[ "$mode" = keep-open ] && title="[check failed] $title"

branch="content/$DATE"
git checkout -B "$branch"
git add -A academy-web/content
if git diff --cached --quiet; then
  echo "Nothing to commit."
  exit 0
fi
git commit -q -m "$msg"
# The branch belongs to this workflow, so replacing an older attempt is fine.
git push -q --force origin "$branch"

body=$(printf 'Published by the nightly workflow (run %s).\n\n- Course: %s\n- Digest: %s\n\nValidation, build and page export: %s.' \
  "$GITHUB_SERVER_URL/$REPO/actions/runs/$GITHUB_RUN_ID" "${COURSE:-none, queue empty}" "${DIGEST:-}" \
  "$([ "$mode" = merge ] && echo passed || echo FAILED, see the run log)")

existing=$(gh api "repos/$REPO/pulls?state=open&head=${REPO%%/*}:$branch" --jq '.[0].number // empty')
if [ -n "$existing" ]; then
  pr="$existing"
  gh api -X PATCH "repos/$REPO/pulls/$pr" -f title="$title" -f body="$body" >/dev/null
else
  # On an error gh prints the error JSON to stdout, so keep only a plain PR number.
  if ! pr=$(gh api -X POST "repos/$REPO/pulls" -f title="$title" -f head="$branch" -f base=master -f body="$body" --jq .number 2>/tmp/pr-err); then
    echo "$pr" >> /tmp/pr-err
    pr=""
  fi
fi
[[ "${pr:-}" =~ ^[0-9]+$ ]] || pr=""

if [ "$mode" = keep-open ]; then
  if [ -n "$pr" ]; then echo "Left pull request #$pr open for a fix."; else echo "Could not open a pull request: $(cat /tmp/pr-err 2>/dev/null)"; fi
  exit 0
fi

if [ -n "$pr" ]; then
  gh api -X PUT "repos/$REPO/pulls/$pr/merge" -f merge_method=squash -f commit_title="$msg (#$pr)" >/dev/null
  git push -q origin --delete "$branch" || true
  echo "Merged pull request #$pr." | tee -a "$GITHUB_STEP_SUMMARY"
else
  # Pull requests from Actions are off in the repo settings: publish with a direct commit instead.
  echo "Could not open a pull request ($(cat /tmp/pr-err 2>/dev/null)); pushing the commit to master directly."
  git push -q origin "HEAD:master"
  git push -q origin --delete "$branch" || true
  echo "Pushed to master directly (pull requests from Actions are turned off in the repo settings)." | tee -a "$GITHUB_STEP_SUMMARY"
fi
