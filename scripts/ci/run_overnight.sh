#!/bin/bash
# Overnight CI agent — finds the first unfinished_ branch and runs the Claude agent on it.
# Skips branches with open PRs (awaiting review).
# Re-processes branches with closed/rejected PRs so the agent can address feedback.
# Designed to be called from cron. Wrap with caffeinate to prevent sleep.

set -e

REPO_DIR="/Users/hunter/work/projects/andes"
LOG_DIR="/Users/hunter/work/projects/andes/scripts/ci/logs"
LOG_FILE="${LOG_DIR}/overnight_$(date +%Y%m%d_%H%M%S).log"

mkdir -p "$LOG_DIR"

exec > >(tee -a "$LOG_FILE") 2>&1

echo "=== Overnight CI Agent: $(date) ==="

cd "$REPO_DIR"

# Fetch latest remote state
git fetch --all --prune

# Find first unfinished_ branch that does NOT have an open PR (alphabetical order)
BRANCH=""
while IFS= read -r candidate; do
  candidate=$(echo "$candidate" | xargs)
  [[ -z "$candidate" ]] && continue

  OPEN=$(gh pr list --head "$candidate" --state open --json number --jq 'length' 2>/dev/null || echo "0")
  if [[ "$OPEN" -gt 0 ]]; then
    echo "Skipping $candidate — open PR already exists."
    continue
  fi

  BRANCH="$candidate"
  break
done < <(git branch -r \
  | grep 'origin/unfinished_' \
  | sed 's|.*origin/||' \
  | sort)

if [[ -z "$BRANCH" ]]; then
  echo "No actionable unfinished_ branches found. Exiting."
  exit 0
fi

echo "Found branch: $BRANCH"

# Check for a previously rejected (closed) PR so the agent can read the feedback
REJECTED_PR=$(gh pr list --head "$BRANCH" --state closed \
  --json number,title \
  --jq 'map(select(.mergedAt == null)) | .[0].number' 2>/dev/null || echo "")

if [[ -n "$REJECTED_PR" && "$REJECTED_PR" != "null" ]]; then
  echo "Branch has a previously rejected PR (#${REJECTED_PR}) — agent will read feedback."
fi

# Check out the branch
git checkout "$BRANCH"
git pull origin "$BRANCH" --ff-only 2>/dev/null || true

# Overlay scripts/ci/ from main so old branches always have the latest agent scripts
git checkout origin/main -- scripts/ci/

# Verify TASK.md exists
if [[ ! -f TASK.md ]]; then
  echo "ERROR: No TASK.md on branch $BRANCH — skipping."
  git checkout -f main
  exit 1
fi

echo "TASK.md found. Starting Claude agent..."

# Configure git identity for commits
git config user.email "mccoy.hu@northeastern.edu"
git config user.name "Andes CI Agent"

# Pass rejected PR number to agent if applicable
REJECTED_PR_ENV=""
if [[ -n "$REJECTED_PR" && "$REJECTED_PR" != "null" ]]; then
  REJECTED_PR_ENV="REJECTED_PR=$REJECTED_PR"
fi

# Run the agent (uses local auth + HPC MCP — no API key needed)
env $REJECTED_PR_ENV claude --dangerously-skip-permissions \
  --model claude-opus-4-7 \
  -p "$(cat scripts/ci/agent_prompt.md)"

echo "=== Agent complete: $(date) ==="

# Return to main, discarding any uncommitted changes the agent left behind
git checkout -f main
