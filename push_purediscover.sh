#!/usr/bin/env bash
# push_purediscover.sh
#
# Commits and pushes the local work in the purediscover repo, including files
# that .gitignore currently hides, while never touching:
#   data/  datasets/  outputs/  snapshots/  .cache/
#   *.pkl *.zip *.gz *.bak *.log *.pid and any other binary blob
#
# Included: .py .md .json .jsonl .csv .txt .tex .pdf .toml .yaml .yml .sh .cfg .in .ipynb
#   (so code, docs, text results and paper PDFs go up; pkl/zip/gz stay down)
#
# Usage:
#   ./push_purediscover.sh                       # dry run: show what would go
#   ./push_purediscover.sh --yes                 # actually commit + push
#   ./push_purediscover.sh --yes --update-gitignore   # also stop git status noise
#   ./push_purediscover.sh /path/to/repo --yes
#   ./push_purediscover.sh --yes --skip 'purediscover/*.pdf' --skip '*.jsonl'
#       (--skip takes a glob, matched against the full path and the basename;
#        repeat it as often as you like)
#
# It never force-pushes and never deletes anything.

set -euo pipefail

REPO=""
DO_IT=0
UPDATE_IGNORE=0
ALLOW_SECRETS=0
SKIPS=()
BRANCH=""
MAX_MB=20
REMOTE="origin"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --yes|-y) DO_IT=1; shift ;;
    --update-gitignore) UPDATE_IGNORE=1; shift ;;
    --allow-secrets) ALLOW_SECRETS=1; shift ;;
    --branch) BRANCH="$2"; shift 2 ;;
    --remote) REMOTE="$2"; shift 2 ;;
    --max-mb) MAX_MB="$2"; shift 2 ;;
    --skip) SKIPS+=("$2"); shift 2 ;;
    -h|--help) sed -n '2,25p' "$0"; exit 0 ;;
    -*) echo "unknown flag: $1" >&2; exit 2 ;;
    *) REPO="$1"; shift ;;
  esac
done

REPO="${REPO:-/root/projects/genesis/purediscover}"

say() { printf '%s\n' "$*"; }
hr()  { printf '%s\n' "------------------------------------------------------------"; }

# ---------- 0. sanity ----------
[[ -d "$REPO" ]] || { echo "no such directory: $REPO" >&2; exit 1; }
cd "$REPO"
git rev-parse --is-inside-work-tree >/dev/null 2>&1 || {
  echo "$REPO is not a git repo. If it should be, run: git init && git remote add $REMOTE <url>" >&2
  exit 1
}
[[ -n "$(git config user.email || true)" ]] || {
  echo "git user.email is not set. Run: git config user.email you@example.com" >&2
  exit 1
}

BRANCH="${BRANCH:-$(git symbolic-ref --quiet --short HEAD 2>/dev/null || echo main)}"
say "repo:    $REPO"
say "branch:  $BRANCH"
say "remote:  $REMOTE -> $(git remote get-url "$REMOTE" 2>/dev/null || echo '(MISSING)')"
git remote get-url "$REMOTE" >/dev/null 2>&1 || { echo "remote '$REMOTE' is not configured" >&2; exit 1; }

# warn if remote has commits we do not
git fetch --quiet "$REMOTE" "$BRANCH" 2>/dev/null || say "note: could not fetch $REMOTE/$BRANCH (offline?)"
if git rev-parse --verify --quiet "$REMOTE/$BRANCH" >/dev/null; then
  behind=$(git rev-list --count "HEAD..$REMOTE/$BRANCH" 2>/dev/null || echo 0)
  [[ "$behind" != "0" ]] && say "note: you are $behind commit(s) behind $REMOTE/$BRANCH — push may be rejected; pull --rebase first."
fi

# ---------- 1. collect candidates ----------
cand=()
skipped_big=()
while IFS= read -r -d '' f; do
  rel="${f#./}"
  case "$rel" in
    data/*|datasets/*|outputs/*|snapshots/*|.cache/*|.git/*|.venv/*|venv/*|purediscover.egg-info/*) continue ;;
    */__pycache__/*|*/.pytest_cache/*|*/.mypy_cache/*) continue ;;
  esac
  base="${rel##*/}"
  case "$base" in *.bak|*.orig|*~|*.pkl|*.pickle|*.zip|*.gz|*.tgz|*.tar|*.pid|*.out) continue ;; esac
  skipme=0
  for pat in "${SKIPS[@]:-}"; do
    [[ -z "$pat" ]] && continue
    case "$rel" in $pat) skipme=1; break ;; esac
    case "$base" in $pat) skipme=1; break ;; esac
  done
  (( skipme == 1 )) && continue
  ext=".${base##*.}"
  ext="$(printf '%s' "$ext" | tr '[:upper:]' '[:lower:]')"
  case "$ext" in
    .py|.md|.json|.jsonl|.csv|.txt|.tex|.pdf|.toml|.yaml|.yml|.sh|.cfg|.in|.ipynb) ;;
    *) continue ;;
  esac
  kb=$(du -k -- "$rel" | cut -f1)
  if (( kb > MAX_MB * 1024 )); then
    skipped_big+=("$rel ($(( kb / 1024 )) MB)")
    continue
  fi
  cand+=("$rel")
done < <(find . -type f -not -path './.git/*' -print0)

# untracked or modified files that git already sees
declare -A wanted=() added=()
for c in "${cand[@]}"; do wanted["$c"]=1; done
to_add=()
while IFS= read -r -d '' rel; do
  if [[ -n "${wanted[$rel]:-}" ]]; then to_add+=("$rel"); added["$rel"]=1; fi
done < <(git ls-files -z -o -m --exclude-standard)

# plus the ignored-but-wanted files, force-added later; skip ones already tracked
for c in "${cand[@]}"; do
  [[ -n "${added[$c]:-}" ]] && continue
  git ls-files --error-unmatch -- "$c" >/dev/null 2>&1 && continue
  to_add+=("$c")
done

(( ${#to_add[@]} > 0 )) || { say "nothing to add — working tree already matches the remote."; exit 0; }

total_kb=0
for f in "${to_add[@]}"; do total_kb=$(( total_kb + $(du -k -- "$f" | cut -f1) )); done

# ---------- 2. secret scan ----------
secret_hits=()
for f in "${to_add[@]}"; do
  case "$f" in *.py|*.md|*.json|*.jsonl|*.yaml|*.yml|*.sh|*.txt|*.toml|*.cfg|*.in|*.tex|*.csv) ;; *) continue ;; esac
  hits=$(grep -nE 'gsk_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|AKIA[0-9A-Z]{16}|BEGIN [A-Z ]*PRIVATE KEY' -- "$f" 2>/dev/null || true)
  [[ -n "$hits" ]] && secret_hits+=("$f: $(printf '%s' "$hits" | sed -n '1,3p' | tr '\n' ' ')")
done

# ---------- 3. report ----------
hr
say "files to commit: ${#to_add[@]}   (~$(( total_kb / 1024 )) MB)"
(( ${#skipped_big[@]} > 0 )) && say "skipped as too large (>${MAX_MB} MB): ${#skipped_big[@]}"
for s in "${skipped_big[@]:-}"; do [[ -n "$s" ]] && say "   $s"; done
hr
say "largest 10:"
for f in "${to_add[@]}"; do printf '%8s  %s\n' "$(du -h --apparent-size -- "$f" | cut -f1)" "$f"; done \
  | sort -rh | sed -n '1,10p'
hr
say "by area:"
for f in "${to_add[@]}"; do case "$f" in */*) printf '%s\n' "${f%%/*}";; *) printf '%s\n' "(repo root)";; esac; done | sort | uniq -c | sort -rn
hr

if (( ${#secret_hits[@]} > 0 )); then
  say "POSSIBLE SECRETS FOUND — not pushing:"
  for s in "${secret_hits[@]}"; do say "   $s"; done
  say ""
  say "Remove the key from those files (use an env var), then re-run."
  (( ALLOW_SECRETS == 1 )) || exit 3
  say "--allow-secrets given: continuing anyway."
  hr
fi

# anything already staged that we must not push
bad=$(git diff --cached --name-only | grep -E '^(data|datasets|outputs|snapshots)/' || true)
if [[ -n "$bad" ]]; then
  say "you already have files staged under data/ datasets/ outputs/ snapshots/:"
  printf '%s\n' "$bad" | sed -n '1,20p'
  say "unstage them first:  git restore --staged <path>"
  exit 4
fi

if (( DO_IT == 0 )); then
  say "DRY RUN. Nothing committed. Re-run with --yes to commit and push."
  exit 0
fi

# ---------- 4. commit + push ----------
if (( UPDATE_IGNORE == 1 )); then
  if ! grep -q '^# --- purediscover push policy ---' .gitignore 2>/dev/null; then
    cat >> .gitignore <<'EOF'

# --- purediscover push policy ---
data/
datasets/
outputs/
snapshots/
*.pkl
*.pickle
*.zip
*.zip?*
*.gz
*.tgz
*.bak
*.pid
EOF
    say "appended exclusion block to .gitignore"
  fi
fi

git add -f -- "${to_add[@]}"

staged=$(git diff --cached --name-only | wc -l)
say "staged: $staged file(s)"
git diff --cached --name-only | sed -n '1,40p'
(( staged > 40 )) && say "... and $(( staged - 40 )) more"

git commit -q -F - <<EOF
Sync local work: quantum_scientist, quantum_frontier_ext, discovery, audit, paper drafts

Includes work that was local-only:
- purediscover/quantum_scientist/ (core, agenda, datasets, data_pull,
  eliasberg_pull, lit_check, methods, methods_llm, baselines, retro, meta,
  llm/{groq_client,grammar_proposer,experiment_designer})
- purediscover/quantum_frontier_ext/ (21 modules)
- purediscover/discovery/ (17 modules: alpha2f, epw, mcmillan, matrix_loop, ...)
- daemon, scheduler, memory, meta, agenda, verify, self_check, retro,
  quantum_grammar, quantum_laws, closed_loop_tracked, experiment_design_cal
- audit/ scripts, results/final/ paper drafts and tables

Excluded on purpose: data/, datasets/, outputs/, snapshots/ and binary
artifacts (*.pkl, *.zip, *.gz).
EOF
say "committed: $(git rev-parse --short HEAD)"

git push "$REMOTE" "HEAD:$BRANCH"
say "pushed to $REMOTE/$BRANCH"
