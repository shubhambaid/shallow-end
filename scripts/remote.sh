#!/usr/bin/env bash
# Run a command on the Mac mini inside a named tmux session, logging to ~/shallowend/logs.
#   scripts/remote.sh sync                      copy repo code (not results/models/data) to the Mac
#   scripts/remote.sh run NAME -- CMD...        sync, then run CMD in tmux session NAME (cwd = remote repo)
#   scripts/remote.sh sh CMD...                 run CMD directly over ssh (cwd = remote repo)
#   scripts/remote.sh tail NAME [N]             show the last N lines of NAME's log
#   scripts/remote.sh ls                        list tmux sessions
#   scripts/remote.sh status                    supervised jobs (done / running / waiting / gave up)
#   scripts/remote.sh forget NAME               stop supervising NAME and kill its session
set -euo pipefail
# user@host of the Mac: $SHALLOWEND_REMOTE, else the first line of the untracked .remote file at the repo root.
REMOTE="${SHALLOWEND_REMOTE:-$(head -n1 "$(cd "$(dirname "$0")/.." && pwd)/.remote" 2>/dev/null)}"
[ -n "$REMOTE" ] || { echo "set SHALLOWEND_REMOTE=user@host or write it to .remote" >&2; exit 1; }
ROOT="${SHALLOWEND_REMOTE_ROOT:-shallowend}"          # relative to remote $HOME
HERE="$(cd "$(dirname "$0")/.." && pwd)"
ENV='export PATH=/opt/homebrew/bin:$HOME/.local/bin:$PATH; export SHALLOWEND_ROOT=$HOME/'"$ROOT"';
export UV_PROJECT_ENVIRONMENT=$SHALLOWEND_ROOT/venv; export HF_HOME=$SHALLOWEND_ROOT/hf;
export TORCH_HOME=$SHALLOWEND_ROOT/torch; export PYTHONUNBUFFERED=1;
[ -f $SHALLOWEND_ROOT/venv/bin/activate ] && . $SHALLOWEND_ROOT/venv/bin/activate;'

sync_code() {
  ssh "$REMOTE" "mkdir -p $ROOT/repo $ROOT/logs"
  rsync -az --delete \
    --exclude .git --exclude results/ --exclude site/node_modules --exclude site/dist \
    --exclude .venv --exclude __pycache__ --exclude REVISION --exclude 'assets/media/' --filter 'P configs/splits/' \
    "$HERE/" "$REMOTE:$ROOT/repo/"
  # Results are produced against this commit; uncommitted changes to code are flagged.
  local rev; rev="$(git -C "$HERE" rev-parse --verify -q HEAD || echo uncommitted)"
  [ -z "$(git -C "$HERE" status --porcelain -- shallowend configs scripts pyproject.toml uv.lock)" ] || rev="$rev-dirty"
  ssh "$REMOTE" "echo $rev > $ROOT/repo/REVISION; mkdir -p $ROOT/repo/results"
}

cmd="${1:-}"; shift || true
case "$cmd" in
  sync) sync_code ;;
  run)
    name="$1"; shift; [[ "${1:-}" == "--" ]] && shift
    sync_code
    q=$(printf '%q ' "$@")
    # The job runs from an immutable snapshot of the code (snap/NAME, own REVISION), so later syncs cannot change
    # the code or the commit stamp of a running queue. Results and generated splits go to the shared repo/.
    # It is registered with the supervisor (scripts/jobs.sh), which relaunches it after a crash or reboot.
    printf '%s\n' "$q" | ssh "$REMOTE" "$ENV set -e; tmux has-session -t '=$name' 2>/dev/null && { echo session $name is still running; exit 1; }; \
      snap=\$SHALLOWEND_ROOT/snap/$name; job=\$SHALLOWEND_ROOT/jobs/$name; rm -rf \$snap \$job; mkdir -p \$snap \$job; \
      rsync -a --exclude results/ \$SHALLOWEND_ROOT/repo/ \$snap/; cat > \$job/cmd; \
      bash \$SHALLOWEND_ROOT/repo/scripts/jobs.sh launch $name; echo registered and started $name, log: ~/$ROOT/logs/$name.log"
    ;;
  status) ssh "$REMOTE" "bash $ROOT/repo/scripts/jobs.sh status" ;;
  forget) ssh "$REMOTE" "bash $ROOT/repo/scripts/jobs.sh forget $1" ;;
  sh) ssh "$REMOTE" "$ENV cd \$SHALLOWEND_ROOT/repo 2>/dev/null || cd \$SHALLOWEND_ROOT; $*" ;;
  tail) ssh "$REMOTE" "tail -n ${2:-30} $ROOT/logs/$1.log" ;;
  ls) ssh "$REMOTE" "$ENV tmux ls" ;;
  *) sed -n '2,10p' "$0"; exit 1 ;;
esac
