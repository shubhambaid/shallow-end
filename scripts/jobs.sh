#!/usr/bin/env bash
# Job supervisor on the Mac. A job is registered by `scripts/remote.sh run NAME -- CMD`: its command is in
# ~/shallowend/jobs/NAME/cmd and its code in the immutable snapshot ~/shallowend/snap/NAME.
#
#   jobs.sh launch NAME     start NAME in tmux unless its session is alive
#   jobs.sh tick            relaunch every unfinished job whose session is gone (launchd: at login and every 5 min)
#   jobs.sh status          one line per job
#   jobs.sh forget NAME     stop supervising NAME and kill its session (by exact name, never pkill)
#   jobs.sh install-agent   install and load the LaunchAgent
#
# Recovery model: every job is resumable (runners skip configs whose result exists, downloads resume, exports are
# atomic), so relaunching after a crash, reboot or network loss continues where it stopped. A job that exits 0 gets
# a `done` marker; a failing job is retried up to MAX_ATTEMPTS times, then marked `gave_up`.
# After a power cut the Mac restarts by itself (pmset autorestart 1), but FileVault holds the boot until a login;
# the LaunchAgent then runs `tick` at login.
set -uo pipefail
export PATH=/opt/homebrew/bin:$HOME/.local/bin:/usr/bin:/bin:/usr/sbin:/sbin
ROOT="${SHALLOWEND_ROOT:-$HOME/shallowend}"
JOBS="$ROOT/jobs"
SELF="$ROOT/repo/scripts/jobs.sh"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-6}"
LABEL="com.alethiclabs.shallowend.supervisor"
mkdir -p "$JOBS" "$ROOT/logs"

log() { echo "$(date -u +%FT%TZ) $*" >> "$ROOT/logs/supervisor.log"; }
alive() { tmux has-session -t "=$1" 2>/dev/null; }

launch() {
  local name="$1" dir="$JOBS/$1"
  [ -f "$dir/cmd" ] || { echo "no job $name"; return 1; }
  alive "$name" && return 0
  local n=$(( $(cat "$dir/attempts" 2>/dev/null || echo 0) + 1 ))
  echo "$n" > "$dir/attempts"
  tmux new-session -d -s "$name" "bash '$SELF' _run '$name'"
  log "launched $name (attempt $n)"
}

_run() {  # runs inside the tmux session
  local name="$1" dir="$JOBS/$1" snap="$ROOT/snap/$1" rc
  export SHALLOWEND_ROOT="$ROOT" UV_PROJECT_ENVIRONMENT="$ROOT/venv" HF_HOME="$ROOT/hf" TORCH_HOME="$ROOT/torch"
  export PYTHONUNBUFFERED=1 SHALLOWEND_SHARED="$ROOT/repo" PATH="$ROOT/venv/bin:$PATH"
  cd "$snap" || { log "$name: snapshot missing"; exit 1; }
  {
    echo "START $(date -u +%FT%TZ) rev $(cat REVISION) attempt $(cat "$dir/attempts")"
    caffeinate -is bash -c "$(cat "$dir/cmd")"
    rc=$?
    echo "EXIT=$rc $(date -u +%FT%TZ)"
  } >> "$ROOT/logs/$name.log" 2>&1
  if [ "$rc" -eq 0 ]; then touch "$dir/done"; log "$name done"; else echo "$rc" > "$dir/last_exit"; log "$name exit $rc"; fi
}

tick() {
  local d name a
  for d in "$JOBS"/*/; do
    [ -d "$d" ] || continue
    name="$(basename "$d")"
    if [ -f "$d/done" ] || [ -f "$d/gave_up" ] || [ -f "$d/held" ]; then continue; fi
    alive "$name" && continue
    a=$(cat "$d/attempts" 2>/dev/null || echo 0)
    if [ "$a" -ge "$MAX_ATTEMPTS" ]; then touch "$d/gave_up"; log "$name gave up after $a attempts"; continue; fi
    launch "$name"
  done
}

status() {
  local d name st
  for d in "$JOBS"/*/; do
    [ -d "$d" ] || continue
    name="$(basename "$d")"
    if [ -f "$d/done" ]; then st=done; elif [ -f "$d/gave_up" ]; then st=GAVE_UP; elif [ -f "$d/held" ]; then st=held
    elif alive "$name"; then st=running; else st=waiting-for-tick; fi
    printf '%-18s %-16s attempts=%s last_exit=%s\n' "$name" "$st" "$(cat "$d/attempts" 2>/dev/null || echo 0)" \
      "$(cat "$d/last_exit" 2>/dev/null || echo -)"
  done
}

forget() {
  touch "$JOBS/$1/held"
  tmux kill-session -t "=$1" 2>/dev/null
  log "forgot $1"
}

install_agent() {
  local plist="$HOME/Library/LaunchAgents/$LABEL.plist"
  cat > "$plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$LABEL</string>
  <key>ProgramArguments</key><array><string>/bin/bash</string><string>$SELF</string><string>tick</string></array>
  <key>RunAtLoad</key><true/>
  <key>StartInterval</key><integer>300</integer>
  <key>AbandonProcessGroup</key><true/>
  <key>StandardOutPath</key><string>$ROOT/logs/supervisor.out</string>
  <key>StandardErrorPath</key><string>$ROOT/logs/supervisor.out</string>
</dict>
</plist>
EOF
  launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null
  launchctl bootstrap "gui/$(id -u)" "$plist" && echo "loaded $LABEL"
}

cmd="${1:-status}"; shift || true
case "$cmd" in
  launch) launch "$1" ;;
  _run) _run "$1" ;;
  tick) tick ;;
  status) status ;;
  forget) forget "$1" ;;
  install-agent) install_agent ;;
  *) sed -n '2,10p' "$0"; exit 1 ;;
esac
