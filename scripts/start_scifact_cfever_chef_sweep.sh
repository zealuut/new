#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

LOG_DIR="outputs/launcher"
mkdir -p "$LOG_DIR"

for ENV_FILE in ".env.local" ".env" ".env.example"; do
  if [[ -f "$ENV_FILE" ]]; then
    key="$(awk -F= '/^RATIONALE_API_KEY=/{sub(/^[^=]*=/,""); gsub(/^["'"'"']|["'"'"']$/,""); print; exit}' "$ENV_FILE")"
    if [[ -n "$key" ]]; then
      export RATIONALE_API_KEY="$key"
      break
    fi
  fi
done

if [[ -z "${RATIONALE_API_KEY:-}" ]]; then
  echo "Missing RATIONALE_API_KEY." >&2
  exit 1
fi

wait_for_gpu() {
  while true; do
    used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1 | tr -d ' ')"
    if [[ -z "$used" ]]; then
      sleep 60
      continue
    fi
    if (( used < 1024 )); then
      return 0
    fi
    sleep 120
  done
}

run_one() {
  local dataset="$1"
  local log_path="$LOG_DIR/${dataset}_binary_v1_full_chain.log"
  {
    echo "[$(date '+%F %T')] starting dataset: $dataset"
    bash "scripts/run_binary_reasoning_experiment.sh" "$dataset"
    echo "[$(date '+%F %T')] finished dataset: $dataset"
  } >>"$log_path" 2>&1
}

launcher_log="$LOG_DIR/scifact_cfever_chef_sweep_launcher.log"
runner_script="$LOG_DIR/scifact_cfever_chef_sweep_runner.sh"
cat >"$runner_script" <<EOF
#!/usr/bin/env bash
set -euo pipefail
cd "$REPO_ROOT"
export RATIONALE_API_KEY='$RATIONALE_API_KEY'
LOG_DIR='$LOG_DIR'

$(declare -f wait_for_gpu)
$(declare -f run_one)

echo "[\$(date '+%F %T')] launcher started"
wait_for_gpu
for dataset in scifact cfever chef; do
  if run_one "\$dataset"; then
    echo "[\$(date '+%F %T')] dataset succeeded: \$dataset"
  else
    echo "[\$(date '+%F %T')] dataset failed: \$dataset"
  fi
done
echo "[\$(date '+%F %T')] launcher finished"
EOF
chmod +x "$runner_script"

launcher_pid="$(
python3 - <<PY
import os
import subprocess

runner = r"""$runner_script"""
log_path = r"""$launcher_log"""
with open(log_path, "a", encoding="utf-8") as log_handle:
    process = subprocess.Popen(
        ["bash", runner],
        stdin=subprocess.DEVNULL,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        close_fds=True,
    )
print(process.pid)
PY
)"
echo "$launcher_pid" > "$LOG_DIR/scifact_cfever_chef_sweep_launcher.pid"
echo "Launcher PID: $(cat "$LOG_DIR/scifact_cfever_chef_sweep_launcher.pid")"
echo "Launcher log: $launcher_log"
