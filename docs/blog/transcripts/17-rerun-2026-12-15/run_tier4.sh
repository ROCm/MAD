#!/bin/bash
# Download the public FastWAM weights, then run the tier-4 mad-optimize prompt
# in one foreground Claude session. The session itself is detached by the caller.
set -euo pipefail
cd /home/ysha/Public/MAD
export PATH="$HOME/.local/bin:/opt/rocm/bin:$PATH"
unset HF_TOKEN MAD_SECRETS_HFTOKEN HUGGING_FACE_HUB_TOKEN || true

echo "tier4: downloading checkpoints"
/home/ysha/fam_cache/.dl-venv/bin/python /home/ysha/fam_cache/prefetch.py

echo "tier4: waiting for free GPUs"
end=$(( $(date +%s) + 6*3600 ))
while true; do
  mx=$(rocm-smi --showmemuse 2>/dev/null | grep "VRAM%" | awk '{print $NF}' | sort -n | tail -1)
  echo "tier4: $(date +%H:%M:%S) max_vram=${mx:-unknown}%"
  if [ -n "${mx:-}" ] && [ "$mx" -lt 50 ]; then
    break
  fi
  if [ "$(date +%s)" -ge "$end" ]; then
    echo "tier4: gave up waiting for GPUs"
    exit 1
  fi
  sleep 300
done

echo "tier4: starting mad-optimize"
out=docs/blog/transcripts/17-rerun-2026-12-15/outputs/t4-04-optimize-execute-foreground.json
prompt=docs/blog/transcripts/17-rerun-2026-12-15/prompts/t4-04-optimize-execute-foreground.txt
set +e
claude -p --output-format json --allowedTools=Workflow --permission-mode bypassPermissions \
  < "$prompt" > "$out"
code=$?
set -e
echo "tier4: claude exit=$code bytes=$(wc -c < "$out")"
exit "$code"
