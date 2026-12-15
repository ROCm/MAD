#!/bin/bash
# Poll GPU VRAM; when every GPU is below 50%, rerun tier 4 (foreground), at most 8 hours.
cd /home/ysha/MAD
end=$(( $(date +%s) + 8*3600 ))
while [ $(date +%s) -lt $end ]; do
  mx=$(rocm-smi --showmemuse 2>/dev/null | grep "VRAM%" | awk '{print $NF}' | sort -n | tail -1)
  echo "$(date +%H:%M:%S) max_vram=${mx}%"
  if [ -n "$mx" ] && [ "$mx" -lt 50 ]; then
    echo "GPUs free, starting tier 4"
    CLAUDE_EXTRA_ARGS="--permission-mode bypassPermissions" python3 docs/blog/transcripts/17-rerun-2026-12-15/run_session.py t4-03-optimize-execute-foreground
    exit 0
  fi
  sleep 300
done
echo "gave up after 8h"
