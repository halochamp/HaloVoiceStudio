#!/bin/bash
# AudioStudio downloader (ACE-Step 1.5 official weights, MIT): same curl/resume/sha256 logic as dl_watchdog_h3.sh.
# manifest_audio.txt rows are repo|path|size|sha256-or-"-"|absolute destination (sizes/hashes from the HF API).
# Run:  nohup caffeinate -i bash dl_watchdog_audio.sh >> watchdog_audio.out 2>&1 &
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; M="${HALO_MODELS_DIR:-$HOME/Models}/AudioStudio"; LOG="$DIR/download_audio.log"; MAN="$(mktemp -t halo_manifest)"; sed "s#|~/#|$HOME/#g" "$DIR/manifest_audio.txt" > "$MAN"  # manifest paths are ~/... (portable)
CSV="$DIR/progress_audio.csv"; STATUS="$DIR/status_audio.json"
MAX_REAL_FAILURES=50
fsize() { stat -f %z "$1" 2>/dev/null || echo 0; }
total_bytes() { awk -F'|' '{s+=$3} END {print s+0}' "$MAN"; }
done_bytes() { local s=0 line f; while IFS='|' read -r repo p sz h f; do if [ -f "$f" ]; then s=$((s+$(fsize "$f"))); else s=$((s+$(fsize "$f.part"))); fi; done < "$MAN"; echo $s; }
write_status() { printf '{"state":"%s","real_failures":%s,"file":"%s","done_bytes":%s,"total_bytes":%s,"ts":"%s"}\n' "$1" "$2" "$3" "$(done_bytes)" "$TOTAL" "$(date '+%F %T')" > "$STATUS"; }
TOTAL=$(total_bytes)
[ -f "$CSV" ] || echo "iso_time,done_bytes,total_bytes,real_failures" > "$CSV"
rm -f "$DIR/DONE_audio" "$DIR/FAILED_audio"; echo $$ > "$DIR/watchdog_audio.pid"
fails=0
while IFS='|' read -r repo p sz h f; do
  name="$repo"; mkdir -p "$(dirname "$f")"
  [ "$(fsize "$f")" = "$sz" ] && continue
  rm -f "$f"   # a final-named file of the wrong size is not trusted
  while [ "$(fsize "$f.part")" -lt "$sz" ]; do
    write_status downloading "$fails" "$name/$p"
    echo "[$(date '+%F %T')] curl $name/$p from $(fsize "$f.part") / $sz (real_failures=$fails)" >> "$LOG"
    t0=$(date +%s); before=$(fsize "$f.part")
    curl -sS -L -C - --connect-timeout 20 --speed-limit 2000 --speed-time 90 \
         --retry 1000 --retry-all-errors --retry-delay 3 --retry-max-time 0 \
         -o "$f.part" "https://huggingface.co/$repo/resolve/main/$p" >> "$LOG" 2>&1 &
    CP=$!
    while kill -0 $CP 2>/dev/null; do
      sleep 30; write_status downloading "$fails" "$name/$p"
      echo "$(date '+%F %T'),$(done_bytes),$TOTAL,$fails" >> "$CSV"
    done
    wait $CP; rc=$?
    echo "[$(date '+%F %T')] curl exit $rc for $name/$p, now $(fsize "$f.part")" >> "$LOG"
    # an exit that moved no bytes within 60 s is a real failure; slow / DNS-blip exits that made progress are not
    if [ "$(fsize "$f.part")" -le "$before" ] && [ $(( $(date +%s) - t0 )) -lt 60 ]; then
      fails=$((fails+1)); sleep 15
      if [ "$fails" -gt "$MAX_REAL_FAILURES" ]; then write_status failed "$fails" "$name/$p"; date '+%F %T' > "$DIR/FAILED_audio"; exit 1; fi
    fi
    [ "$(fsize "$f.part")" -gt "$sz" ] && { echo "[$(date '+%F %T')] $name/$p larger than expected -> deleting partial" >> "$LOG"; rm -f "$f.part"; }
  done
  if [ "$h" != "-" ]; then
    got=$(shasum -a 256 "$f.part" | cut -d' ' -f1)
    if [ "$got" != "$h" ]; then
      echo "[$(date '+%F %T')] SHA MISMATCH $name/$p got $got -> deleting partial, restarting" >> "$LOG"
      rm -f "$f.part"; fails=$((fails+1)); exec "$0"
    fi
  fi
  mv "$f.part" "$f"; echo "[$(date '+%F %T')] verified $name/$p" >> "$LOG"
done < "$MAN"
write_status complete "$fails" "-"; echo "[$(date '+%F %T')] DONE" >> "$LOG"; date '+%F %T' > "$DIR/DONE_audio"
