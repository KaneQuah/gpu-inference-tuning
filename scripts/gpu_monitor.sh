#!/usr/bin/env bash
# Log every GPU's clock, power, temperature, utilization and clock-event (throttle) reasons to a CSV.
#
#   gpu_monitor.sh out.csv [interval_ms] -- command args...   # runs the command, stops with it
#   gpu_monitor.sh out.csv [interval_ms]                      # runs until killed
#
# Then: python monitor_summary.py out.csv   (busy-time average clock, peak temperature, throttle share,
#        and the stretches where the card sat at its power cap)
#
# Why: under a power cap the SM clock follows temperature, so a result without the clock it ran at
# cannot be compared with another. Quote the busy-time average SM clock next to every whole-run time.
set -euo pipefail
out=${1:?usage: gpu_monitor.sh out.csv [interval_ms] [-- command...]}
shift
ms=500
if [[ $# -gt 0 && $1 != -- ]]; then ms=$1; shift; fi
fields=timestamp,index,temperature.gpu,power.draw,power.limit,clocks.sm,clocks.mem,utilization.gpu,memory.used,clocks_event_reasons.active,pcie.link.gen.current,pcie.link.width.current
# older drivers know the reasons field as clocks_throttle_reasons.active
nvidia-smi --query-gpu=$fields --format=csv,noheader >/dev/null 2>&1 || fields=${fields/clocks_event_reasons/clocks_throttle_reasons}
nvidia-smi --query-gpu=$fields --format=csv,nounits -lms "$ms" > "$out" &
mon=$!
trap 'kill $mon 2>/dev/null || true' EXIT
if [[ ${1:-} == -- ]]; then
  shift
  "$@"
else
  wait $mon
fi
