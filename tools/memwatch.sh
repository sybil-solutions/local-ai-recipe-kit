#!/bin/bash
# Record host + GPU memory while a server starts and serves, to measure what a recipe really needs.
# Start it BEFORE launching the server; stop it (Ctrl-C) after your sweep. Writes one CSV line per second.
#   tools/memwatch.sh memwatch.csv
# Columns: unix_s, MemAvailable_GB, SwapUsed_GB, gpu_used_MiB
#   Linux: /proc/meminfo + nvidia-smi (all GPUs summed; empty on non-NVIDIA)
#   macOS: vm_stat (free+inactive+speculative) + sysctl vm.swapusage + IOAccelerator "In use system memory" (MiB)
OUT=${1:-memwatch.csv}
echo "t,mem_available_gb,swap_used_gb,gpu_used_mib" > "$OUT"
if [ "$(uname -s)" = "Darwin" ]; then
  while true; do
    ma=$(vm_stat | awk '
      /page size of/ { match($0, /[0-9]+/); ps = substr($0, RSTART, RLENGTH) + 0 }
      /^Pages free:/ { gsub(/\./, "", $NF); f = $NF + 0 }
      /^Pages inactive:/ { gsub(/\./, "", $NF); i = $NF + 0 }
      /^Pages speculative:/ { gsub(/\./, "", $NF); s = $NF + 0 }
      END { printf "%.2f", (f + i + s) * (ps ? ps : 16384) / 1000000000 }
    ')
    sw=$(sysctl -n vm.swapusage 2>/dev/null | awk '
      {
        for (i = 1; i <= NF; i++) {
          if ($i == "used" && $(i+1) == "=") {
            v = $(i+2)
            u = substr(v, length(v), 1)
            n = substr(v, 1, length(v)-1) + 0
            m = (u == "G") ? 1073741824 : (u == "M") ? 1048576 : (u == "K") ? 1024 : 1
            printf "%.2f", (n * m) / 1000000000
          }
        }
      }
    ')
    g=$(ioreg -r -c IOAccelerator -d 1 -w 0 2>/dev/null | awk '
      /"In use system memory"=[0-9]+/ {
        if (match($0, /"In use system memory"=[0-9]+/)) {
          sum += substr($0, RSTART + 23, RLENGTH - 23) + 0
          found = 1
        }
      }
      END { if (found) printf "%d", sum / 1048576 }
    ')
    echo "$(date +%s),$ma,${sw:-0.00},$g" >> "$OUT"
    sleep 1
  done
else
  while true; do
    read -r ma st sf < <(awk '/MemAvailable/{a=$2}/SwapTotal/{t=$2}/SwapFree/{f=$2}END{print a,t,f}' /proc/meminfo)
    g=$(timeout 5 nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | paste -sd+ | bc 2>/dev/null)
    echo "$(date +%s),$(echo "scale=2;$ma/1000000" | bc),$(echo "scale=2;($st-$sf)/1000000" | bc),$g" >> "$OUT"
    sleep 1
  done
fi
