# Memory gate and swap record for every benchmark row (a row that runs while another process holds many GB of swap
# measures the swap, not the engine). Sourced by bench_compare.sh; needs log(), $RESULTS and rowannotate.py next to it.
#   memgate      : before a row, wait (up to MEMGATE_WAIT, 900 s) while swap used > SWAP_MAX_MB (2048) or the kernel's
#                  memory pressure level is not normal (kern.memorystatus_vm_pressure_level 1), then refuse the row;
#                  ALLOW_SWAP=1 skips the check. rowguard.py repeats the check inside the GPU lock.
#   vmsnap/vmrow : vm_stat counters and swap use around the whole bench.sh call (server start and load included),
#                  added to the row bench.sh just appended: swap_mb_start, swap_mb_end, d_swapins, d_swapouts,
#                  d_pageins, d_pageouts, d_compressions, d_decompressions, mem_pressure_level_start
SWAP_MAX_MB=${SWAP_MAX_MB:-2048}
swap_mb() { sysctl -n vm.swapusage | awk '{v=$6; sub(/M$/, "", v); print v}'; }
memgate() {  # waits up to MEMGATE_WAIT (900) s for swap <= SWAP_MAX_MB and normal pressure, then refuses the row
  local s p t0=$SECONDS
  while :; do
    s=$(swap_mb); p=$(sysctl -n kern.memorystatus_vm_pressure_level)
    [[ ${ALLOW_SWAP:-0} == 1 ]] && return 0
    awk -v s="$s" -v m="$SWAP_MAX_MB" 'BEGIN {exit !(s > m)}' || [[ $p != 1 ]] || return 0
    if (( SECONDS - t0 > ${MEMGATE_WAIT:-900} )); then
      log "memory gate: swap used ${s} MB (max $SWAP_MAX_MB), pressure level $p (1 = normal) for ${MEMGATE_WAIT:-900} s; row refused (ALLOW_SWAP=1 overrides)"
      return 1
    fi
    sleep 10
  done
}
vmsnap() {
  vm_stat | awk -F: '/^(Swapins|Swapouts|Pageins|Pageouts|Compressions|Decompressions):/ {gsub(/[ .]/, "", $2); printf "%s=%s ", $1, $2}'
  echo "swap=$(swap_mb) pressure=$(sysctl -n kern.memorystatus_vm_pressure_level)"
}
vmrow() {  # vmrow "<vmsnap before>" "<vmsnap after>" [ROWGUARD_INFO]: annotate the last row of $RESULTS, print it
  python3 "$(dirname "${BASH_SOURCE[0]}")/rowannotate.py" "$RESULTS" "$1" "$2" "${3:-}"
}
