#!/bin/bash
# Tables of a canonical run from the merged rows (merge_canon.py; tags canon-0.2.1-<host>-2026-12-17* and
# canon-0.2.2-<host>-2026-12-17*) into RECORD_DIR/tables/<host>-<group>-<class>-g<gen>.md plus one attempt ledger per
# table (tables/ledger/); tools/canon_publish.py --import RECORD_DIR reads the vs022 tables and their ledgers. Columns
# are full configurations (canon_table.py: config_key without the length fields); invalid, superseded and smoke rows
# never enter a table.
# usage: tools/bench/make_tables.sh RECORD_DIR RESULTS [HOSTS]     (HOSTS ["m4max m5max m4pro"])
set -euo pipefail
REC=$(cd "${1:?usage: make_tables.sh RECORD_DIR RESULTS [HOSTS]}" && pwd)
RES=${2:?usage: make_tables.sh RECORD_DIR RESULTS [HOSTS]}
HOSTS=${3:-m4max m5max m4pro}
HERE=$(cd "$(dirname "$0")" && pwd)
T=$REC/tables; mkdir -p "$T/ledger"
rm -f "$T"/*.md "$T"/*.json "$T"/ledger/*.md "$T"/*-first-divergence.txt
ERYTH=eryth
COMP=race-client,mometal-bench,mometal-cli-bench,filliptm-cli-bench
REF=mlx-vlm,mlx-vlm-spec,mlx-vlm-nospec,llama-server-ids,llama-server-rc,llama-bench
for h in $HOSTS; do
  for g in 128 256; do
    # eryth: the 0.2.1 rows (history); eryth022: the 0.2.2 phase alone; vs022: eryth 0.2.2 next to every competitor
    for grp in eryth eryth022 vs022 comp ref; do
      E=0.2.1; ttl="eryth 0.2.1 rows (history: the README shows 0.2.2)"
      case $grp in eryth) K=$ERYTH;; eryth022) K=$ERYTH E=0.2.2 ttl="eryth 0.2.2 (0e552c9)";;
        vs022) K=$ERYTH,$COMP,$REF E=0.2.2 ttl="eryth 0.2.2 (0e552c9) next to the competitors (canon 0.2.1 rows)";;
        comp) K=$COMP ttl="";; ref) K=$REF ttl="";; esac
      for x in exact speculative-exact-target unverified lossy; do   # exact and lossy configs never share a table
        n=$h-$grp-$x-g$g; f=$T/$n.md
        python3 "$HERE/canon_table.py" "$RES" --host "$h" --gen "$g" --kinds "$K" --exactness "$x" \
          --eryth "$E" --title "$ttl" --ledger "$T/ledger/$n.md" > "$f"
        grep -q '^| [0-9]' "$f" || rm -f "$f" "$T/ledger/$n.md"   # no rows of that group
      done
    done
  done
  # first token where each fast mode leaves its own plain stream (same prompt, same engine, greedy)
  # (COMP, then COMP-X, then FAIR: a later dir wins on a name clash; superseded FAIR-* dirs are not read)
  dirs=(); for d in "$REC"/raw/$h/COMP/streams "$REC"/raw/$h/COMP-X/streams "$REC"/raw/$h/COMP-F/streams "$REC"/raw/$h/FAIR/streams; do
    [ -d "$d" ] && dirs+=("$d"); done
  python3 "$HERE/first_div.py" --json "$T/$h-streams-first-divergence.json" ${dirs[@]+"${dirs[@]}"} > "$T/$h-streams-first-divergence.md"
  # every drafted mode against its own plain greedy, all lengths and gens: the evidence behind each drafted config's
  # exactness class (merge_canon.py: identical everywhere -> speculative-exact-target, any divergence -> lossy)
  python3 "$HERE/stream_lossless.py" "$h" "$REC" > "$T/$h-stream-check.md"
done
ls -la "$T"
