# Settings shared by the drivers here (comp_driver.sh, fair_driver.sh, canon_driver.sh, e022_driver.sh). Paths differ
# per machine, so they come from the environment; the per-chip choices the 2026-12-17 rows used are the defaults.
#   HOSTKIND   m4max | m4pro | m5max: the label in TAG, and it picks the per-chip defaults below (required)
#   W          work dir (required): prompts/ (the canonical set, `tools/prompts.py build --out $W/prompts`:
#              ids_<L>.txt, prompt_<L>.txt), the competitor builds (setup_comp.sh), out/ (rows, streams, logs)
#   R          eryth checkout whose tools/ run the rows [the checkout holding this file]
#   MODEL4     mlx-community/Qwen4-35B-A3B-4bit snapshot directory, revision 8f55c01 (required)
#   MODEL8     mlx-community/Qwen4-35B-A3B-8bit snapshot directory, revision b53e4e4 (8-bit rows on m5max)
#   DFLASH     RadixArk/Qwen4-35B-A3B-Dflash2 directory, revision 162f0a5 [$W/dflash2]
#   MTPW4, MTPW8  eryth MTP head files from tools/mtp_extract.py [$W/mtpw/qwen4-35b-a3b-mtp-<bits>bit.safetensors]
#   PY         python with mlx-vlm (ec9a754) and tokenizers [python3]
#   LLAMA_BIN  llama.cpp build/bin [$W/llama.cpp/build/bin]
#   GGUF_DIR   unsloth UD-Q4_K_M shards (top level or UD-Q4_K_M/), MTP/ drafter GGUFs, bartowski Q4_0 [$W/gguf]
#   MOMETAL, FILLIPTM  competitor binaries [$W/mometal/build/mometal, $W/filliptm/metal4_engine/build/qwen4-metal4]
#   NSG        eryth --nsg for the 0.2.1 rows [m4max 4, m4pro 2: the release default set explicitly; m5max unset]
#   M4ENV      env for filliptm's server [MOMETAL_DISABLE_METAL4=1 on M4 chips, which lack its Metal 4 path; empty on M5]
#   GPU_LOCKS  lock files (locks.inc)
# MACHINE_STATE_AMBIENT_URL, if set, is passed on to tools/machine_state.py (room temperature and wall watts).
HOSTKIND=${HOSTKIND:?set HOSTKIND to m4max, m4pro or m5max}; W=${W:?set W to the work dir}
case $HOSTKIND in m4max|m4pro|m5max) ;; *) echo "HOSTKIND must be m4max, m4pro or m5max" >&2; exit 2 ;; esac
H=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
R=${R:-$(cd "$H/../.." && pwd)}
M=${MODEL4:?set MODEL4 to the mlx-community 4-bit snapshot directory}
M8=${MODEL8:-}
DF=${DFLASH:-$W/dflash2}
MTPW=${MTPW4:-$W/mtpw/qwen4-35b-a3b-mtp-4bit.safetensors}
MTPW8=${MTPW8:-$W/mtpw/qwen4-35b-a3b-mtp-8bit.safetensors}
PY=${PY:-python3}
LB=${LLAMA_BIN:-$W/llama.cpp/build/bin}
G=${GGUF_DIR:-$W/gguf}
MOM=${MOMETAL:-$W/mometal/build/mometal}
FIL=${FILLIPTM:-$W/filliptm/metal4_engine/build/qwen4-metal4}
case $HOSTKIND in
  m4max) NSG=${NSG-4}; M4ENV=${M4ENV-MOMETAL_DISABLE_METAL4=1} ;;
  m4pro) NSG=${NSG-2}; M4ENV=${M4ENV-MOMETAL_DISABLE_METAL4=1} ;;
  m5max) NSG=${NSG-}; M4ENV=${M4ENV-} ;;   # M5: filliptm's Metal 4 path on
esac
P=$W/prompts
source "$H/locks.inc"
