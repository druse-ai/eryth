# Third-party work

eryth is MIT-licensed (`LICENSE`). Parts of it follow other open-source projects, and two optional inputs (the
DFlash drafter and the MTP head) are model weights published by others. No third-party weights are distributed
with eryth; each user downloads them from their publisher under the publisher's license.

## Code and ideas

| project | license | what eryth takes from it |
|---|---|---|
| [mometal](https://github.com/tinjakr/mometal), Rijad Tinjak (starmo.ai) | MIT | Waiting for the GPU by polling the command buffer's status instead of sleeping (`gpu_wait`, `QW_SPIN`). The per-stage profile method (`QW_PSTAGE=1`: one command buffer per stage, each waited for). Where the DFlash drafter's tapped target features are read (tap mode 0: layer L's output as layer L+1's attention-side hyper-connection mix sees it). |
| [filliptm/qwen4-35b-a3b-metal-inference](https://github.com/filliptm/qwen4-35b-a3b-metal-inference), filliptm (portions derived from mometal) | MIT | The structure of the Metal 4 tensor-op prefill matmul (`qmmn` in `src/kernels.metal` follows `m4_matmul.metal` in its `metal4_engine`). The DFlash 2 drafter's layout follows its MLX port. Tap mode 0, as in mometal. |
| [SGLang](https://github.com/sgl-project/sglang) | Apache-2.0 | The DFlash 2 candidate selector (`dflash.py` `CandidateSelector`, its greedy walk), reimplemented as a Metal kernel. Off by default (`QW_DFSEL=1`). |
| [mlx-vlm](https://github.com/Blaizzy/mlx-vlm) and [MLX](https://github.com/ml-explore/mlx) | MIT | The reference implementation the engine's numerics follow (`qwen4_exp`, and the `qwen4_exp_mtp` drafter for MTP), and the weight layout it loads. The tests compare against mlx-vlm. |

The MIT notices of the two MIT projects whose code structure eryth follows:

```
mometal: Copyright (c) 2026 Rijad Tinjak (starmo.ai)

qwen4-35b-a3b-metal-inference: Copyright (c) 2026 filliptm
  Portions of metal4_engine/ are derived from mometal: Copyright (c) 2026 Rijad Tinjak (starmo.ai)

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

## Model weights (not distributed)

| weights | publisher | license | used for |
|---|---|---|---|
| [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), revision `162f0a55c9d0649a91eaf7d4514df15f6c5c95c8` | RadixArk | Apache-2.0 | `--dflash DIR`, or found where `eryth drafters --with-dflash` downloads it: the DFlash 2 block drafter (5 layers, block of 8). eryth quantizes its linears at load. |
| `mtp.*` tensors of the original checkpoint, [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | Qwen | Apache-2.0 | `--mtp-weights FILE`, or found where `eryth drafters` writes it: the multi-token-prediction head. `eryth drafters` (and `tools/mtp_extract.py`) read only these tensors and write them in the MLX layout, on the user's Mac. |
| MLX conversions of Qwen4-35B-A3B (for example mlx-community's 4-bit and 8-bit) | their publishers | the model's license | the model itself |

The canonical benchmark prompts (`tools/prompts.py`, `tools/df_prompts.py`) are built from public-domain books of the
PG-19 set and CPython source files (PSF License), fetched from pinned URLs and not stored here; `docs/benchmarks.md`
lists them.
