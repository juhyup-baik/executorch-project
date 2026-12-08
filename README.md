# Memory usage of ExecuTorch LLM inference on an edge device

Code and patches from a graduation project that measures **where the resident memory goes** when Llama 3.2 1B runs with ExecuTorch on a RUBIK Pi 3 (Qualcomm QCS6490, 8 GB RAM, no swap), on the NPU (QNN backend) and on the CPU (XNNPACK backend), and three changes that make part of that memory reclaimable.

## Results (Llama 3.2 1B)

| Change | Path | What changes | Gained | Cost |
|---|---|---|---|---|
| 1. Release the embedding table from NPU memory | NPU | The embedding op is left out of QNN delegation and read from the `.pte` with mmap (no mlock) | NPU DMA-BUF −500 MiB (−29%), identical output on 20 prompts | decode −1%, `.pte` +30% |
| 2. Share weights across conversations | NPU | One process holds one copy of the weights; each conversation gets its own KV cache and I/O buffers (`--num_sessions N`) | Extra conversation costs +4.5 MiB (context 256) instead of +1,785.7 MiB for another process | Conversations are served one at a time in the process |
| 3. Lazy allocation of planned buffers | CPU | The planned buffer (KV cache + prefill workspace, 720 MiB at 8k context) is allocated with anonymous mmap instead of being zero-filled at load; a check before generation rejects requests that would not fit | −221 to −718 MiB depending on prompt and generation length | decode −1.3 to −1.9%, +5% time to first token for a 1,946-token prompt |

`docs/numbers.md` lists every number with the result folder it was computed from.

## Layout

| Path | Contents |
|---|---|
| `patches/` | Patches against ExecuTorch commit `ff2930f` |
| `scripts/memory_monitor.py`, `scripts/summarize.py` | Per-process sampler (RSS, VmLck, page faults, DMA-BUF, cgroup) and run summarizer |
| `scripts/board/` | Experiment runner and wrappers used on the board |
| `scripts/server/` | Model export scripts used on a Slurm GPU server (set your own partition and paths) |
| `scripts/analysis/` | Phase split, token latency, report figures, per-experiment reports |
| `figures/report/` | Figures and the CSV behind each |
| `reading/` | Scripts that dump the planned-buffer and segment layout of a `.pte` |

Experiment definitions (with predictions fixed before each run) and per-run result summaries will be added after cleanup.

## Patches

| File | Purpose |
|---|---|
| `c1p_skip_embedding.diff` | Qualcomm llama export: leave the embedding op unquantized so it stays on the CPU (change 1) |
| `runner_mmap_no_mlock.diff` | `qnn_llama_runner`: load the `.pte` with `Mmap` instead of `MmapUseMlockIgnoreErrors` (change 1) |
| `m1_multi_session_runner.diff` | `qnn_llama_runner`: `--num_sessions N`, separate KV state per conversation (change 2) |
| `k1_lazy_planned_buffer.diff` | `extension/module`: planned buffers from anonymous mmap (change 3) |
| `k1a_admission.diff` | `llama_main` / text runner: admission check before generation (change 3) |
| `s2_*.diff` | Export changes used to also move `lm_head` off the NPU (negative result) |
| `recipe_1b_*_perchannel.diff`, `patches_lpbq_forced_stories260k.diff` | Quantization recipe variants used for the NPU models |
| `torchao_pin_0907_to_0910.patch` | Dependency pin used for the build |

## Environment

RUBIK Pi 3 (QCS6490), ExecuTorch `ff2930f`, QNN SDK 2.37. NPU model: 16a8w, 256-token context. CPU model: 8da4w, 2k / 4k / 8k context.

Not included: model weights, `.pte` files, tokenizers, the QNN SDK, raw run logs. `$HOME/my_project/...` and `{my_project}` in the scripts are placeholders for your own layout. Notes in the code use (확인) = verified, (추정) = estimate, (미확인) = not verified.

## Use of AI tools

Experiment design, scripts, patches and documents in this repository were written with the help of an AI assistant (Claude, Anthropic). All measurements were run on the board, and the reported numbers come from those runs.

## License

[TODO]
