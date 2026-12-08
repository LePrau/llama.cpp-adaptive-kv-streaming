# BUILD-VERIFY.md — kvstream-pq-fork: verified in VM / runs needed on host

Status: draft for host verification · 2026-12-03 (UTC) · produced by the merge-prep session

Scope: merge of **kvstream-fork** (branch `fuss` @ 20cfeef5b) with Prism's
**PTQ1_0 / PQ2_0 / PQ1_0 KV-quant** capabilities (prism-ml-llama @ 9470eb93d).
MTP, prism dspark-drafter and GDN-replay (rollback path) are **excluded by
curation policy**. Targets: RTX 5060 Ti (sm_120, Qube) + RTX 3080 10 GB (sm_86,
Barricade); CUDA primary, CPU generic fallback.

## 1. Verified inside the VM (Alpine/musl, g++ 15.2.0)

- `g++ -std=c++17 -fsyntax-only -w` with include paths
  `-I. -Isrc -Iinclude -Iggml/include -Iggml/src -Icommon -Ivendor -Itests
  -Itools/mtmd -Itools/server -Itools/quantize` — **note: `-Icommon` must
  precede `-Isrc`** (src/unicode.h shadows common/unicode.h for
  common/jinja/value.cpp; the real CMake order has common/ first, so this is a
  sweep-only caveat).
- **PASS (rc=0, measured):** src/llama-batch.cpp (after the udata_pool fix below),
  src/llama-context.cpp, src/llama-kv-cache.cpp,
  src/llama-graph.{h,cpp}, src/llama-model.cpp, src/llama-model-loader.cpp,
  all 17 src/llama-kv-stream-*.cpp, ggml/src/ggml.cpp,
  ggml/src/ggml-kv-stream-device.cpp, common/{arg,common,sampling}.cpp,
  tools/server/{server-context.cpp,server-common.cpp},
  tools/quantize/quantize.cpp, tests/test-backend-ops.cpp,
  tests/test-llama-archs.cpp, common/jinja/value.cpp.
- Whole-tree sweep over all 838 non-backend TUs is running (log
  `/workspace/tmp/sweep.log` — persistent, not /tmp); known false positives so
  far: `ggml-et/*` (Ascend C, only built with
  GGML_ET), `ggml-cann/*` (same), `ggml-blas` (needs OpenBLAS headers), the
  value.cpp include-order case above. The sweep's exclude list skips
  `ggml-cpu/` subdirs (arch/x86, …) — those are covered by the ninja build
  below.
- **First real codegen+link of the merged tree (in VM, `ninja -j1 llama`,
  `-DGGML_CUDA=OFF`):** CMake configure rc=0 (22.1 s, `build-vm/`); ggml-base
  and ggml-cpu compiled **and linked**; 3 further merge artifacts found in the
  build that the syntax pass missed (sweep exclude + generated headers), all
  fixed: ggml.c GDN block, quants.c orphan `#if`, ops.cpp concat header +
  replay dup (items 7–9 in §2.6).
- `gguf-py/gguf/constants.py`: `py_compile` + standalone import OK;
  GGMLQuantizationType PQ2_0=142 / PTQ1_0=143 / PQ1_0=144, ftypes
  MOSTLY_PQ2_0=128 / MOSTLY_PTQ1_0=129 / MOSTLY_PQ1_0=130; GGML_QUANT_SIZES
  (128,34) / (128,28) / (64,10) match the C++ block structs
  byte-for-byte (ggml/src/ggml-common.h). PQ2_0M (145, 36 B/128) is KV-only and
  intentionally absent from constants.py.
- Structural: 0 conflict markers repo-wide; no dangling ggml_/llama_ symbols in
  the resolved layers; merge-loss audits done (json-schema files restored to
  fork, ggml/src/ggml-cuda/mmq-config-cdna.cuh restored, 55 fully-prism-adopted
  files audited convergent/safe).
- **NOT verifiable in the VM:** linking, codegen, CUDA `.cu` compilation (needs
  host nvcc — the NVIDIA toolkit is not musl-friendly), CMake configure,
  tests, runtime behaviour.

## 2. Host-side runbook (the 40 GB+ RAM machine)

Prereqs: cmake (4.x measured OK), ninja, a C++17 compiler (gcc 13+ or
clang 17+), CUDA toolkit **12.8+** (nvcc must know sm_120 / Blackwell for the
5060 Ti; sm_86 for the 3080 comes from the same build).

### 2.1 CUDA build covering both target GPUs

Measured working flags (2026-12-03, CMake cross-checked vs the fork):

- The only functional CMake delta merged-vs-fork: `ggml/CMakeLists.txt` adds
  `GGML_SSSE3` (optional, OFF by default) and extends the default
  `GGML_CUDA_FA_QUANTS` with the `pq2_0m` combinations. FA_TYPES in the merged
  tree = `q4_0 q4_1 q5_0 q5_1 q8_0 bf16 f16 f8_e4m3 pq2_0m` — **pq2_0m is the
  only new KV type with flash-attn kernels**; PQ2_0 / PTQ1_0 / PQ1_0 run the
  standard (non-FA) attention path, no flag needed. `f16-f16` is always
  auto-added; comma separation is accepted (CMake normalizes to `;`).
- Root / src / common CMakeLists are byte-identical to the fork.

**RTX 3080 (sm_86, Barricade) — from inside the repo:**
```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF \
      -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 \
      -DGGML_CUDA_FA_QUANTS="q8_0-q4_0,q8_0-q8_0,q4_0-q4_0,pq2_0m-f16,pq2_0m-pq2_0m,q4_0-pq2_0m" \
      -DLLAMA_BUILD_TESTS=OFF -DLLAMA_USE_PREBUILT_UI=OFF .
ninja -C build -j4   # cap -j (nvcc hotspot); swap on
```
The three `pq2_0m-*` entries make `-ctk PQ2_0M -fa on` work (K=pq2_0m with
V=f16/pq2_0m/q4_0); trim to just `pq2_0m-f16` to save nvcc time if desired.

**RTX 5060 Ti (sm_120, Qube):** same command with
`-DCMAKE_CUDA_ARCHITECTURES=120` (needs CUDA 12.8+).

**Memory-aware split build — `build-safe.sh` (repo root):** the measured
hotspot above (six `kv-stream-mma-runtime-*.cu` TUs, ~40 GB peak cicc each)
makes a naive `ninja -jN` build risky. `./build-safe.sh` gates on
available RAM+swap (abort unless `--accept-risk`), picks the max affordable
`-j`, auto-detects the heavy MMA-runtime object targets (by parsing the
object edges in `$BUILD_DIR/build.ninja` — `ninja -t targets` would find none
of them: it lists only outputs no other edge consumes, and every object file
is consumed by its library's link edge), and builds in
three sequential steps: (1) all other object files parallel, (2) the heavy
objects forced `-j1`, (3) libraries/links parallel. The architecture is a
parameter (`--arch 86|120|…`), never hardcoded. On a Barricade-scale box
the split build should land well under the 12 h serial baseline (heavy
phase ≈7.5 h + parallel remainder). Expect on the Qube: the RAM gate is
conservative there (ZFS ARC is outside `free`'s accounting) —
`--accept-risk` + a swap file is the known-good combination.

**Fallbacks:** tests via a second configure `-DLLAMA_BUILD_TESTS=ON -B
build-tests` (builds the 5 new prism tests + fork suite); if a pre-12.8
CUDA toolkit errors on the link compression default:
`-DGGML_CUDA_COMPRESSION_MODE=none`.

**nvcc memory hotspot (reported from the Barricade builds, Paul):** nvcc and
its subprocesses (ptxas) have by far the largest RAM footprint and the longest
compile time — **40+ GB peak** on the per-quant-type CUDA kernel TUs (the
mmq / quantize / mul-mat family), producing ~10–12 MB per-quant-type objects
(named after the quant type, e.g. `q8_1`, `q4_2`). Ensure **swap is enabled**
and consider capping `-j` for the CUDA steps (CPU steps first, then CUDA);
an overnight run is the plan.

**OOM diagnosis (merged sm_86 build, 2026-12-07, from Paul's dmesg OOM table
+ live /proc numbers):** the killed process was **ptxas** (not cicc), on
`kv-stream-mma-runtime-1-8.cu` — it peaked at ~53.7 GiB (26.9 GiB RAM +
26.8 GiB swap) of the box's 32 GiB. Swap layout: `zram0` 8 GiB @ prio 100
(full at the moment) + `/dev/nvme1n1p2` 64 GiB @ prio 50 (42.7 GiB still free
at kill time) → not a capacity failure, but a **rate race at the zram-full
boundary** (reclaim had to land on NVMe slower than ptxas allocated RAM).
Retry after freeing RAM passed → situational, not deterministic. Contingency
for future heavy TUs (apply *before* the TU, not mid-build):
`sudo swapon -p 200 /dev/nvme1n1p2 && sudo swapoff /dev/zram0` (drops zram
from the hot path).

**Heavy-TU compile options (added 2026-12-07; `--heavy-cuda-opts` in
build-safe.sh):** default `--Ofast-compile=mid
-Xptxas=-O1,--allow-expensive-optimizations=false`, applied to the six MMA
runtime objects only (per-file `COMPILE_OPTIONS`). Per the CUDA compiler
driver doc 13.5: ptxas `-O` defaults to **3** (§4.2.9.1.19), and expensive
optimizations ("maximum available resources (memory and compile-time)") are
on by default for `-O >= 2` (§4.2.9.1.1) — so `-O1` switches them off (the
explicit `false` is belt-and-braces). The device-side fast-compile knob
`-Ofast-compile` (§4.2.3.15; nvcc's `-O` is host-only, §4.2.3.14) is set to
**`mid`** ("balance compile time and runtime, disabling expensive
optimizations"). The real values are `'0'`, `'max'`, `'mid'`, `'min'`
(measured from `nvcc 13.5 --help`); the doc PDF's "Imid"/"Imax"/"Imin"/
"I0" are list markers + values — nvcc rejects `Imid` verbatim ("Value
'Imid' is not defined for option 'Ofast-compile'"; the PDF drops space
glyphs throughout). Note: the base `CMAKE_CUDA_FLAGS=-Xptxas -O1` (from the
initial configure of these builds) already ran ptxas at -O1, so the measured
OOM happened at ptxas -O1 — the explicit `-O1` here pins it regardless of
base flags, and the `-Ofc` tier is the remaining (cicc-side) reducer. A
changed value rebuilds exactly the six heavy objects + relink (the options
live in build.ninja; the generated sources are content-guarded).

**Measured build time (Barricade, 2026-12-05/06, from `build/.ninja_log` v7,
745 entries):**
- **Clean from-scratch build ≈ 12 h serial** (sum over the 547 unique
  commands, deduped by output+hash = 11.9 h; per Paul, the repeated steps from
  the failed attempts add only minutes).
- Final successful incremental run (248 targets after the fix-15 pull, `-j1`):
  **8 h 24 min wall** (2026-12-05 18:50 → 2026-12-06 03:13 UTC); sum of
  per-command durations equals the span → pure serial, no idle.
- Hotspot = the fork KV-stream MMA runtime instantiations:
  `kv-stream-mma-runtime-1-8.cu` **176.6 min**, `kv-stream-mma-runtime-4-2.cu`
  **150.5 min**, `kv-stream-mma-runtime-2-8.cu` 40.6 min,
  `kv-stream-mma-runtime-8-2.cu` 35.8 min, `kv-stream-mma-runtime-8-8.cu`
  25.3 min, `kv-stream-mma-runtime-4-8.cu` 23.9 min — the six together ≈ 65 %
  of a clean build. These are also the TUs behind the 40 GB cicc OOM: the
  one crash in between was parallel nvcc instances eating the 71 GB swap.
- ~~Planning number for the Qube sm_120 build: ≈ 12 h serial~~ —
  **superseded by the measured result below.**

**Measured build time (sm_120, Barricade, 2026-12-07, `build-safe.sh`,
post-merge tip `0029db04a`): clean build ≈ 35.7 min total (2144 s)** —
step 1: 462 light objects in 676 s; step 2: the **same six**
`kv-stream-mma-runtime-*.cu` TUs serial in 1460 s (~4 min each); step 3: link
in 8 s. **No 40 GB cicc explosion, no RAM-gate abort** — the hotspot is
architecture-dependent: the same TUs take ~25–177 min on sm_86 but ~4 min on
sm_120a. The build also verifies both preflight fixes (`f6a98ba4e`,
`0029db04a`) through real nvcc. Warnings: only upstream
`mtmd-graph.h` deprecated-enum-conversion (ignore) and the expected offline
UI-assets notice. Open question settled: **the merged tree is NOT fast on sm_86** — the
sm_86 merged build (below) took ~6.9 h for the same six TUs, so the sm_120
speedup is arch-specific, not upstream PR #33's doing. Implication:
sm_120 re-builds for the Qube are a ~36-min iteration, no overnight slot
needed.

**Measured build time (merged tree, sm_86, Barricade, 2026-12-07,
`build-safe.sh`): step 2 total 25059 s ≈ 6.9 h** — includes one OOM-killed
restart of `1-8` (diagnosis above); after the peak, swap usage dropped
52 → 14 GiB, and the `4-2` peak (heaviest remaining TU) survived with ~19
GiB headroom. Step 3 initially hit the RAM gate (86.7 GB available < 96.0
GB needed), passed on the second run (-j10, link 15 s). Per-TU times for
this build are not yet reconciled (an earlier `.ninja_log` extraction came
out garbled — column shift — needs re-extraction); the step-2 total
(~418 min, including one OOM restart of `1-8`) is of the same order as the
pre-merge sm_86 per-TU figures (~453 min total for the six) — no PR-#33
speedup on sm_86. The built binary failed at load (missing FA quant
kernels → `54c474791`; status=4 arena query → `b5a1d2754`).

**Incremental rebuild after the fixes (2026-12-07, `build-safe.sh`,
COMPLETED):** 16811 s total — step 1 a no-op (3 s, all 462 light objects
up to date), step 2 all six heavy TUs serial in 16792 s (≈ 2800 s/TU
average, ≈ 46.7 min — of the same order as the pre-merge ~453 min total
for the six, i.e. no PR-#33 speedup on sm_86), step 3 link 16 s. No OOM
(`1-8` survived). One subtlety: the `--Ofast-compile=mid` option was
**not applied** in this build — run 1 (stopped at `1-8`, pre-value-fix)
had set the cache to the ptxas-only default, and run 2 ran without
`--reconfigure`, so the drift warning fired but only warned; ninja's
automatic CMake re-run (triggered by the CMakeLists.txt change) then
preserved the cached value (`set(… CACHE …)` without FORCE does not
overwrite). The heavy TUs compiled with
`-Xptxas=-O1,--allow-expensive-optimizations=false` only, i.e. stock
cicc tier (fast-compile off = full optimization) — no runtime downside,
just the cicc compile-time reducer absent (this binary is the
fully-optimized variant). Applying `-Ofc=mid` for real takes one
`--reconfigure` (~16800 s, six-TU rebuild). The binary is ready for
evaluation; the load-time FA/status=4 failures should be fixed.

### 2.2 CPU-only sanity build (no GPU needed)

```sh
cmake -S . -B build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF
ninja -C build-cpu -j"$(nproc)"
```

### 2.3 Tests

**Acceptance tests (Paul, 2026-12-05) — first priority of the Barricade
evaluation session:**
1. **Loading the Bonsai model (and sending requests) works.**
2. **Using more than 32k context works** — only possible if KV streaming
   actually engages: the 10 GB 3080 cannot hold >32k of f16 KV cache, so a
   successful long-context run is functional proof of the fork's KV
   streaming.

**Acceptance results (measured 2026-12-06, pre-merge sm_86 build, BarricadeX)** —
**both PASS.** Details: `services/llm/kv-stream/pq-evaluation-2026-12-06.md`
(workspace). Built tree: HEAD `019076c62` at build completion 03:13 UTC (newest code
commit `6b5b6b80f`; later `016f5d01c` code-identical) — the **rollback commit** for
this binary. Config: `kvstream pq` — KV **q8_0/q4_0**, `--shared-device-memory-mib
2048`, `--recurrent-rollback vram`, `--no-context-shift`, FA on, batch 1024/ubatch
512, `--spec-type draft-mtp` (n_max 3, p_min 0.8). Results: (1) model load + requests
work (40+ tasks in the final instance, clean shutdown); (2) **peak context 116,133
tokens** on `n_ctx_slot 131072` — >32k functional proof. Decode ~48–54 t/s at ~65k
ctx, 24.36 t/s at 116k (tg_3s up to 60.81); prefill 63,570 tokens in 143 s (~444 t/s);
MTP draft acceptance 0.843–0.983; VRAM 8012 MiB process / 9492 of 10240 MiB total.
One crash mid-day: decode CUDA-graph allocation failure under VRAM pressure →
recovery path → `GGML_ABORT` in `common_memory::seq_rm` (p0/p1 = -1,
`common/common.cpp:1894`) — two defects (clean task-fail on graph alloc; no-range
seq_rm handling); the merge left both files untouched. The prism KV-quant types
(§2.4/§2.5) were **not** exercised in this run (standard q8_0/q4_0 KV) — still open.

| Binary | What it covers |
|---|---|
| `build/tests/test-backend-ops` | GGML op suite: Gated-Delta-Net cases (fork signature), flash-attn precision sweep (type_KV now includes `GGML_TYPE_PQ2_0M`), mul_mat_id/fusion |
| `build/tests/test-llama-archs` | arch/variant table (incl. fork LLM_ARCH_DFLASH dspark variant) |
| `build/tests/test-json-schema`, `test-json-schema-to-grammar` | restored to fork versions — confirm fork behaviour (empty-union error), not prism's declared-order patch |
| `ctest --test-dir build -R test-cuda` | CUDA-only suite (arena, kv-host, fattn — run where a GPU is attached) |

### 2.4 Bonsai KV-quant types (new from prism)

- Model-side round trip:
  `llama-quantize in.gguf out.gguf --output-tensor-type <type>` with the new
  types `PTQ1_0` / `PQ2_0` / `PQ1_0` (ftype 128/129/130), then dequantize /
  verify.
- New GGML types: `PQ2_0`=142, `PTQ1_0`=143, `PQ1_0`=144, `PQ2_0M`=145
  (KV-only flash-attn K type).

### 2.5 KV-cache quantization (the core feature)

```sh
llama-server -m model.gguf -ctk PQ2_0 -ctv F16 -fa on   # also PTQ1_0 / PQ1_0 / PQ2_0M for -ctk
llama-cli  -m model.gguf -ctk PTQ1_0 -p "..."          # generation smoke test
```

- `--kv-mean-center FNAME` (fork feature, kept): requires `-ctk q4_0`;
  bias file generated with `tools/kv-mean-center`; docs:
  `docs/kv-mean-center.md`.
- Watch: KV cpy/dequant paths in src/llama-kv-cache.cpp (PQ2_0/PTQ1_0/PQ2_0M
  blocks + mean-center k_bar regions were auto-merged and only
  syntax-checked).

### 2.6 Highest-risk spots (merge damage found & fixed in the VM syntax pass)

1. `tests/test-backend-ops.cpp` — prism's GDN rows/raw-gates class +
   test_gdn_replay_chain had been auto-merged against ops that don't exist in
   the merged ggml; restored to fork class/registrations (23 prism
   registrations excised, fork coverage verified 100 %).
2. `tools/server/server-common.{h,cpp}` — 5-arg prism
   `get_token_probabilities` decl/impl vs fork 3-arg call; restored fork pair
   (prism's static `token_probs_topk` removed).
3. `src/llama-graph.h` — base class `llm_graph_input_i` block had been
   dropped; restored from fork.
4. `src/llama-context.h` — missing `#include "llama-model.h"` (hadamard
   member); added.
5. `src/llama-model.cpp` — prism orphan block (markov/copy_to_f32 tail)
   excised.
6. `src/llama-batch.cpp` — prism `LLAMA_MTP_PREFILL_LEAN` udata-pool reuse
   block auto-merged into `llama_batch_allocr::ubatch_add`, referencing a
   `udata_pool` member absent from the fork class (llama-batch.h); whole
   block replaced by the fork's single `make_shared` line (rest of function
   now byte-identical to fork; TU re-verified rc=0).
7. `ggml/src/ggml.c` — prism GDN block auto-merged into the fork's GDN region:
   `ggml_gated_delta_net_rows` + `ggml_gated_delta_net_set_raw_gates` (0 decls
   in merged ggml.h) and a 10-arg `ggml_gated_delta_net_replay` duplicating
   the fork's 6-arg one; block deleted, fork's static
   `ggml_gdn_capture_validate` helper restored verbatim (caught in the ninja
   build — it was a sweep skip). Committed `1804c74be`.
8. `ggml/src/ggml-cpu/arch/x86/quants.c` — auto-merge left an orphan
   `#if defined(__AVX2__) || defined(__AVX512F__)` before
   `ggml_vec_dot_pq1_0_q8_0` (no matching `#endif` — `unterminated #if` at
   codegen); line deleted, full-file #if balance 0. Committed `1804c74be`.
9. `ggml/src/ggml-cpu/ops.cpp` — (a) fork's concat loop-header block (7 lines)
   replaced by a stray `}` (orphaned loop body — syntax error); (b) prism's
   static `ggml_compute_forward_gated_delta_net_replay_f32` + dispatcher
   auto-merged, duplicating the fork's replay (redefinition); both fixed —
   fork concat loop restored, prism block deleted. Committed `4bf23d98a`.
10. `ggml/src/ggml-cuda/mmq.{cuh,cu}` + `common.cuh` — auto-merge kept FORK's
    `struct mmq_args` (ends `ntj, J_best, fusion`), but prism's J=128 sm_90+
    PQ2/PTQ1 kernel (`mmq-pq2-j128.cuh`) + launcher use two more trailing
    fields → host build failed at `mmq.cuh:1693` ("no matching function for
    call to 'mul_mat_q_case'"). Also fork renamed `GGML_CUDA_CC_DGX_SPARK` →
    `GGML_CUDA_CC_GB10` (both 1210); prism-era hunks still use the old name
    (11 refs). Fixed: struct += `const int32_t * expert_bounds = nullptr;`
    `int64_t ncols_max = 0;` (appended after `fusion` — fork's positional init
    order untouched); both aggregate-init sites in mmq.cu updated (dense:
    `nullptr, ne1`; MoE: `nullptr, ne12` — fork's MoE routes via `tile_spec`,
    and the j128 path engages only when `ncols_max == ncols_dst`, so
    `expert_bounds=nullptr` is never dereferenced); restored `#define
    GGML_CUDA_CC_DGX_SPARK 1210` alias in `common.cuh`. Verified by the full-TU
    semantic check below — 100 % of remaining errors are `<<<` launch-syntax
    FPs (see §3).
11. `ggml/src/ggml-cuda/cp-async.cuh` — no include guard, included twice in the
    `mmq-few.cu` TU: directly (line 2) and transitively
    (`quantize.cuh → mmq.cuh → cp-async.cuh` — the `mmq.cuh` include is prism's;
    fork's `mmq.cuh` doesn't have it, so the fork never hit the double include).
    Host build failed at step 63/536 with 5× "already defined". Fixed: added
    `#ifndef GGML_CUDA_CP_ASYNC_CUH` guard (zero semantic change).
12. `ggml/src/ggml-cuda/ggml-cuda.cu` workspace-query switch — the prism
    `matrix_q_pq2_0_ordered` route (enum + dispatch ported in the merge) had no
    case in the fork-only `ggml_cuda_operator_workspace_query_context` switch
    (`-Wswitch` warning on host). Added `case matrix_q_pq2_0_ordered: break;` —
    verified correct: `ggml_cuda_mul_mat_pq2_0_ordered` quantizes src1 into its
    own `ggml_cuda_pool_alloc` (no op workspace), so no workspace bytes needed.
13. `ggml/src/ggml-cuda/set-rows.cu:341` — Paul's Barricade failure at 80/536:
    the auto-merged `GGML_TYPE_PQ2_0M` call site used prism's 4-arg form
    `set_rows_cuda_quant<idx_t, block_pq2_0m, QK_PQ2_0, func>` but the FORK
    template has 5 template params (`src_t` added for bf16 support; prism's
    template hardcodes `float`) → `128` (QK_PQ2_0) landed in the `block_type` slot
    → "no instance of function template matches". Fixed: added the missing
    explicit `src_t`, matching all 7 sibling call sites. Verified in-VM: error
    gone, TU errors 27 → 5 (all known FPs).
14. `ggml/src/ggml-cuda/ggml-cuda.cu` — orphaned prism definitions
    `ggml_cuda_byte_range` / `ggml_cuda_tensor_range` / `ggml_cuda_ranges_overlap`
    (auto-merged as a pure addition): all 11 prism call sites live in prism's
    `gdn_conv_match` / `try_mmvf_pair` implementations, which the merge correctly
    replaced with the FORK versions (fork's `check_fusion_memory_ranges` and the
    fused-matching fns don't use them) → dead statics, 2× nvcc #177-D
    "declared but never referenced" on host. Removed (zero functional change).
15. **PRISM fused-op feature family — link failure at Barricade (build step
    21/64, `bin/llama-batched` link):** ~26 undefined refs to 14 symbols
    (`ggml_cuda_mul_mat_q` 12-arg overload, `ggml_cuda_mul_mat_q_q8_size`,
    `ggml_cuda_mul_mat_q_fused_two`, `ggml_cuda_op_add_rms_norm_fused` /
    `_scale_fused` / `_fwht_fused`, `ggml_cuda_add_rms_norm_fwht_supported`,
    `ggml_cuda_op_rms_norm_scale_mul_fused`, `ggml_cuda_op_tail_fused` /
    `_exact` / `_verify_cmp` / `_verify_cmp_q8`, `ggml_cuda_op_fwht_signed`,
    `ggml_cuda_fwht_quantize_mmq_d4`). Root cause: a whole PRISM performance
    feature family (fused add/rms-norm/FWHT variants, Gemma-4 tail fusion,
    Bonsai-2 lookahead, GLU-FWHT MMQ, GB10 shared-q8/virtual-rms, MoE EP
    tail-verify hooks, `is_exact_alias` overlap handling) auto-imported
    into the fork tree: (a) 2 PRISM-only static fns
    (`ggml_cuda_try_glu_fwht_mmq`, `ggml_cuda_try_fwht_q8`) + helpers
    (`ggml_cuda_fwht_q8_uses` / `_find_uses`, `ggml_cuda_norm_fwht_q8_*`,
    `ggml_cuda_hadamard_feeds_ptq1`, `ggml_cuda_tail_verify_pending`) in
    `ggml-cuda.cu`; (b) PRISM call-site hunks inside FORK fns
    (`ggml_cuda_mul_mat` / `mul_mat_id` / `try_fuse` /
    `graph_evaluate_and_capture`); (c) PRISM declarations auto-merged as pure
    additions into `mmq.cuh` (12-arg `mul_mat_q` decl — which silently
    re-bound the fork's 5-arg call sites to the undefined overload), `norm.cuh`
    (9 decls), `fwht.cuh` (2 decls), `common.cuh` (`ggml_cuda_fwht_q8` /
    `ggml_cuda_fwht_q8_context` + ctx member + accessor); (d) a PRISM
    `pre_q8` fast-path branch in `mmvq.cu`'s q8_1 quantize path. NO
    definitions of the family existed in the merged tree (fork had 0 refs) →
    every ref was undefined. **Fix: excised the family** (23 line ranges in
    `ggml-cuda.cu` incl. both try-fns, the `is_exact_alias`/`allow_exact_alias`
    signature params, the pool-block, the four try-fuse family blocks, the
    tail-verify dispatch, the GB10 teardown loop; `mmq.cuh` 12-arg/q8_size/
    fused_two decls removed + fork's 6-arg decl's `= nullptr` default restored;
    `norm.cuh` reverted to fork; `fwht.cuh` 2 decls removed; `common.cuh` struct
    + member + accessor removed; `mmvq.cu` `pre_q8` branch removed — the
    y_layout/PTQ1 padding machinery around it is kept prism KV-quant code).
    **Kept (verified complete, all called symbols defined):** the standalone
    `fwht_quantize_*` feature in `quantize.cu` (self-contained; its only
    caller was the excised `op_fwht_signed` dispatcher → harmless dead code),
    the FWHT butterfly template + `ggml_cuda_fwht_block_threads` in `fwht.cuh`
    (used by `quantize.cu`), the `GGML_CUDA_Q8_1_MMQ_D4` enum (0 refs, harmless),
    and Tier-2 auto-imported perf features: MoE-EP + MoE-reduce
    (`moe-reduce.cu`, `moe-weighted-reduction.cu`), GB10 dual-rms / virtual-rms
    (`ggml_cuda_op_dual_rms_q8` / `virtual_rms_q8`), `g_ggml_cuda_l2_hint`,
    `GGML_CUDA_CC_DGX_SPARK` users, `ggml_cuda_op_timing`, `ggml_cuda_cpy_*`
    batched helpers. Verified in-VM: full-tree dangle scan for all family
    symbols = 0; no-truncation semantic sweep round 4 re-run as final gate.
    **Follow-up (Barricade rebuild warning):** `-Wunused-parameter 'ids'` at
    `quantize.cu:881` = the merge dropped prism's `GGML_ASSERT(!ids);` guard
    line in `quantize_row_q8_1_cuda` (fork had no `ids` param at all; prism
    has param + assert — the row-quant path never does MoE id remap, the mmq
    path does). Contract verified held: both merged call sites
    (`ggml-cuda.cu:2934`, `mmvq.cu:2171`) pass `nullptr`; merged kernel
    `quantize_q8_1` takes no ids. Assert restored (warning-only fix —
    harmless to the in-flight build: Release compiles the assert out).
16. **Upstream sync — merged troed fork `fuss` @ `0a06f3c06` (2026-12-06):**
    23 new upstream commits (PR #33: Raymond's adaptive-kv-stream-v3 "page
    attention" — SM120 page-addressed grouped attention, Q8V8/Q4V4 direct
    page attention, quantized matmul kernel preflight before arena
    admission, multi-slot throughput fixes, SWE benchmarks + docs; 104
    files). Merge-base was exactly our fork base `20cfeef5b` (our side:
    18 commits of prism merge + fixes + docs; their side: 23). 12 files
    changed on both sides; 10 auto-merged cleanly; 2 content conflicts,
    both mechanical:
    (a) `mmq.cuh` — upstream renamed `extern DECL_MMQ_CASE(X)` →
    `DECL_MMQ_CASE_EXTERN(X)` (the macro now also instantiates the new
    `prepare_mul_mat_q<type,prec>` preflight template); resolved with the
    upstream form + our 3 prism lines re-added (`PQ1_0`, `PQ2_0`, and
    `PTQ1_0` under `#if !defined(GGML_USE_HIP)`).
    (b) `quantize.cuh` — upstream inserted `bool prepare_quantize_row_q8_1_cuda();`
    immediately after the decl we had rewritten (prism's `ids` +
    `ggml_cuda_q8_1_layout` params) → kept both.
    Verified in-VM: excised-family dangle scan = 0 (only the kept Tier-2
    `op_timing` feature hits); all new upstream symbols have definitions in
    the merged tree; `ggml_cuda_mmq_get_config` (`mmq.cuh:242`) handles the
    PQ/PTQ types, so the new `prepare_*` preflight is fully active for the
    prism types; the `template-instances/mmq-instance-*.cu` TUs use the same
    macro and pick up the new instantiations; ggml-cuda CMake uses
    `file(GLOB)` → the new `kv-stream-pages.cu`/`.cuh`/`-dispatch.cuh` are
    auto-registered (as are the new `test-cuda-mmq-init` /
    `test-kv-stream-pages` tests). No-truncation semantic sweep re-run as
    final gate (348 files — see §3 round 5).
17. **MMVQ preflight template-naming defect — sm_120 host build failure (2026-12-06, Paul's
    manual `nvcc` run on the merged tip):** `prepare_mmvq_kernels<type>` (upstream's new
    kernel-preflight, PR #33) names `mul_mat_vec_q` with the UPSTREAM 5-param convention
    (`<type, ncols, has_fusion[, small_k[, halve_iters]]>`), but the fork's template (kept
    in the merge, `mmvq.cu:751`) has 8 params — `<type, ncols, has_fusion, has_gate, small_k,
    halve_iters, y_soa, tall>` — with `has_gate` **no default**. The 3-arg names
    (`mul_mat_vec_q<type,1,false>` etc., `mmvq.cu:1632-1637`) therefore leave `has_gate`
    undeducible → nvcc `cannot determine which instance of function template
    "mul_mat_vec_q" is intended`, 23×5 sites (one per weight type in the
    `ggml_cuda_mmvq_prepare_kernels` switch), 100-error limit hit, every quant type.
    **Root cause: auto-merge interaction** — upstream's preflight block landed in the
    fork's 8-param template unchanged. **Fix:** give `has_gate` a `= false` default —
    every upstream name then resolves to exactly the upstream semantics (3-arg:
    `small_k=false`; 4-arg: `small_k=true`; 5-arg GB10: `halve_iters=true`), and all fork
    call sites are unaffected (the launcher wrapper at `mmvq.cu:1524` passes all 8 params
    explicitly). Verified in-VM: `g++ -fsyntax-only` on `mmvq.cu` — the 207
    "insufficient contextual information to determine type" errors on the preflight lines
    (which the round-5 triage had MISCLASSIFIED as launch-syntax cascade) are gone;
    only the known `<<<` launch-syntax FP class remains (13 errors, all
    `[-Wtemplate-body]` in `mmq.cuh`/`mmq-pq2-j128.cuh`/`common.cuh`).
18. **Second instance of the item-17 class — quantize.cu activation preflight
    (2026-12-06, Paul's sm_120 build, second build stop):** upstream's
    `quantize_q8_1` is a plain kernel, so its new `prepare_quantize_row_q8_1_cuda()`
    (auto-merged at `quantize.cu:877`) takes the address of it **bare**; the
    fork's `quantize_q8_1` (`quantize.cu:70`) is `template <ggml_cuda_q8_1_layout
    layout>` → `cannot determine which instance`, arch-independent. **Fix:** the
    preflight now iterates the 5 layouts the runtime actually launches from
    `quantize_row_q8_1_cuda` (`AOS`, `SOA_ISUM`, `PT`, `PQ2`, `Q1B` — `MMQ_D4`
    excluded: those rows are written by `fwht_quantize_q8_1` in the fused prefill
    rotation, so `quantize_q8_1<MMQ_D4>` is never instantiated). Verified in-VM:
    the round-5 g++ error on the line ("overloaded function with no contextual
    type information" — g++'s third wording for this class; also misclassified)
    is gone; only known FP classes remain (launch syntax + pre-existing stub gaps
    `atomicOr`/`__float2int_rn`, present in the round-5 log unchanged). Full
    `cudaFuncGetAttributes` scan of the merged tree: every other site names fully
    specialized templates or kernel pointers — no further instances of the class.

## 3. VM image status

- The pi-gondolin image was rebuilt 2026-12-03 with **cmake 4.1.3 + ninja 1.9**
  baked in (build `df09f1c6-c0f1-54aa-bc44-6e89ae4d6bfb`, assets in
  `~/.pi/pi-gondolin/my-assets`, verified).
- Workspace copy `pi-agent/development/gondolin/build-config.json` and host
  `~/.pi/pi-gondolin/build-config.json` are reconciled (kept: build-base,
  postBuild `/dev/fd` symlink; added: explicit `cmake`, `ninja`; dropped
  redundant `g++`/`make` — provided by build-base).
- **Done since (2026-12-03, post-restart):** first full in-VM CMake configure
  of the merged tree: `cmake -S . -B build-vm -G Ninja -DCMAKE_BUILD_TYPE=Release
  -DGGML_CUDA=OFF -DCMAKE_EXPORT_COMPILE_COMMANDS=ON` → rc=0 (22.1 s); only
  warning class = OpenSSL not found (HTTPS disabled in cpp-httplib — no
  feature impact). `ninja -C build-vm -j1 llama` ran overnight and died in the
  image-swap restart (ggml-base+ggml-cpu linked, ~20/60 llama TUs done — resume
  on host). Whole-tree syntax sweep running in parallel (log
  `/workspace/tmp/sweep.log`).
- **CUDA preprocessor check (2026-12-03):** `g++ -E -std=c++17 -x c++` over all
  345 `ggml-cuda` `.cu`/`.cuh` files (list `/workspace/tmp/cuda-files.txt`) with
  stub CUDA headers (`/workspace/tmp/cudastub/`) → **0 failures**. Catches
  unbalanced `#if/#else/#endif`, unresolvable `#include`, `#error`; NOT a
  substitute for nvcc semantics.
- **CUDA semantic check (2026-12-03, in-VM, real headers)** — stronger, catches
  missing members/types/signatures (the mmq_args class): `g++ -fsyntax-only
  -std=c++17 -x c++ -include /workspace/tmp/cudastub/intrinsics.h
  -I/workspace/tmp/cuda/include -Iggml/src/ggml-cuda -Iggml/src -Iggml/include
  -Iinclude -Icommon -Ivendor -D_GNU_SOURCE -D_XOPEN_SOURCE=600
  -DGGML_CUDA_USE_GRAPHS <file>`. Real CUDA 13.5 headers (Paul's drop,
  `/workspace/tmp/cuda/include`, 193 entries incl. cccl) + force-included stub
  of nvcc-reserved specifiers/device builtins (`__launch_bounds__`, `threadIdx`,
  `__shfl_sync`, … — invisible to host-mode g++). **Known FP class:** CUDA
  kernel-launch syntax `kernel<<<cfg>>>(args)` — ~2–3 errors per launch site,
  all on `<<<` lines (incl. `common.cuh:1854`, the launch-wrapper template,
  in every TU); plus 2 `-Wreturn-type` warnings (`__CUDA_ARCH__`-guarded
  bodies skipped in host mode). NOT a substitute for nvcc (no codegen/PTX/
  register checks). Baseline measured: `mmq.cu` = 17 errors, 100 % launch
  syntax. **Full 345-file sweep done (2026-12-03, 46 min):** driver
  `/workspace/tmp/cuda-semantic-sweep.sh`, log `/workspace/tmp/cuda-semantic.log` —
  340/345 files show errors, **all classified**: ~1900 `<<<` launch-syntax errors
  (incl. `common.cuh:1854` in every TU); stub gaps (`__builtin_assume`, `__expf`,
  `__isnanf`, `rsqrtf`, `__host__`, device-fn-ptr → `const void*` — nvcc
  extensions); sweep-config gaps (`GGML_CUDA_FA_*` macros are CMake `-D` defines,
  absent here; `cub/cub.cuh` + `cuda/std/type_traits` live under the drop's
  `cccl/`, not on `-I`); cascades from the above.
  **⚠ Method correction (2026-12-03, after Paul's build hit the set-rows error,
  item 13): the first sweep driver truncated per-file stderr at `head -60`**, so
  files with many errors lost their LATE errors — the set-rows.cu
  template-mismatch error sat in the truncated tail (direct run: 27 errors incl.
  the real one; log had only 7, all FPs). Driver fixed (all `error:` lines
  recorded, no truncation) + stub `min`/`max` extended to heterogeneous types
  (CUDA's global min/max promote; kills the cpy-utils.cuh FP class) →
  **Round 3 done (2026-12-05, 27 min, no truncation): 345 files, 342 FAIL
  blocks, 6731 error lines — every error classified into the known FP classes
  above, or standalone-`.cuh`-wrapper include-order artifacts (verified against
  the consuming TUs): `fattn-tile-scratch.cuh` (getters defined at
  `fattn-tile.cuh:348/364`, before its include at :1456); `fattn-mma-span.cuh`
  (`swizzle` is a free fn in `namespace ggml_cuda_mma` in `mma.cuh`, made
  visible by `using namespace ggml_cuda_mma;` at `fattn-mma-f16.cuh:6`, before
  its include at :526); `mmq-pq2-j128.cuh` (`mmq_args` at `mmq.cuh:1584`
  precedes its include at :1610; `cp-async.cuh` at `mmq.cuh:5` — dependency
  documented in the header itself). Zero new real defects; items 11–14
  confirmed not recurring (0 redefinition errors, 0 `set_rows_cuda_quant`
  errors in the full log). Real defects found overall: cp-async redefinition
  (item 11,
  sweep-caught), mmq_args (item 10, targeted-check-caught), set-rows call arity
  (item 13, Paul's nvcc — missed by the first sweep due to the truncation bug),
  orphaned tensor_range defs (item 14, host-build warnings).
  **Round 4 done (2026-12-05, 33 min 51 s, after the item-15 excision): 345
  files, 342 FAIL blocks, 6728 error lines — all 206 unique error messages map
  onto the exact same FP classes as round 3 (counts within ±3 of round 3
  throughout); zero new real defects; zero occurrences of any excised-family
  symbol in the log. The no-truncation sweep is the final in-VM gate for the
  link fix — host nvcc re-link is the remaining verification.**
  **Round 5 done (2026-12-06, after the item-16 upstream sync; source + headers
  on tmpfs at `/tmp/sweeplocal` due to degraded FUSE, serial tail for the final
  34 template-instance files to keep the 1 GB VM from thrashing): 348 files
  (345 + 3 new `kv-stream-pages*`), 348 FAIL blocks, 6395 error lines, 210
  unique messages — all map onto the known FP classes (launch syntax incl.
  the `mmq_args` member cascade, stub gaps, sweep-config, standalone-`.cuh`
  wrapper include-order). The 3 new upstream files show only known classes.
  Zero excised-family symbols. A/B against the pre-sync worktree: the 3 prism
  `mmq-instance-p{q,t}*.cu` TUs + the `iq2_s` control have **byte-identical
  error sets** pre/post sync. **Two real defects found — both of the same
  class, both initially misclassified:** upstream's new kernel-preflight names
  the fork's templated kernels with upstream's bare/shorter convention —
  `mmvq.cu:1632-1637` (207 g++ "insufficient contextual information to
  determine type" errors; item 17) and `quantize.cu:883` (g++ "overloaded
  function with no contextual type information"; item 18). nvcc's "cannot
  determine which instance of function template … is intended" is the
  unambiguous form — Paul's sm_120 build hit both, one per build stop. Both
  fixed; re-runs on both files clean (only known FP classes remain).
  **Lesson: for code new in the sync, A/B the new symbols themselves, not
  just the files that already existed — and treat any g++
  "no contextual information"-family message on a kernel-address-taking line
  as a candidate real defect, not a cascade.**
- **Fixed — host build blocker #1 (Barricade nvcc error "unbeendetes #else"
  at `ggml-cuda.cu:4764`):** `ggml_cuda_topk_moe_group_fusion` — the auto-merge
  took prism's `#if defined(GGML_USE_HIP) ... #else` wrapper but fork's function
  tail, losing the `#endif` → restored (structure now matches prism
  :4124-4158). Verified: `#if` depth delta 0, `g++ -E` rc=0 on the file.
- **Fixed — only real whole-tree sweep failure:** `tests/test-kv-mean-center.cpp`
  used prism's `llama_model_saver(llm_arch, gguf_context*)` ctor, absent because
  the merge kept fork's `llama-model-saver.{h,cpp}` byte-identical → ported the
  second ctor + `gguf_ctx_owned` member (fork's `llama_arch_supports_save`
  assert kept in the model ctor). Both files rc=0 under `-fsyntax-only`.
- **Sweep triage (213 failures at 2026-12-03, sweep still running in tests/):**
  ~185 vendor-SDK backend dirs (ggml-et/openvino/hexagon/virtgpu/zdnn/cann/rpc/
  zendnn/webgpu/blas — vendor headers absent in VM); 2 jinja include-order
  FPs; `common/download.cpp` = `linux/limits.h` absent (musl VM FP); `ggml-cpu.c`
  = `cpu_set_t` musl FP (the real in-VM CMake build compiles it fine);
  `ggml.c`/`src/llama.cpp` = generated `-version.h` (present in `build-vm/`);
  5 `test-cuda-*`/`test-host-buffer-release` = CUDA/`mach/mach.h` headers
  (host-side only). 1 real failure → fixed above.
