# MERGE-REPORT.md — KV-streaming fork + prism KV-quant merge

Status (2026-12-05, UTC): host build running overnight on Barricade (`-j1` +
71 GB swap); host tests pending. Full detail in [BUILD-VERIFY.md](BUILD-VERIFY.md).

## 1. What was merged

- **Base:** the KV-streaming llama.cpp fork (`kvstream-fork-mirror`, branch
  `fuss` @ `20cfeef5b`).
- **Source:** prism's llama.cpp (`prism-ml-llama` @ `9470eb93d`) — its Bonsai
  KV-quant capabilities:
  - New quant types: `GGML_TYPE_PQ2_0` = 142, `GGML_TYPE_PTQ1_0` = 143,
    `GGML_TYPE_PQ1_0` = 144, `GGML_TYPE_PQ2_0M` = 145 (KV-only);
    `GGML_TYPE_COUNT` = 146.
  - New cache types: `GGML_CACHE_TYPE_MOSTLY_PQ2_0` = 128, `MOSTLY_PTQ1_0` = 129,
    `MOSTLY_PQ1_0` = 130.
  - CPU + CUDA kernels (quantize/dequantize, vecdot, mmq) for the new types,
    gguf type registration, `--kv-mean-center` (arg.cpp flag + common wiring +
    `docs/kv-mean-center.md`; requires `--cache-type-k q4_0`).
- **Out of scope (per decision):** MTP — together with prism's
  dspark-drafter, GDN-replay, and unrelated upstream-era picks.
- **Target GPUs:** RTX 5060 Ti (Qube, sm_120) + RTX 3080 10 GB (Barricade, sm_86).

## 2. Curation policy

- **Kept:** quant/KV/hadamard hunks — the new types, cache support, mean-center.
- **Dropped:** MTP / dspark-drafter / GDN-replay blocks and unrelated prism-era
  upstream picks.
- **Every conflict:** the FORK hunk wins (the fork is the base of the KV-streaming
  work; prism contributes the quantization feature only).

## 3. Commit chain (branch `fuss`, this repo)

| Commit | Content |
|---|---|
| `3e2656b14` | The merge (~200 files, 0 conflict markers) |
| `f726cd472` | `llama-batch.cpp` udata_pool block (fix 6) |
| `651a29e33` | BUILD-VERIFY.md created |
| `1804c74be` | `ggml.c` GDN block + `quants.c` orphan `#if` (fixes 7–8) |
| `4bf23d98a` | `ops.cpp` concat loop + replay duplication (fix 9) |
| `c2ac4d421` | Measured RTX 3080 cmake command in §2.1 |
| `300c927dc` | `ggml-cuda.cu` orphan `#endif` + `llama_model_saver(arch,ctx)` ctor |
| `38f25a754` | `mmq_args` fields + `GGML_CUDA_CC_DGX_SPARK` alias (fix 10) |
| `5d3ac3683` | `cp-async.cuh` include guard + `pq2_0_ordered` workspace case (fixes 11–12) |
| `7f5d40269` | `set-rows.cu` PQ2_0M call arity + orphaned prism `tensor_range` defs (fixes 13–14) |
| `4c7ece8f6` | BUILD-VERIFY sweep round-3 verdict + stale comment fix |

→ next: PRISM fused-op family excision (fix 15) — hash in `git log` / CURRENT_TASK.md.

## 4. Merge damage found & fixed

Auto-merge damage came in six recurring classes:

(a) whole prism feature blocks auto-imported where the fork diverged
(`ggml.c` GDN block, `ops.cpp` replay + dispatcher, `llama-batch` udata_pool);
(b) orphaned braces / line-range substitutions (`context.cpp` for-line,
`graph.cpp`, `ops.cpp` concat 7-line loop header → stray `}`, `quants.c` orphan
`#if`, `ggml-cuda.cu` orphan `#endif`); (c) incomplete types / missing includes
(`context.h` hadamard member, `llama-graph.h` `llm_graph_input_i` base,
`llama-context.h` → `llama-model.h` include); (d) signature mismatches
(server `get_token_probabilities`, `llama_model_saver` ctor); (e) prism-adopted
header missing an include guard, hit by a new include path (`cp-async.cuh`
double-included in the `mmq-few.cu` TU); (f) missing enum case in a fork-only
switch after prism's enum growth (`matrix_q_pq2_0_ordered` in the
workspace-query switch); (g) **a complete PRISM feature family auto-imported
without its implementation** — the fused add/rms-norm/FWHT ops, Gemma-4 tail
fusion, Bonsai-2 lookahead, GLU-FWHT MMQ, GB10 shared-q8 / virtual-rms, and
MoE-EP tail-verify hooks: call sites and declarations merged into fork files
while the fork had zero references to the family → 26 undefined refs to 14
symbols at the `llama-batched` link; the 12-arg `ggml_cuda_mul_mat_q` decl in
`mmq.cuh` additionally re-bound the fork's 5-arg call sites to the undefined
overload silently.

**15 fixes total** — file-by-file detail, causes, and in-VM verification:
[BUILD-VERIFY.md §2.6](BUILD-VERIFY.md).

## 5. Verification status

### In the VM (Alpine/musl, g++ 15.2.0, cmake 4.1.3, ninja 1.9)

- **Whole-tree syntax sweep** (838 TUs): 213 failures, all classified
  (vendor-SDK backend dirs, jinja include-order, generated `-version.h`, musl
  headers); the one real failure (model-saver ctor) fixed.
- **CUDA `g++ -E` preprocessor sweep:** 345/345 `.cu`/`.cuh` clean (catches
  orphan `#if`/`#error`, unresolvable includes).
- **CUDA semantic sweep** (real CUDA 13.5 headers + force-included stub of
  nvcc-only device builtins): catches missing members/types/signatures.
  - Round 1 (46 min): exactly one real defect — the `cp-async.cuh`
    double-include (fix 11) — validating the method against both of Paul's
    Barricade errors.
  - Round 3 (27 min, after fixing round 1's `head -60` truncation bug that
    had buried the set-rows error): 345 files, 342 FAIL blocks, 6731 error
    lines — **all classified**: `<<<` launch-syntax FPs, stub gaps
    (`__builtin_assume`, `rsqrtf`, …), sweep-config gaps (`GGML_CUDA_FA_*` CMake
    macros, `cccl/` path), 3 standalone-`.cuh`-wrapper include-order artifacts
    (each verified against the consuming TU). **Zero new real defects**;
    fixes 11–14 confirmed not recurring.
- gguf-py constants byte-verified against the C++ block structs; merge-loss
  audits done (55 prism-adopted files; `json-schema` and
  `mmq-config-cdna.cuh` kept on the fork versions).

### Host (Barricade, RTX 3080 sm_86, nvcc)

- CMake configure OK at `7f5d40269` (2026-12-05).
- Three nvcc code errors hit so far — all fixed in-repo before the push:
  orphan `#endif` (`300c927dc`), `cp-async.cuh` redefinition (`5d3ac3683`),
  `set-rows.cu` call arity (`7f5d40269`).
- OOM: nvcc `cicc` killed by the OOM killer on
  `kv-stream-mma-runtime-1-8.cu` — the known ~40 GB RAM hotspot, not a code
  defect. Mitigated: `-j1` + host swap (measured 31 GB RAM / 71 GB swap).
- **Link failure** (build step 21/64, `bin/llama-batched`): ~26 undefined refs
  to 14 symbols — the PRISM fused-op feature family auto-imported without its
  definitions (damage class (g), fix 15; BUILD-VERIFY §2.6 item 15). All CUDA
  compile stages had passed; the fix excises the family (fork behavior
  restored), keeping the self-contained Tier-2 perf features (MoE-EP,
  MoE-reduce, GB10 dual/virtual-rms, L2-hint, op-timing, batched-cpy) and the
  prism KV-quant machinery. Fix committed in-repo; push pending.
- Build running overnight (2026-12-05); resumes past the link after pull +
  push of the fix.

## 6. Remaining (host side)

1. Finish the Barricade build: push the fix-15 commit → pull → `ninja`
   resumes (rebuilds the changed CUDA TUs, re-links `llama-batched`); `-j1`
   + swap. Any new error gets the same triage treatment (per-file diff vs
   fork, `#if`/brace balance, symbol-dangle grep, targeted in-VM check,
   BUILD-VERIFY item, commit).
2. Tests per [BUILD-VERIFY §2.3](BUILD-VERIFY.md) (incl. `test-backend-ops`).
3. Feature runs per §2.4/§2.5: Bonsai quant round-trip, `-ctk` KV-quant runs,
   `--kv-mean-center` (requires `--cache-type-k q4_0`).
4. RTX 5060 Ti (Qube) build: sm_120 variant of the §2.1 command.
