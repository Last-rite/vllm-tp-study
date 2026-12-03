#!/usr/bin/env bash
# Runs ON THE LOGIN NODE. Each step is ONE job; run them one at a time, in order.
# Never loop over steps: wait for each to finish, check its log, then run the next.
#   bash scripts/nano5/steps.sh <step-id>
#   bash scripts/nano5/steps.sh list
set -euo pipefail
S="bash $(dirname "$0")/submit.sh"
export VTP_STEP="${1:-adhoc}"   # step id goes into job name, log name, ledger and .meta.json
case "${1:-list}" in
  # ---- phase 0: checks (cheap) -------------------------------------------
  N0)  $S 2 2 info ;;                                   # driver, GPU, torch/vllm, nsys   ~2 GPU-min max
  N1)  $S 1 6 bench 1 smoke --batches 1,64 --reps 1 ;;   # 1st start: builds compile cache ~6
  N2)  $S 2 6 bench 2 smoke --batches 1,64 --reps 1 ;;   # TP=2 start + cache          ~12
  # ---- phase 1: communication --------------------------------------------
  N3)  $S 2 4 allreduce 2 ;;                            # all-reduce 1 KiB..256 MiB    ~8
  # ---- phase 2: main sweep (TP=1 vs TP=2), two independent runs each ----
  N4)  $S 1 6 bench 1 main ;;                           #                              ~6
  N5)  $S 2 6 bench 2 main ;;                           #                              ~12
  N6)  $S 1 6 bench 1 main ;;                           # second run (cross-job check) ~6
  N7)  $S 2 6 bench 2 main ;;                           #                              ~12
  # ---- phase 3: ablations at TP=2 ------------------------------------------
  N8)  $S 2 6 bench 2 no_car --disable-custom-all-reduce ;;   #                       ~12
  N9)  $S 2 6 bench 2 eager  --enforce-eager ;;               #                       ~12
  N10) $S 1 6 bench 1 eager  --enforce-eager ;;               # TP=1 reference        ~6
  # ---- phase 4: profiling ----------------------------------------------------
  N11) $S 2 6 profile 2 profile ;;                      #                              ~12
  N12) $S 1 6 profile 1 profile ;;                      #                              ~6
  # ---- phase 5: follow-ups (added 11/26) ---------------------------------
  N9b) $S 2 6 bench 2 eager --enforce-eager --batches 16,32,64 ;;   # finish N9   ~12
  N13) $S 1 6 bench 1 phase --request-metrics ;;        # engine-side prefill/decode split ~6
  N14) $S 2 6 bench 2 phase --request-metrics ;;        #                              ~12
  # ---- phase 6: interconnect variants on the same H100 pair (added 11/29) ----
  # NCCL transport forced off NVLink; vLLM custom all-reduce disabled (it needs P2P).
  # NCCL_DEBUG=INFO makes the log show the transport actually used ("via SHM", "via NET").
  # With only P2P disabled, NCCL picks NET/IB (GPUDirect RDMA through the node's NIC is
  # preferred over host shared memory), so the SHM variant also disables IB: NCCL then
  # falls back to SHM, because a socket network path cannot use GPUDirect.
  N15) PLATFORM=h100_shm NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 NCCL_DEBUG=INFO $S 2 4 allreduce 2 ;;                          # ~6
  N16) PLATFORM=h100_net NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1 NCCL_DEBUG=INFO $S 2 4 allreduce 2 ;;       # ~6
  N17) PLATFORM=h100_shm NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 NCCL_DEBUG=INFO $S 2 6 bench 2 main --disable-custom-all-reduce ;;                     # ~12
  N18) PLATFORM=h100_net NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1 NCCL_DEBUG=INFO $S 2 6 bench 2 main --disable-custom-all-reduce ;;  # ~12
  # ---- phase 7: all-reduce timed inside a CUDA graph, as vLLM issues decode ARs (11/29) ----
  N19) $S 2 4 allreduce 2 --mode graph ;;                                                               # ~8
  N20) PLATFORM=h100_shm NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 NCCL_DEBUG=INFO $S 2 4 allreduce 2 --mode graph ;;   # ~8
  N21) PLATFORM=h100_net NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1 NCCL_DEBUG=INFO $S 2 4 allreduce 2 --mode graph ;;  # ~8
  # ---- KV executor (workstream B, added 12/01); outputs in results/kv/executor/ ----
  K0)  VENV="${STORE:-$HOME/vtp-store}/venv-lmc" $S 1 6 kv smoke ;;                      # stock LMCache blending ~6
  K1)  $S 1 6 kv ref --case fixture --repeats 5 --pairs 2 ;;                               # forced masks A/B ~6
  K2)  $S 1 6 kv ref --case real --gate --sparse --tau "${KV_TAU:?set KV_TAU from validation}" --pairs 2 ;;  # real prompt ~6
  K3)  $S 1 6 kv ref --case fixture --sparse --dtype float32 --repeats 3 --pairs 2 ;;      # correctness: sparse == full-shape in fp32 ~6
  # E3 paired timing on frozen N42 episodes (test split first); tau frozen by the routing owner
  K4)  $S 1 6 kv e3 --splits test --offset "${KV_OFFSET:-0}" --tau "${KV_TAU:?set KV_TAU}" --repeats 4 ;;  # ~6
  # T13 physical donor swap on a matched H100 pair: A/B swap GPUs between repeat pairs (time budget -> shard with KV_OFFSET)
  K5)  $S 2 6 kv e3 --devices cuda:0,cuda:1 --splits test --offset "${KV_OFFSET:-0}" --n "${KV_N:-120}" --tau "${KV_TAU:?set KV_TAU}" --repeats 4 ;;  # ~12
  # K6: rows-to-ms curve of this executor on SQuAD-shaped prompts (shape steps, router time table)
  K6)  $S 1 6 kv curve --splits test --k "${KV_K:-4}" --repeats 3 ;;                     # ~6
  # K7: E3 with shape-aware padding variants A_pad/B_pad (active count rounded up to a multiple)
  K7)  $S 1 6 kv e3 --splits test --offset "${KV_OFFSET:-0}" --n "${KV_N:-120}" --tau "${KV_TAU:?set KV_TAU}" --repeats 4 --pad-multiple "${KV_PAD:-8}" ;;  # ~6
  list) grep -E '^\s+[NK][0-9]+b?\)' "$0" ;;
  *) echo "unknown step $1"; exit 1;;
esac
