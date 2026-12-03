#!/usr/bin/env bash
# Runs ON THE LOGIN NODE. Each step is ONE job; run them one at a time, in order.
# Never loop over steps: wait for each to finish, check its log, then run the next.
#   bash scripts/nano5/steps_u4781754.sh <step-id>
#   bash scripts/nano5/steps_u4781754.sh list
set -euo pipefail
S="bash $(dirname "$0")/submit.sh"
export VTP_STEP="${1:-adhoc}"   # step id goes into job name, log name, ledger and .meta.json
# Steps run on the second nano5 account (u4781754), 11/29-12/01. Their ids N13-N43 differ
# from the ids in steps.sh (same names in results/logs, see results/RUNS.md per account).
case "${1:-list}" in
  # ---- phase 5: context length and pipeline parallelism (u4781754 account) ----
  N13) $S 1 4 bench 1 smoke --batches 1,64 --reps 1 ;;                          # env check vs N4/N6   ~4
  N14) $S 2 6 bench 1 pp2smoke --pp 2 --batches 1,64 --reps 1 ;;                # does PP=2 run?       ~12
  N15) VTP_CONFIG=configs/sweep_ctx2k.json  $S 1 6 bench 1 ctx2k --req-stats ;;             #                      ~6
  N16) VTP_CONFIG=configs/sweep_ctx2k.json  $S 2 6 bench 2 ctx2k --req-stats ;;             #                      ~12
  N16d) VTP_CONFIG=configs/sweep_ctx2k.json $S 2 6 bench 2 ctx2kdiag --batches 32 --reps 6 --req-stats ;;  # TP=2 slowdown diag ~12
  N17) VTP_CONFIG=configs/sweep_ctx8k.json  $S 1 6 bench 1 ctx8k --req-stats ;;             #                      ~6
  N18) VTP_CONFIG=configs/sweep_ctx8k.json  $S 2 6 bench 2 ctx8k --req-stats ;;             #                      ~12
  N19) VTP_CONFIG=configs/sweep_ctx16k.json $S 1 6 bench 1 ctx16k --req-stats ;;            # B=32 should SKIP     ~6
  N20) VTP_CONFIG=configs/sweep_ctx16k.json $S 2 6 bench 2 ctx16k --req-stats ;;            #                      ~12
  N21) $S 2 6 bench 1 pp2mb --pp 2 --max-num-seqs 32 --batches 64,128 --req-stats ;;       # PP=2, 2 micro-batches ~12
  N22) $S 1 6 bench 1 b128 --batches 128 --req-stats ;;                                     # TP=1 ref at B=128    ~6
  N23) $S 2 6 bench 2 b128 --batches 128 --req-stats ;;                                     # TP=2 ref at B=128    ~12
  N24) $S 2 3 kvxfer ;;                                                        # KV transfer cost (KV-replication stage 1) ~6
  # ---- phase 6 (12/01): proposals P1-P3 and model size ----------------------------------------
  # P1: prefix caching ON, KV cache shrunk; capacity ratio TP2:TP1 = 908128:393088 = 2.31
  N25) $S 2 6 pcache 2 p1tp2 --wave 16 --blocks 4731 --n-req 768 --docs 8,32,64,128,256,512 --zipf 1.0,0.6 ;;                          # TP=2, one shared cache ~12
  N26) $S 2 6 pcachedp p1dp --wave 8 --blocks 2048 --n-req 768 --docs 8,32,64,128,256,512 --zipf 1.0,0.6 ;;                            # two TP=1 copies     ~12
  # P2/P3: one 5-layer pass per request -> exact gate pass counts for every (copy, target) pair
  N27) $S 1 5 probe kvreuse_probe.py probe --model "$HOME/vtp-store/hf/models/Qwen3-8B" --trace "$HOME/vtp-store/data/kvtrace_hotpot_2000.json" --out results/raw/kvprobe_h100_qwen3-8b ;;  # ~5
  # quality: dense answer vs answers with copied KV (3 thresholds + reuse-all), two halves
  N28) $S 1 6 probe kvreuse_probe.py quality --model "$HOME/vtp-store/hf/models/Qwen3-8B" --trace "$HOME/vtp-store/data/kvtrace_hotpot_2000.json" --probe-meta results/raw/kvprobe_h100_qwen3-8b.json --out results/raw/kvqual_h100_qwen3-8b_a --n 90 --offset 0 ;;   # ~6
  N29) $S 1 6 probe kvreuse_probe.py quality --model "$HOME/vtp-store/hf/models/Qwen3-8B" --trace "$HOME/vtp-store/data/kvtrace_hotpot_2000.json" --probe-meta results/raw/kvprobe_h100_qwen3-8b.json --out results/raw/kvqual_h100_qwen3-8b_b --n 300 --offset 90 ;;  # ~6
  # quality controls: gate vs random rows vs inverse gate (same counts), and reuse in all layers
  N34) $S 1 6 probe kvreuse_probe.py quality --model "$HOME/vtp-store/hf/models/Qwen3-8B" --trace "$HOME/vtp-store/data/kvtrace_hotpot_2000.json" --probe-meta results/raw/kvprobe_h100_qwen3-8b.json --out results/raw/kvqualctl_h100_qwen3-8b --n 400 --offset 0 --variants pass0.50,rand0.50,worst0.50,naive_all ;;  # ~6
  # P1 at 1.7B (compute ties between TP=2 and two copies, so the cache decides); capacity ratio 1288144:624208 = 2.064
  N35) MODEL="$HOME/vtp-store/hf/models/Qwen3-1.7B" $S 2 6 pcache 2 p1tp2_17b --wave 16 --blocks 4227 --n-req 768 --docs 8,32,64,128,256,512 --zipf 1.0,0.6 ;;   # ~12
  N36) MODEL="$HOME/vtp-store/hf/models/Qwen3-1.7B" $S 2 6 pcachedp p1dp_17b --wave 8 --blocks 2048 --n-req 768 --docs 8,32,64,128,256,512 --zipf 1.0,0.6 ;;    # ~12
  # P2/P3 robustness: workload B (8 distractors, flatter popularity, ~1.3K-token prompts)
  N37) $S 1 5 probe kvreuse_probe.py probe --model "$HOME/vtp-store/hf/models/Qwen3-8B" --trace "$HOME/vtp-store/data/kvtrace_hotpot_2000_b.json" --out results/raw/kvprobe_h100_qwen3-8b_b ;;  # ~5
  # P1 serving mode: open-loop Poisson arrivals, client-side TTFT (same caches/ratios as N25/N26, N35/N36)
  N38) $S 2 6 pserve 2 p1srv_tp2 --blocks 4731 --max-num-seqs 128 --rates 40,70 ;;                                      # 8B TP=2
  N39) $S 2 6 pservedp p1srv_dp --blocks 2048 --max-num-seqs 64 --rates 40,70 ;;                                         # 8B two copies
  N40) MODEL="$HOME/vtp-store/hf/models/Qwen3-1.7B" $S 2 6 pserve 2 p1srv_tp2_17b --blocks 4227 --max-num-seqs 128 --rates 80,140 ;;
  N41) MODEL="$HOME/vtp-store/hf/models/Qwen3-1.7B" $S 2 6 pservedp p1srv_dp_17b --blocks 2048 --max-num-seqs 64 --rates 80,140 ;;
  # teammate's routing plan (12/01 PM): SQuAD donor episodes -> row-level layer-5 labels for router training
  N42) $S 1 5 probe kvroute_episodes.py probe --model "$HOME/vtp-store/hf/models/Qwen3-8B" --episodes "$HOME/vtp-store/data/kvroute_squad_episodes.json" --out results/raw/kvroute_h100_qwen3-8b ;;  # ~5
  # quality on held-out 2WikiMultiHopQA at the router's thresholds (taus from SQuAD train labels)
  N43) $S 1 6 probe kvreuse_probe.py quality --model "$HOME/vtp-store/hf/models/Qwen3-8B" --trace "$HOME/vtp-store/data/kvtrace_2wiki_1000.json" --probe-meta "$HOME/vtp-store/data/kvroute_tau.json" --out results/raw/kvqual2wiki_h100_qwen3-8b --n 400 --start 100 --variants pass0.85,pass0.70,pass0.50,rand0.50,reuse_all ;;  # ~6
  # history test on real agent traces: SWE-agent tool outputs recurring after different histories (12/01 night)
  N44) $S 1 5 probe kvroute_episodes.py probe --model "$HOME/vtp-store/hf/models/Qwen3-8B" --episodes "$HOME/vtp-store/data/swe_episodes_probe.json" --out results/raw/kvroute_swe_h100_qwen3-8b ;;  # ~5
  # selective-reuse break-even vs reusable passage length (256-4096 tokens), Last-rite's packed executor (12/02)
  N45) $S 1 6 probe kv_breakeven.py time --model "$HOME/vtp-store/hf/models/Qwen3-8B" --episodes "$HOME/vtp-store/data/breakeven_episodes.jsonl" --out results/raw/kvbreakeven_h100_qwen3-8b ;;  # ~6
  N46) $S 1 6 probe kv_breakeven.py time --model "$HOME/vtp-store/hf/models/Qwen3-8B" --episodes "$HOME/vtp-store/data/breakeven_episodes.jsonl" --out results/raw/kvbreakeven2_h100_qwen3-8b --inpath-gate --time-budget 230 --sweep 1024:790-905,512:370-450 ;;  # ~5; N45 rerun on executor b520286 + in-path gate + row-count sweeps
  N47) $S 1 6 probe kv_quality_len.py run --model "$HOME/vtp-store/hf/models/Qwen3-8B" --episodes "$HOME/vtp-store/data/quality_len_episodes.jsonl" --out results/raw/kvqualitylen_h100_qwen3-8b --time-budget 270 --max-new 16 ;;  # ~6; long-passage answer quality per reuse rule + GEMM row-count table + padding on real prompts
  N48) $S 1 6 probe kv_quality_len.py run --model "$HOME/vtp-store/hf/models/Qwen3-8B" --episodes "$HOME/vtp-store/data/quality_len_episodes.jsonl" --out results/raw/kvqualitylen_timing_h100_qwen3-8b --skip-quality --time-budget 270 ;;  # ~3; N47's timing + padding part (N47 lost it to a CSV-writer bug)
  N49) $S 2 5 probe2 kv_tp2.py --model "$HOME/vtp-store/hf/models/Qwen3-8B" --episodes "$HOME/vtp-store/data/breakeven_episodes.jsonl" --out results/raw/kvtp2_h100_qwen3-8b --lengths 512,1024,2048,4096 --per-length 6 --time-budget 170 ;;  # ~8; selective reuse on TP=2 (sharded executor) vs TP=1, same episodes as N46
  # original topic, model-size axis (same sweep as N4/N5): where does TP stop beating two copies?
  N30) MODEL="$HOME/vtp-store/hf/models/Qwen3-1.7B" $S 1 6 bench 1 main ;;      # ~6
  N31) MODEL="$HOME/vtp-store/hf/models/Qwen3-1.7B" $S 2 6 bench 2 main ;;      # ~12
  N32) MODEL="$HOME/vtp-store/hf/models/Qwen3-4B" $S 1 6 bench 1 main ;;        # ~6
  N33) MODEL="$HOME/vtp-store/hf/models/Qwen3-4B" $S 2 6 bench 2 main ;;        # ~12
  list) grep -E '^\s+N[0-9]+d?\)' "$0" ;;
  *) echo "unknown step $1"; exit 1;;
esac
