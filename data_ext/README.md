# data_ext: external datasets and generated traces (not committed)

Downloaded (public):
- `hotpot_dev_distractor.parquet`: https://huggingface.co/datasets/hotpotqa/hotpot_qa (distractor/validation)
- `2wiki_dev.parquet`: https://huggingface.co/datasets/framolfese/2WikiMultihopQA (data/validation)
- `squad_v11_train.parquet`, `squad_v11_dev.parquet`: https://huggingface.co/datasets/rajpurkar/squad (plain_text)
- `ragpulse/0_trace.jsonl`, `ragpulse/2_passages.jsonl`: https://github.com/flashserve/RAGPulse (data/)

Generated (tokenizer = any Qwen3 tokenizer, e.g. Qwen/Qwen3-0.6B):
- `kvtrace_hotpot_2000.json`: `python harness/kvreuse_probe.py trace --parquet data_ext/hotpot_dev_distractor.parquet --tokenizer <qwen3> --out data_ext/kvtrace_hotpot_2000.json`
- `kvtrace_hotpot_2000_b.json`: same with `--n-distractors 8 --zipf-pool 0.8 --pool 400 --seed 1`
- `kvtrace_2wiki_1000.json`: `... trace --parquet data_ext/2wiki_dev.parquet --n-req 1000 --n-questions 300 --seed 2 --join-space`
- `kvroute_squad_episodes.json`: `python harness/kvroute_episodes.py build --squad-train data_ext/squad_v11_train.parquet --squad-dev data_ext/squad_v11_dev.parquet --tokenizer <qwen3> --out data_ext/kvroute_squad_episodes.json`
- `kvroute_tau.json` (committed): gate thresholds written by `analysis/kvroute_router.py`.
On nano5 the traces live in `~/vtp-store/data/` (see scripts/nano5/steps.sh, steps N27-N43).
