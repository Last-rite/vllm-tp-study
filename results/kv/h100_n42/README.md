# H100 donor-episode labels in Ian's E1 format (step N42, second nano5 account)

Converted by `analysis/kvroute_export_ian.py` from `results/raw/kvroute_h100_qwen3-8b.npz`
(job 510938, NVIDIA H100, Qwen3-8B BF16, blocks 0-4, FP32 scores). Details and SHA-256 in `manifest.json`.

| Path | Content |
|---|---|
| `full/episodes.jsonl.gz` | all 1,120 episodes in Ian's episode schema (`gunzip -k` first); extra `n42_*` fields are ignored by his code |
| `full/observations.parquet` | 717,244 rows, Ian's observation schema: `stage` = `prime` (X vs A, Y vs B) or `paired_target` (Z vs A and B); columns `s`, `e` (MSE), `mean_abs_drift` = his `measure()` columns 0-2 |
| `oracle/` | one episode per article (64 train, 24 validation, 24 test) with `.prepare.npz` / `.reveal.npz`, run through `analysis/kv_e1_oracle.py` unchanged: `freeze.json`, `predictions.jsonl`, `report.json` |

Design differences from E1: prefixes are three 160-token paragraphs from other articles (E1: one
40-token context from the same article); 10 episodes per article in `full/`; the target prefix shares
its last 0/1/2 paragraphs with donor A or B; 10% identical donors; mean target 629 tokens (E1: 113-279).
Split: train = SQuAD-train articles; SQuAD-dev articles split in half (seed 20261201) into validation/test.

Reproduce the oracle run (CPU, about 5 s):

```bash
python analysis/kvroute_export_ian.py export      # needs data_ext/ (see data_ext/README.md)
python -m analysis.kv_e1_oracle freeze results/kv/h100_n42/oracle/episodes.jsonl results/kv/h100_n42/oracle
python analysis/kvroute_export_ian.py reveal
python -m analysis.kv_e1_oracle evaluate results/kv/h100_n42/oracle/episodes.jsonl results/kv/h100_n42/oracle
```

Result (Ian's oracle, tau = median positive training score = 5.04e-4; excess active rows over the
better donor per request, prompts about 630 rows):

| Policy | Validation (24) | Test (24) |
|---|---:|---:|
| metadata | 1.042 | 0.250 |
| pass bit | 0.000 | 0.125 |
| margin | 0.000 | 0.292 |
| margin + L1 | 0.000 | 0.458 |
| margin + MSE | 0.000 | 0.458 |

Mean absolute donor gap: 34.0 (validation) and 28.4 (test) rows; test saving of margin + MSE vs
metadata: -0.21 rows, 95% family bootstrap [-1.04, +0.46].
