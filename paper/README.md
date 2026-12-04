# PPoPP 論文 LaTeX 範本

ACM SIGPLAN 雙欄格式（`acmart` + `sigplan` + `10pt`），依 PPoPP 2027 Call for Papers 規範設定。
內附 acmart v2.20（2026/08/16），不需另外下載 ACM 官方的 zip。

## 檔案結構

```
main.tex                  主檔：模式切換、會議資訊、作者、摘要
sections/                 各章節內容（主要在這裡寫）
  abstract.tex
  introduction.tex
  background.tex
  kvreuse.tex               排程器、成本模型與驗證式 prefill
  scheduler_evaluation.tex  實驗設計、消融與實測結果
  evaluation_extensions.tex 長脈絡 OpenHands、Retail 與 mini-SWE-agent 實驗結果
  tp.tex                    背景中的 TP 與雙副本部署實測摘要
  discussion.tex            輸出品質與限制
  related.tex
  conclusion.tex
figures/                  圖檔（建議 PDF 向量圖）
references.bib            參考文獻
acmart.cls                ACM 文件類別（請勿修改）
ACM-Reference-Format.bst  ACM 參考文獻格式（請勿修改）
latexmkrc, Makefile       編譯設定
```

## 開始使用

**Overleaf（推薦）**：New Project → Upload Project → 選這個 zip。編譯器使用預設的 pdfLaTeX，主檔是 `main.tex`。

**本機**：需要 TeX Live 2023 以上或 MacTeX，在資料夾內執行 `make`（或 `latexmk -pdf main.tex`）。

## Scheduler figures

All plots are pgfplots sources in `figures/fig_*.tex`, typeset with the paper's own fonts and
line widths; the shared axis style `kv` and the palette are defined in `main.tex`. The numbers
come from small whitespace tables in `figures/data/*.dat`, written by
`analysis/kv_paper_pgf_data.py` from a research checkout that contains `844c5ae`
(`kv/ian-fresh-time-routing`) and the executor's cross-domain results (`kv/executor`, `7330346`).
The dispatch diagram (Fig. 2) is TikZ in `sections/background.tex`. The decision table
(`scheduler_transitions.tex`) still comes from `analysis/kv_scheduler_figures.py`.

```bash
git worktree add --detach ../kv-paper-evidence 7330346
python3 analysis/kv_paper_pgf_data.py ../kv-paper-evidence/results/kv
(cd paper && latexmk -pdf main.tex)
```

| Figure | Source in `results/kv` |
|---|---|
| 1 Stay or move on two turns | `openhands_final/{timing,panel}.json`, `four_arm/{results,decisions}.json` |
| 3 Break-even test | `four_arm/decisions.json` |
| 4 Forecast versus regret | `overnight_residency/natural-count-primary.json` |
| 5 Donors by attempts per issue | `paper/evidence/issue8/summary.json`, `openhands_long/scenarios.json` |
| 6 Placement effect and contract decomposition | `contract_census/results.json`, `openhands_final/timing.json`, `quality_validation/validation-inference.json`, `paper/evidence/issue7/decomposition.json` |
| 7 Forfeited prefix versus saving | `openhands_final/{panel,timing}.json` |
| 8 Kernel time and same-worker breakdown | `four_arm/profile-results.json`, `breakdown/results.json` |

The `.dat` files are committed, so the paper compiles without the research checkout.

## Reproducing the review of the scheduler measurements

From the paper checkout, with the evidence worktree above, run:

```bash
python analysis/kv_paper_review_sensitivity.py ../kv-paper-evidence/results/kv
```

The printed values are archived in [the review decomposition](evidence/issue7/decomposition.json).
The contract sensitivity replaces the baseline for newly accessible donors with ordinary execution
on that same worker. All donor-to-donor measurements remain as recorded. The OpenHands absolute
means use the population of 147 changed placements. The QuALITY suffix rule is a post-hoc check
using the original sampling strata.

The [receiver trace](evidence/issue7/receiver-cpu.json) uses the sealed contract-validation
service packet, local PyTorch 2.8.0, Transformers 4.57.3 and a six-layer random-weight model
to inspect SDPA call shapes. The all-accepted control exercises packed upper layers. For
a receiver prepared from research commit `844c5ae`, the corresponding commands are:

```bash
python analysis/kv_paper_receiver_probe.py /path/to/contract-validation/service --cpu-shape-check
# Inside a one-H100 allocation with the original receiver environment and local model
python analysis/kv_paper_receiver_probe.py /path/to/contract-validation/service --model /path/to/Qwen3-8B
```

The H100 mode reports the unprofiled median of four counterbalanced observations and
separately records the selected ATen SDPA operators. The completed one-H100 experiment, sealed manifest, raw operator traces, paired measurements and Slurm receipt are in [the C1 H100 report](evidence/issue7/c1-h100-report.md).

The [OpenHands donor-provenance audit](evidence/issue8/README.md) traces the eligible donors in the primary replay to their source attempts and reproduces the concentration counts by issue in §4.1.

## Reproducing the extended workload comparison

The [executor report](https://github.com/Last-rite/vllm-tp-study/blob/73303464fbb4bd244e138eb25e5b1f69f99d8c9e/docs/KV_CROSS_DOMAIN_RESULTS.md) contains the protocols, per-card logs, sealed panels and Slurm receipts. From the paper checkout, the commands below verify the OpenHands and Retail estimates, mini-SWE-agent denominator and donor census, upper-layer timings, and completed allocations. Python with NumPy is sufficient.

```bash
git worktree add --detach ../kv-paper-executor 73303464fbb4bd244e138eb25e5b1f69f99d8c9e
python analysis/kv_paper_executor_check.py ../kv-paper-executor/results/kv
```

The OpenHands source summary divides by 33,046 common admissions. The sampling protocol excludes the 53 previously timed turn IDs. Of these, 43 belong to the evaluation issues. The revised table uses the 33,003 common admissions eligible for this evaluation and 22,331 newly admitted turns. No prior timing IDs appear in the new panel. The earlier 41,148-turn study is reported separately.

The sampler ranks arrivals by a salted hash, taking one per issue before a second turn from any issue. Under a uniform hash, a turn's inclusion probability depends on the number of same-issue turns in its stratum. The check integrates that probability, verifies that probabilities sum to the stratum quota, and weights each measured difference by the reciprocal. It reproduces the original class-weighted estimates (0.237 and 0.229 ms) and the adjusted common-turn estimates (0.239 and 0.231 ms). We report the timed disagreement count alongside each estimate. The source bootstrap resamples the observed issues conditional on the panel and does not quantify all sampling uncertainty. The Retail census times every disagreement. Its interval resamples all 115 tasks while keeping the denominator fixed at 1,598 requests, as in the executor analysis.

The OpenHands first-attempt and two-attempt counts come from the separate [deployment-scenario replay](https://github.com/Last-rite/vllm-tp-study/blob/73303464fbb4bd244e138eb25e5b1f69f99d8c9e/results/kv/openhands_long/scenarios.json). Those counts measure eligibility across the full issue roster. The matched GPU panel uses the all-attempt replay restricted to evaluation issues. The independent mini-SWE-agent screen yielded zero donors at both limits, so it has no GPU timing row.

## 投稿版與最終版

`main.tex` 開頭只需改一行：

```latex
\submissiontrue      % 投稿版：匿名、有頁碼、無行號、不印 CCS / ACM Reference
%\submissionfalse    % camera-ready：錄取後使用
```

投稿版不使用 `review` 選項，因為它會在頁邊加行號，可能觸發 HotCRP 的格式檢查。作者資訊請照常填寫，`anonymous` 選項會自動隱藏，致謝（`acks`）也會自動隱藏。

錄取後切換成 `\submissionfalse`，並把 ACM rights 確認信中的 `\setcopyright`、`\acmBooktitle`、`\acmISBN`、`\acmDOI` 換成正確內容。PPoPP 2027 起全面 Open Access，授權為 CC-BY 或 CC-BY-NC-ND 二選一（範本預設 CC-BY，用 `\setcctype{by-nc-nd}` 切換）。

## PPoPP 格式規範摘要

| 項目 | 規定 |
|---|---|
| 格式 | acmart、sigplan、10pt、雙欄 |
| 頁數 | 正文含圖表最多 10 頁；參考文獻不計頁、不限長度 |
| 摘要 | 100–400 字 |
| Appendix | 不允許；證明、程式碼等以補充資料（PDF/ZIP）另外上傳 |
| 審查方式 | 雙盲 |
| 字級 | 圖說 ≥ 9pt；圖表內文字 ≥ 8pt |
| 紙張 | PDF 需能以 A4 與 US Letter 列印 |

會議規範每年可能微調，投稿前請以當年官網 Call for Papers 為準。

## 投稿前檢查清單

**版面（違反會被 desk reject）**
- [ ] 沒有用 `\vspace`（負值）、`\baselinestretch`、`geometry`、`\setlength{\columnsep}`、`\titlespacing` 等方式擠空間
- [ ] 沒有修改 `acmart.cls`，也沒有用 `\small`/`\footnotesize` 縮小整段正文
- [ ] 正文（不含 References）不超過 10 頁
- [ ] 沒有 `\appendix`
- [ ] 表格與圖片內文字不小於 8pt（不要把大圖縮小塞進單欄）

**雙盲**
- [ ] PDF 首頁顯示 "Anonymous Author(s)"
- [ ] 引用自己的舊作時用第三人稱（"Smith et al. proposed…" 而非 "In our prior work…"）
- [ ] 正文、圖片、程式碼連結中沒有作者姓名、學校、實驗室名稱或 GitHub 帳號（Artifact 連結請用匿名服務，如 anonymous.4open.science）
- [ ] PDF metadata 沒有作者名稱（`pdfinfo main.pdf` 檢查 Author 欄位）

**參考文獻**
- [ ] 列出所有作者，不可用 `and others` 產生 et al.
- [ ] 每筆都有年份與會議/期刊名稱，不能只有 DOI 或網址

**其他**
- [ ] PDF 中沒有紅色 `[TODO: …]`
- [ ] 若使用生成式 AI 協助撰寫文字、程式或圖表，已在 Acknowledgments 揭露（camera-ready 時會顯示）

## 常見問題

**可以加 `\usepackage{...}` 嗎？** 一般功能套件（`algorithm2e`、`tikz`、`pgfplots`、`multirow` 等）可以。不要載入會改版面的套件，例如 `geometry`、`fullpage`、`times`、`titlesec`、`setspace`。

**畫圖建議？** 用 matplotlib 時直接把 `figsize` 設成刊出尺寸（單欄約 3.33 吋寬、雙欄約 7 吋），字級設 8pt 以上，存成 PDF。範例圖 `figures/speedup.pdf` 就是這樣產生的。

**跨欄圖表？** 用 `figure*` / `table*`，只會出現在頁面上方或下一頁。
