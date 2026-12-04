#!/usr/bin/env bash
# Zero-SU preflight for the cross-domain KV routing benchmark (docs/KV_CROSS_DOMAIN_BENCHMARK.md,
# kv/ian-fresh-time-routing @ 844c5ae). Run in WSL from the directory that holds vllm-tp-study:
#   bash kv_cross_domain_preflight.sh 2>&1 | tee preflight.log
# Needs internet (GitHub, Hugging Face, PyPI, AWS S3). Uses no GPU and no SU.
set -uo pipefail
BASE="$PWD"
WT="$BASE/kv-cross-domain"
ENV="$BASE/kv-cross-domain-env"
IN="$BASE/cross-domain-inputs"
TOK="$BASE/cross-domain-tokenizer"
ok=(); bad=()
step() { echo; echo "=== $1"; }
pass() { ok+=("$1"); echo "PASS: $1"; }
fail() { bad+=("$1"); echo "FAIL: $1"; }

BRANCH="${BRANCH:-kv/executor}"   # local branch that already contains kv/ian-fresh-time-routing
step "0. Worktree of $BRANCH (must contain kv/ian-fresh-time-routing)"
cd "$BASE/vllm-tp-study" || { echo "run this next to vllm-tp-study"; exit 1; }
git fetch origin
git merge-base --is-ancestor origin/kv/ian-fresh-time-routing "$BRANCH" \
  || { echo "$BRANCH does not contain origin/kv/ian-fresh-time-routing; merge it first"; exit 1; }
if [ ! -d "$WT" ]; then
  git worktree add "$WT" "$BRANCH" || fail "worktree"
fi
cd "$WT" && git log --oneline -1

step "1. Python environment (pinned as in the handoff)"
PYBIN=${PYBIN:-$(command -v python3.11 || command -v python3.12 || command -v python3)}
"$PYBIN" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' \
  || { echo "Python >= 3.11 is required (analysis/kv_cross_domain_frame.py uses hashlib.file_digest)."; \
       echo "Install python3.11 and python3.11-venv, or set PYBIN=/path/to/python3.11"; exit 1; }
[ -x "$ENV/bin/python" ] || "$PYBIN" -m venv "$ENV"
py="$ENV/bin/python"
"$py" -m pip install -q --upgrade pip
"$py" -m pip install -q 'transformers==4.57.3' 'tokenizers==0.22.2' 'jinja2>=3.1,<4' huggingface_hub numpy \
  && pass "pip pinned packages" || fail "pip pinned packages"
"$py" -m pip install -q torch --index-url https://download.pytorch.org/whl/cpu \
  && pass "CPU torch" || fail "CPU torch"
"$py" -c 'import sys,transformers,torch;print(sys.version.split()[0],"transformers",transformers.__version__,"torch",torch.__version__)'

step "2. ContractNLI evidence check (committed files only)"
"$py" - <<'PY' && pass "ContractNLI evidence" || fail "ContractNLI evidence"
import gzip, json
from pathlib import Path
root = Path("results/kv")
load = lambda n: json.load(gzip.open(root / "contract_validation" / n, "rt"))
index = load("request-index.json.gz")
dec = [r for r in load("decisions.json.gz") if r["n"] == 2048]
assert [r["i"] for r in dec] == [r["i"] for r in index]
changed = sum(r["choices"]["A_plus"] != r["choices"]["B"] for r in dec)
assert (len(index), len({r["doc"] for r in index}), changed) == (1037, 61, 234)
saved = json.loads((root / "contract_census/results.json").read_text())["effects"]["A_plus-B"]["saved_ms"]["mean"]
print(f"1037 requests | 61 contracts | {changed} idle-snapshot changes | {saved:.2f} ms saved/request")
PY

step "3. Fetch public sources and reproduce the cross-domain screen"
"$py" -m analysis.kv_cross_domain_frame fetch "$IN" && pass "fetch sources" || fail "fetch sources"
"$py" -c 'from huggingface_hub import snapshot_download; snapshot_download("Qwen/Qwen3-8B", revision="b968826d9c46dd6066d109eabc6255188de91218", allow_patterns=["config.json","tokenizer.json","tokenizer_config.json"], local_dir="'"$TOK"'")' \
  && pass "tokenizer" || fail "tokenizer"
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' "$py" -m analysis.kv_cross_domain_frame screen "$IN" "$TOK" > "$BASE/cross-domain-screen.json" \
  && diff -u results/kv/cross_domain_frame/screen.json "$BASE/cross-domain-screen.json" > "$BASE/cross-domain-screen.diff" \
  && pass "screen reproduces byte for byte" || { fail "screen differs (see cross-domain-screen.diff)"; head -40 "$BASE/cross-domain-screen.diff"; }

step "4. OpenHands trajectory shards against the pinned manifest"
"$py" - "$IN" <<'PY' && pass "OpenHands shards" || fail "OpenHands shards"
import hashlib, json, sys
from huggingface_hub import hf_hub_download
from pathlib import Path
m = json.loads(Path("results/kv/openhands_loops/full-source.json").read_text())
for name, expected in m["sources"].items():
    p = hf_hub_download("SWE-Gym/OpenHands-Sampled-Trajectories", "data/" + name, revision=m["revision"],
                        repo_type="dataset", local_dir=sys.argv[1] + "/openhands")
    h = hashlib.sha256(open(p, "rb").read()).hexdigest()
    assert h == expected, (name, h)
    print("ok", name)
print("Three OpenHands shards verified.")
PY

step "5. Archived executor reference: CPU FP32 fixture"
refdir=$(mktemp -d)
git -C "$BASE/vllm-tp-study" show 7f972f4e1e7d5b3bf8cecfb2ae7b9ab6a366aa6f:harness/kv_executor.py > "$refdir/kv_executor.py"
PYTHONPATH="$refdir" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \
  "$py" harness/kv_paired_run.py --cpu --fixture tests/fixtures/kv_handoff.json | tee "$BASE/fixture.log"
grep -q "CPU FP32 fixture passed" "$BASE/fixture.log" && pass "CPU fixture" || fail "CPU fixture"

echo; echo "=== Summary"; printf 'PASS  %s\n' "${ok[@]}"; [ ${#bad[@]} -gt 0 ] && printf 'FAIL  %s\n' "${bad[@]}"
du -sh "$IN" "$TOK" 2>/dev/null
