results/logs/NOTES.md <<'EOF'
># Run notes

## 2026-12-02 K0 stock LMCache smoke (executor, kv/executor)
- K0 on hgpn01: slurmstepd could not chdir to the home directory; job.sh never ran. Later jobs use NODE_OPT=--exclude=hgpn01.
- job 513053 (hgpn06): import failed (torchvision::nms); venv-lmc versions were then checked equal to the team venv.
- job 513071 (hgpn18): harness bug, LLM(**asdict(EngineArgs)) rejected by vLLM 0.32; fixed in kv_executor.py.
- third K0 (hgpn06, 18:09): engine started; first save_kv_layer failed in LMCache torch fallback
  (mem_kernels.single_layer_kv_transfer expects a 5-D vLLM KV cache, vLLM 0.32 gives 4-D; IndexError size(4)).
  lmcache 0.5.9rc3 also lacks the compiled cuda_ops extension.
- Decision (T7): stock LMCache blending is incompatible with the pinned vLLM 0.32 KV layout.
  Per plan, stop this route; deliver masks and QA with the full-shape reference (harness/kv_executor.py ref).
  K0 logs are kept for the report; no K0 result is used in analysis.
