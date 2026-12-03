"""Price mixtures of retained/switched context using the paired, held-out paper outcomes."""

import numpy as np
from analysis.kv_cache_residency import digest, read
from analysis.kv_overnight_screen import atomic_json
from analysis.kv_shared_papers import OUT


def main():
    measured = OUT / "confirmation-results.json"
    papers = read(measured)["papers"]
    rng = np.random.default_rng(17417)
    resamples = rng.integers(0, len(papers), size=(10000, len(papers)))
    summaries = {}
    for a in ("carry", "selective_history", "context_only"):
        for baseline in ("metadata", "context_only"):
            stable, switch = np.asarray(
                [
                    [
                        r[k]["gaps"]["0"]["savings"][baseline][a]
                        for k in ("stable", "switched")
                    ]
                    for r in papers.values()
                ]
            ).T
            cells = {}
            for percent in (0, 25, 50, 75, 100):
                f = percent / 100
                gain = f * stable + (1 - f) * switch
                cells[percent] = dict(
                    mean_ms=float(gain.mean()),
                    paper_interval_95_ms=np.quantile(
                        gain[resamples].mean(axis=1), [0.025, 0.975]
                    ).tolist(),
                )
            s, t = stable.mean(), switch.mean()
            bs, bt = stable[resamples].mean(axis=1), switch[resamples].mean(axis=1)
            crosses = (bs > 0) & (bt < 0)
            threshold = None
            if s > 0 and t < 0:
                threshold = dict(
                    stable_fraction_at_zero=float(-t / (s - t)),
                    share_bootstrap_with_matching_crossing=float(crosses.mean()),
                    conditional_interval_95=np.quantile(
                        -bt[crosses] / (bs[crosses] - bt[crosses]), [0.025, 0.975]
                    ).tolist(),
                )
            summaries[a + "_over_" + baseline] = dict(points=cells, threshold=threshold)
    atomic_json(
        OUT / "mixture-sensitivity.json",
        dict(
            source=digest(measured),
            paper_pairs=len(papers),
            interpretation="Counterfactual convex mix at equal waits, distribution of deployment workloads unknown",
            policies=summaries,
        ),
    )


if __name__ == "__main__":
    main()
