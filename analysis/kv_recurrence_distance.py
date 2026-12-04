"""Compute the closest attainable historical count that changes a frozen natural decision."""

from collections import Counter, defaultdict
import numpy as np
from analysis.kv_cache_residency import digest, read
from analysis.kv_overnight_screen import atomic_json, private_rows
from analysis.kv_recurrence_inputs import OUT, WORK
from analysis.kv_recurrence_score import FIT, CAL, predictions


def main():
    path = OUT / "natural-prior-choices.json"
    d = read(path)
    models = read(FIT)["models"]
    cal = read(CAL)["fits"]
    rows = defaultdict(list)
    distances = []
    modes = Counter()
    records = []
    for r in d["rows"]:
        rows[r["tag"]].append(r)
    for tag, rs in rows.items():
        views = private_rows(WORK / "natural" / (tag + ".json.gz"))["views"]
        for r in rs:
            n = r["size"] - 32
            actual = n - r["prior_failed"]
            base = r["choices"]["metadata"]

            def action(k):
                return int(
                    predictions(
                        r,
                        r["origin"],
                        r["previous"],
                        r["target"],
                        k,
                        views,
                        models,
                        cal,
                    )["history"]
                    >= 0.2
                )

            # The bounded calibration is monotone in this single historical variable.
            left, right = 0, n
            at_zero = action(0)
            assert at_zero != action(n)
            while right - left > 1:
                mid = (right + left) // 2
                if action(mid) == at_zero:
                    left = mid
                else:
                    right = mid
            assert action(left) == at_zero and action(right) != at_zero
            actual_action = r["choices"]["history"]
            assert actual_action == (at_zero if actual <= left else 1 - at_zero)
            need = (
                0
                if actual_action != base
                else (right - actual if actual <= left else actual - left)
            )
            assert need >= 0
            distances.append(need)
            modes[f"{base}_{actual_action}"] += 1
            records.append(
                dict(
                    tag=tag,
                    ordinal=r["ordinal"],
                    repo=r["repo"],
                    origin=r["origin"],
                    previous=r["previous"],
                    target=r["target"],
                    previous_accepted=actual,
                    n=n,
                    first_count_that_changes_from_zero=right,
                    additional_absolute_rows_to_disagree=need,
                )
            )
    q = [0, 0.25, 0.5, 0.75, 0.95, 1]
    atomic_json(OUT / "natural-distance-rows.json.gz", records)
    result = dict(
        choices=digest(path),
        raw=digest(OUT / "independent-recurrence-priors-raw.json"),
        quantiles=q,
        rows_sha256=digest(OUT / "natural-distance-rows.json.gz"),
        absolute_prior_row_change_to_disagree=np.quantile(distances, q).tolist(),
        previous_accepted_rows=np.quantile(
            [r["previous_accepted"] for r in records], q
        ).tolist(),
        previous_accepted_share_of_eligible=np.quantile(
            [r["previous_accepted"] / r["n"] for r in records], q
        ).tolist(),
        directions=dict(modes),
        within_32_rows=sum(v <= 32 for v in distances),
    )
    atomic_json(OUT / "natural-distance.json", result)
    print(result)


if __name__ == "__main__":
    main()
