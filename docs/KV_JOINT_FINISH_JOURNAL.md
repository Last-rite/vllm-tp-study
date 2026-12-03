# Joint worker and execution experiment journal

## Design

The previous study held the worker fixed. This time a request can choose a shorter queue, or wait for a worker that can reuse a different cached copy of the same tool. I found archived single-H100 service measurements for the current optimized fresh and verified implementations. I will train only the common conversion to milliseconds on those old measurements. The two count predictors remain frozen. The natural panel retains modeled queue delays from the trace replay. A second, deliberately constructed panel guarantees that each of two workers has its own distinct donor and completed history. [Frozen protocol](../results/kv/joint_finish/protocol.md)

## Opportunity screen

The fitted service saving was −19.83 + 99.15 × predicted accepted fraction, in milliseconds at 4,096 tokens. The break-even value was 20.00%, close to the previous cutoff without imposing that cutoff. Leaving one measured pair out yielded a 3.16 ms mean absolute timing error. Across 79,579 arrivals the new two-worker screen found 1,891 single-donor and 473 distinct two-donor opportunities with complete local histories on the available donors. Seventeen two-donor and 121 single-donor arrivals could disagree at their original modeled waits. Most of the necessary priors already existed; only 13 additional prior-only measurements were needed. The controlled panel has 181 targets from 42 repositories.
