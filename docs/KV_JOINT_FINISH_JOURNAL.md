# Joint worker and execution experiment journal

## Design

The previous study held the worker fixed. This time a request can choose a shorter queue, or wait for a worker that can reuse a different cached copy of the same tool. I found archived single-H100 service measurements for the current optimized fresh and verified implementations. I will train only the common conversion to milliseconds on those old measurements. The two count predictors remain frozen. The natural panel retains modeled queue delays from the trace replay. A second, deliberately constructed panel guarantees that each of two workers has its own distinct donor and completed history. [Frozen protocol](../results/kv/joint_finish/protocol.md)

## Opportunity screen

The fitted service saving was −19.83 + 99.15 × predicted accepted fraction, in milliseconds at 4,096 tokens. The break-even value was 20.00%, close to the previous cutoff without imposing that cutoff. Leaving one measured pair out yielded a 3.16 ms mean absolute timing error. Across 79,579 arrivals the new two-worker screen found 1,891 single-donor and 473 distinct two-donor opportunities with complete local histories on the available donors. Seventeen two-donor and 121 single-donor arrivals could disagree at their original modeled waits. Most of the necessary priors already existed; only 13 additional prior-only measurements were needed. The controlled panel has 181 targets from 42 repositories.

## Resolve choices before pricing

The 13 prior measurements completed in 12 allocated H100-seconds. At the original modeled waits the two policies made identical choices on all 2,364 natural opportunities. In the controlled two-donor configurations, three requests changed action at equal queues, including two that switched workers. All three were from tinytag. I froze the target service roster before collecting current target times. Four positive controls on the natural panel and four controlled targets required 13 distinct origin/target measurements. I also froze a queue-gap sensitivity extension. Forty-eight natural requests were unresolved only under the alternate waits. Measuring 42 more distinct historical observations completed this grid. Two additional target pairs were necessary to price every disagreement on it.

## Final pricing and decision

The two target timing jobs completed in 92 and 27 H100-seconds. The completed supplemental grid had five natural appearances in three families where at least one imposed wait changed an action. Every differing action was physically priced. The largest win came from the prior remaining accurate on cfdm. On touvlo the actual accepted fraction rebounded and the history estimate gave up a faster route. At a −4 ms gap dropping cfdm reversed the sign. On the original natural path metadata and history had identical modeled completion times. The common benefit of their three verified choices over always fresh was 20.42 ms across the whole panel. The controlled primary saved 1.46 ms over metadata, entirely from one family, and tied always fresh. The admission and independent-family gates do not justify a two-GPU run. [Full report](KV_JOINT_FINISH.md) · [Physical accounting and attribution](../results/kv/joint_finish/audit.json)
