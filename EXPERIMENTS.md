# Experiments

The locked submission is notebook version 5, score 1.821, commit `b06c825`. Nothing in these runs changes the trainer, the loss, or the fp16 path. `WRITEUP.md` stays as it is until a full four-scenario score exists.

## Why this sweep

The Steady and Tiny tail is about 27 seconds after the last arrival. Both GPUs were still busy then: they finished 5.0 seconds apart on Steady and 0.5 seconds apart on Tiny. Batch jobs were already waiting on a GPU when a fast job arrived there (11 on Steady, 25 on Tiny), and the scheduler then ignored them for the whole iteration. Tokens per second did not move as more adapters shared a step (about 2,968 down to 2,497), so this sweep changes only how much batch work may share a fast step.

`SOUP_BATCH_FILL` is how many batch tokens may join an iteration that already has a fast job. `0` is the current behavior. The fifth drive repeats the best of the four fills with the iteration cut from 4096 tokens to 2048, so a shared step returns sooner.

## Results

Blank until the dev sweep returns. Geo is the geometric mean of the Steady and Tiny ratios. The control to beat is 1.753, with both fast p95 values at or below 0.90.

| run | fill | iter | steady ratio | steady p95 | steady makespan | tiny ratio | tiny p95 | tiny makespan | geo | in SLA |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fill-0 | 0 | 4096 |  |  |  |  |  |  |  |  |
| fill-1024 | 1024 | 4096 |  |  |  |  |  |  |  |  |
| fill-2048 | 2048 | 4096 |  |  |  |  |  |  |  |  |
| fill-4096 | 4096 | 4096 |  |  |  |  |  |  |  |  |
| best fill, shorter iteration |  | 2048 |  |  |  |  |  |  |  |  |

Winner:

Quality (Steady / Tiny):

Promoted: no
