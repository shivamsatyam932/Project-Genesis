# Experiment 120 — Conservative optimizer evolution
2026-12-15

12 seeds, six inherited lineage groups, eight generations, four mutations per generation. Compare local rollback, fixed anchor validation, adaptive anchor threshold (0, 0.002, 0.01). Inherited Experiment 119 fixed optimizer and predictor. Six fresh development tasks per generation, eight independent final tasks per seed. Equal candidate evaluations and predictor updates across evolving arms.

Mean held-out relative error reduction (%): local -3.481432; anchor -2.799969; adaptive -2.799969; unchanged 0. Harmful tasks: 55, 52, 52 of 96. Accepted changes: 44, 27, 27 of 96. Adaptive minus local: +0.681463 percentage points, grouped 95% t interval [-1.106611, 2.469536]. Adaptive minus unchanged: [-8.157259, 2.557321] pp. 10,752 optimizer evaluations, 672 pretrained tasks, 155,904 task gradient updates, 2,304 predictor updates, 10.24 seconds CPU, peak RSS 142.5 MiB. No demonstrated RSI breakthrough. Synthetic tasks, small lineage count, greedy threshold selection, no GPU benchmark. Source: genesis_conservative120.py (local artifact).
