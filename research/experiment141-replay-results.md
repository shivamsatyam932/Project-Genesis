# Experiment 141 — archive replay

2026-12-16. Twelve seeds, twelve generations, 96 held-out tasks. Inherited experiment 140 frozen optimizers and experiment 131 predictor. Replay uses 64 archived examples per generation with weight 0.25 in ridge correction (regularization 20). All arms evaluate four candidates plus incumbent on six tasks per generation. Conservative gate: mean validation ratio below .995 and at least three of four ratios <=1.01.

Mean held-out relative loss reduction (95% seed-level t CI): frozen 1.169% [-0.853,3.191]; local adaptation 1.061% [-1.007,3.129]; replay 1.303% [-0.781,3.386]. Paired replay minus local 0.242 pp [-0.119,0.602]; replay minus frozen 0.134 pp [-0.161,0.428]. Accepted optimizer changes 35/34/34; deteriorated tasks 46/47/45. 13,344 evaluations, 960 tasks, 14.377 s, peak RSS 152.656 MiB. No statistically established superiority; synthetic CPU benchmark, no GPU test, no random search arm. Archive replay is not proof of RSI.
