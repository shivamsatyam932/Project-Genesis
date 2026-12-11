# Experiment 32 — controller lineage
12 paired seeds, four cycles, six evolutionary generations per cycle. Fresh optimizer initialization each cycle; inherited controller vs reset controller vs random controller search. Each arm uses 4320 task gradient updates per seed, excluding shared initial evaluation and pretraining. Fixed six held-out tasks per seed.

Mean normalized MSE by cycle:
- Inherit: 0.07603896, 0.07976326, 0.07544306, 0.07870153
- Reset: 0.07603896, 0.07876364, 0.07335898, 0.07900750
- Random: 0.07664935, 0.07619489, 0.07397630, 0.07679400

Final paired baseline minus inheritance 95% t intervals: reset [-0.00047316, 0.00108511], random [-0.00510438, 0.00128933]. No established inheritance advantage or acceleration. CPU runtime 7.04 s. Synthetic 108-weight neural networks, 17-parameter optimizer, 3-parameter controller. No unrestricted self-modification. Source and per-seed records retained separately.
