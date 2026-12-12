# Experiment 71: two-generation policy trajectories
16 paired seeds, inherited experiment 70 fixed-policy optimizer checkpoints. Three blocks, three branches per block, two generations per branch, three mutations plus incumbent per generation. Horizon branches use scales .06/.15/.24; fixed uses .15 for all branches; random chooses one scale per block for all branches. All branches eligible for selection on separate development tasks; original block checkpoint also eligible. Final held-out tasks never used for selection.

Mean normalized error (initial, block 1, block 2, block 3):
- Horizon: 0.1241085983, 0.1271205575, 0.1257541805, 0.1250132539
- Fixed: 0.1241085983, 0.1264510570, 0.1223852619, 0.1257625900
- Random: 0.1241085983, 0.1240291253, 0.1215134908, 0.1214149559

Paired 95% t intervals (baseline minus horizon): fixed [-0.00572531, 0.00722399]; random [-0.01145982, 0.00426322]. Neither significant. 3216 gradient updates per arm/seed, shared pretraining 19840; elapsed 15.147 s, peak RSS 142.395 MiB. CPU synthetic networks only. No persistent meta-policy learning in this experiment; tests policy trajectory selection, not recursive intelligence growth. Retention thresholds omitted to isolate scale selection. Source and raw results saved locally as genesis_horizon.py/json.
