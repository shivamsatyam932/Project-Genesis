# Experiment 154: longer-horizon optimizer evolution

Recorded local results, 2026-12-16. Six seeds, 36 held-out tasks, 4032 optimizer evaluations.
Mean held-out loss reduction (nominal 95% seed-level intervals):
- Short horizon: 5.917487501558207% [0.3465630044856063, 11.488411998630808]
- Long horizon: 9.996294332722703% [1.9557866069440895, 18.036802058501316]
- Adaptive horizon: 8.323411902187507% [-0.6035078381105716, 17.250331642485584]
Long minus short: 4.078806831164497 percentage points [-1.3293791878746983, 9.486992850203693].
No demonstrated superiority of adaptive policy. CPU synthetic tasks; shared ancestry and unadjusted intervals limit inference.

Local artifact SHA-256:
- genesis_horizon154.py: 999989fcda0b95c93bb86f37c1ac23ee0d2d3faeef4c4a330eb1c82247cf2dec
- genesis_horizon154.json: 95c8ae470e054114793885f6415045ae70b21cf11e65f0b2515c151abb8c4031
- genesis_context.py: f650af552a36ac5b9294b802be29e4c4a74091a1ce796d4dec3978f2efdbda28
- genesis_reward125.py: cf8df8cc276b7be5ab6ccf9b4e90eb0269889e1ed4e5f7ccdbb719d9e5b38112

These hashes identify local artifacts, not proof of their publication. Reproduction requires these files and genesis_risk153.json, NumPy and SciPy. Run python genesis_horizon154.py.
