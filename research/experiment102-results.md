# Experiment 102: context-specific optimizer search

12 seeds, six inherited lineages; 13,440 optimizer evaluations, 288 pretrained task instances, 172,800 gradient updates including pretraining. CPU runtime 18.7204 s, peak RAM 144.012 MiB.

Held-out relative error reduction (%), early / late:
- Context: -3.341923 / -3.435423
- Shared: -3.341923 / -5.861321
- Shuffled: -3.341923 / -5.517778
- Frozen: -3.341923 / -3.341923
- Random: -4.585598 / -4.585598

Context minus shared: 2.425898 percentage points, paired lineage-level 95% CI [-0.523539, 5.375335]. All comparisons include zero. No RSI breakthrough. Width-conditioned policies trained on widths 12 and 48, tested on 20 and 64 with unseen synthetic target family. Candidate budgets matched; exact overhead not matched. Source and full checkpoints retained separately.
