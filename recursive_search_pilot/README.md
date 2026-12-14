# Genesis | Recursive search pilot

Download genesis.py and results.json into one folder. Run from that folder with Python 3.10+ on CPU. No packages required.

- python genesis.py reproduces the benchmark and replaces results.json.
- python genesis.py resume starts from the first recursive run in results.json, or the latest checkpoint.json. Each invocation tries 40 further changes and keeps the new strategy only if it beats the previous one on a fresh validation batch. The checkpoint records previous parameters and the latest training trace. Move checkpoint.json aside to restart. Validation is used for selection and is not independent evidence of improvement.

This standalone follow-up to the Experiment 111 report starts fresh. It does not import the earlier optimizer or test archival memory. Three numbers define the log step size as a quadratic function of progress. The recursive variant uses that same schedule to mutate those three numbers. Fixed uses unit Gaussian steps to mutate the schedule. Random proposes independent uniform schedules. All three compare parent and proposal on ten fresh matched tasks each round for 40 rounds. Each task allows 32 proposals from the origin toward a hidden target in three dimensions. Only lower loss is accepted. No code rewriting or neural training occurs.

Twenty paired seeds each use 100 unseen squared-distance tasks and 100 unseen tasks with unequal coordinate weights. Score is mean log10(initial loss / final loss), with a small numerical offset. Higher is better. Array order in results.json corresponds to seeds 1 through 20.

| Strategy | Standard | Unequal weights |
|---|---:|---:|
| Initial |1.5970|1.5584|
| Fixed |1.9167|1.7523|
| Random |1.8900|1.7005|
| Recursive |1.9526|1.7469|

Recursive minus fixed approximate paired 95% t intervals span zero on both tests (−0.060 to 0.131 and −0.093 to 0.083). Neither comparison against random is conclusive either. More accepted mutations do not establish faster learning. Future tests should include independently tuned nonrecursive schedules and different objective families.
