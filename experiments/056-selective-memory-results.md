# Experiment 56: selective historical memory

12 fresh seeds, 12 generations, five arms, five evaluated candidates per generation, three synthetic pretrained neural-network environments. Two historical ridge predictors are mixed using exponential weights updated from development prediction squared errors (rate 5, 2% uniform mixing). Final test tasks excluded from selection.

Mean normalized MSE: selective 0.081515919809483; pooled 0.0836299375432762; original 0.09140955543267341; recent 0.08989382657543295; fresh 0.0979669760208149. Paired 95% t intervals for baseline minus selective: pooled [-0.00235418,0.00658221], original [-0.00161031,0.02139758], recent [0.00397114,0.01278467], fresh [-0.00579374,0.03869586]. Unadjusted intervals. 2304 new gradient updates per arm/seed; 19200 shared pretraining updates. CPU runtime 17.86 s, peak RSS 146.72 MiB. Historical compute and predictor overhead not matched. No RSI breakthrough established.
