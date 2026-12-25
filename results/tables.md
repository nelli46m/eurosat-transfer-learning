## Tuning (validation accuracy, budget 50 / class, seed 100)

| Method | lr (head / all) | lr backbone | Val. acc (%) |
|---|---|---|---|
| scratch | 0.0003 |  | 74.5 |
| scratch | 0.001 |  | 77.0 |
| scratch | 0.003 |  | 75.1 |
| frozen | 0.001 |  | 84.1 |
| frozen | 0.003 |  | 86.0 |
| frozen | 0.01 |  | 85.8 |
| finetune | 0.003 | 1e-05 | 83.0 |
| finetune | 0.003 | 3e-05 | 86.1 |
| finetune | 0.003 | 0.0001 | 90.0 |
| finetune | 0.003 | 0.0003 | 91.3 |

## Main result: test accuracy (%), mean ± std over 3 seeds

| Labels / class | From scratch | Frozen backbone + new head | Full fine-tuning | FT − frozen | FT − scratch |
|---|---|---|---|---|---|
| 10 (n = 100) | 60.5 ± 0.7 | 79.0 ± 1.1 | 82.0 ± 0.2 | +2.9 | +21.4 |
| 25 (n = 250) | 70.4 ± 0.8 | 83.3 ± 0.6 | 87.0 ± 0.9 | +3.8 | +16.6 |
| 50 (n = 500) | 75.5 ± 0.1 | 86.2 ± 0.6 | 90.8 ± 1.2 | +4.6 | +15.3 |
| 100 (n = 1000) | 80.3 ± 1.7 | 87.6 ± 0.9 | 92.8 ± 0.8 | +5.2 | +12.5 |
| 250 (n = 2500) | 82.9 ± 1.2 | 89.3 ± 0.2 | 94.5 ± 0.4 | +5.2 | +11.6 |
| 500 (n = 5000) | 85.5 ± 0.1 | 89.9 ± 0.3 | 95.6 ± 0.2 | +5.7 | +10.1 |

## Log-linear fit of the gaps:  gap = a + b log10(labels per class)

| Gap | a (pp) | b (pp per decade) | gap = 0 at k* labels / class |
|---|---|---|---|
| ft_minus_scratch | 26.4 | -6.3 | 14,901 |
| frozen_minus_scratch | 24.8 | -7.9 | 1,353 |
| ft_minus_frozen | 1.6 | +1.6 | never (gap grows) |

## Paired differences per seed (pp), mean / std

```
       ft_minus_frozen       ft_minus_scratch       frozen_minus_scratch      
                  mean   std             mean   std                 mean   std
budget                                                                        
10                2.94  0.95            21.43  0.90                18.49  1.80
25                3.75  0.97            16.59  0.68                12.83  0.39
50                4.61  0.58            15.31  1.32                10.70  0.74
100               5.18  0.99            12.55  2.15                 7.37  1.18
250               5.23  0.26            11.60  1.42                 6.36  1.18
500               5.72  0.28            10.09  0.29                 4.37  0.40
```

Mean wall-clock minutes per run: scratch 2.69, frozen 0.50, finetune 2.67

## Extra: fine-tuning with larger backbone learning rates (test %, 1 seeds)

| Labels / class | lr_b = 0.0003 | lr_b = 0.001 | lr_b = 0.003 | lr_b = 0.01 | frozen (ref.) |
|---|---|---|---|---|---|
| 10 | 82.1 | 80.3 | 76.6 | 64.6 | 80.2 |
| 50 | 91.3 | 91.0 | 91.0 | 77.4 | 86.6 |
| 100 | 91.9 | 93.9 | 92.7 | 89.0 | 87.4 |

## Extra: backbone ablation, test % (same 1 seeds for both)

| Labels / class | resnet18 scratch | resnet18 frozen | resnet18 finetune | mobilenet_v2 scratch | mobilenet_v2 frozen | mobilenet_v2 finetune |
|---|---|---|---|---|---|---|
| 10 | 60.0 | 80.2 | 82.1 | 48.5 | 77.5 | 79.6 |
| 50 | 75.6 | 86.6 | 91.3 | 61.2 | 81.5 | 90.2 |
| 100 | 81.1 | 87.4 | 91.9 | 65.7 | 83.5 | 91.7 |

