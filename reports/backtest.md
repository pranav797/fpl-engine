# Backtest

Every decision at GW o uses only pre-deadline features and models that never saw the season (data/models/eval, trained on seasons before 2024-25). Fresh £100m squad at GW1, then weekly transfers with free-transfer banking, -4 hits, selling-price rules, auto-subs and vice-captain. Chips are not played.

Strategies: **engine** = 5-GW optimizer on model xP (variant: hits valued at 8, not 4); **greedy** = same xP, next GW only; **form** = last-5 average points and **ppm** = season points per £m (both free transfers only); **random** = random legal squad held all season (mean of 3 seeds). Real managers (live season only) play chips; the strategies here do not.

## 2025-26 (GW1-38)

```
                     total  per_gw  hits  transfers
strategy                                           
engine              1956.0    51.5   7.0       44.0
form                1951.0    51.3   0.0       37.0
engine, hit cost 8  1945.0    51.2   0.0       37.0
greedy              1900.0    50.0   7.0       44.0
ppm                 1772.0    46.6   0.0       37.0
random               792.0    20.8   0.0        0.0
```

## 2026-27 (GW1-14)

```
                    total  per_gw  hits  transfers
strategy                                          
engine, hit cost 8  739.0    52.8   0.0       13.0
average manager     735.0    52.5   NaN        NaN
you                 701.0    50.1   NaN        NaN
greedy              697.0    49.8   0.0       13.0
engine              688.0    49.1   3.0       16.0
ppm                 671.0    47.9   0.0       13.0
form                626.0    44.7   0.0       13.0
random              325.7    23.3   0.0        0.0
```
