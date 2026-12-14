# Model card

Train: seasons < 2024-25 (938,288 rows), early stopping on 2024-25, test: 2025-26 (141,696 rows, all horizons). Per player-fixture points.

`last5` = mean of last 5 fixtures; `xP` = FPL's own expected points (h=1 only).

## Next-GW accuracy (h=1)

```
            h    MAE   RMSE  spearman
model                                
direct      1  1.007  1.948     0.697
decomposed  1  0.989  1.955     0.698
blend       1  0.997  1.949     0.698
last5       1  1.049  2.109     0.727
xP          1  1.070  2.372     0.760
```

## MAE by horizon

```
h               1      2      3      4      5
model                                        
blend       0.997  1.032  1.056  1.073  1.081
decomposed  0.989  1.025  1.048  1.065  1.073
direct      1.007  1.042  1.066  1.083  1.092
last5       1.049  1.085  1.111  1.127  1.138
xP          1.070    NaN    NaN    NaN    NaN
```

Selected for predictions: **decomposed**. q10-q90 interval coverage: 91.5% (target 80%; points are discrete, so ties at 0-2 pts inflate it).

## Top features (mean |SHAP|, direct model)

```
minutes_3          0.375
total_points_3     0.224
last_value         0.148
season_ppg         0.133
minutes_5          0.091
last_selected      0.080
season_mpg         0.069
was_home           0.069
played_3           0.062
total_points_10    0.060
opp_gf             0.060
total_points_5     0.033
minutes_10         0.026
opp_ga             0.022
bps_3              0.021
```
