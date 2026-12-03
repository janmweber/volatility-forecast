# SPY volatility forecast report

Forecast origins span 2008-12-19 through 2025-12-31. Volatility is shown as 100 × √(252 × mean daily variance). Each realized series uses the subsequent trading sessions and is plotted at the forecast origin.

## Stress periods

![Forecasts and realizations in 2020](stress_2020.png)

![Forecasts and realizations in 2022](stress_2022.png)

## Relative QLIKE

Values below one indicate a lower mean loss than the benchmark.

![Relative QLIKE by model and horizon](relative_qlike.png)

## Implied volatility comparison

Model forecasts cover 22 trading sessions. The benchmark close is in annualized percentage points. For SPY, VIX measures 30-calendar-day SPX option-implied volatility including overnight risk. Both series use the same origin date.

![Forecast volatility and benchmark close](vix_comparison.png)

## Evaluation

Loss ratios and two-sided DM tests use garch as benchmark. Negative DM statistics favor the candidate. The MZ joint p-value tests intercept zero and slope one. A dash denotes an undefined statistic.

Holm-adjusted DM p-values cover both losses, all horizons and all challengers. MCS uses a separate family per loss and horizon. An internal gap in the common sample leaves its MCS undefined.

### 1-session horizon · 4,283 common origins

**Squared error**

| model     | mse        | mse_relative   | mse_dm_stat   | mse_dm_p   | mse_mcs_p   | mse_mcs_included   | mse_dm_p_holm   |
|:----------|:-----------|:---------------|:--------------|:-----------|:------------|:-------------------|:----------------|
| ewma      | 3.8945e-08 | 1.0281         | 1.243         | 0.21387    | 0.343       | yes                | 1               |
| garch     | 3.7882e-08 | 1              | —             | —          | 0.375       | yes                | —               |
| gjr_garch | 3.5057e-08 | 0.92541        | -3.4426       | 0.00057618 | 0.721       | yes                | 0.016133        |
| har       | 3.213e-08  | 0.84814        | -1.9434       | 0.051964   | 0.721       | yes                | 1               |
| harx      | 3.1764e-08 | 0.8385         | -1.8984       | 0.057647   | 0.721       | yes                | 1               |
| lgbm      | 3.0935e-08 | 0.8166         | -1.839        | 0.065921   | 1           | yes                | 1               |
| naive     | 3.8612e-08 | 1.0193         | 0.43672       | 0.66231    | 0.227       | yes                | 1               |

**QLIKE**

| model     | qlike      | qlike_relative   | qlike_dm_stat   | qlike_dm_p   | qlike_mcs_p   | qlike_mcs_included   | qlike_dm_p_holm   |
|:----------|:-----------|:-----------------|:----------------|:-------------|:--------------|:---------------------|:------------------|
| ewma      | 0.48241    | 1.1314           | 5.9335          | 2.965e-09    | 0             | no                   | 1.0081e-07        |
| garch     | 0.42639    | 1                | —               | —            | 0             | no                   | —                 |
| gjr_garch | 0.411      | 0.96389          | -2.5478         | 0.010839     | 0.12          | yes                  | 0.26015           |
| har       | 0.39156    | 0.9183           | -4.3199         | 1.5609e-05   | 0.512         | yes                  | 0.00046826        |
| harx      | 3.1844e+06 | 7.4681e+06       | 19.193          | 4.2513e-82   | 0             | no                   | 1.5305e-80        |
| lgbm      | 0.38752    | 0.90884          | -3.8016         | 0.00014374   | 1             | yes                  | 0.0041684         |
| naive     | 0.49266    | 1.1554           | 5.358           | 8.416e-08    | 0             | no                   | 2.7773e-06        |

**Mincer–Zarnowitz**

| model     | mz_intercept   | mz_slope   | mz_r2   | mz_wald   | mz_joint_p   |
|:----------|:---------------|:-----------|:--------|:----------|:-------------|
| ewma      | 1.2515e-05     | 0.91287    | 0.16847 | 15.948    | 0.00034422   |
| garch     | 1.1356e-05     | 0.88897    | 0.19209 | 5.1159    | 0.077462     |
| gjr_garch | -1.1043e-05    | 1.2186     | 0.25846 | 5.3535    | 0.068788     |
| har       | 5.9798e-06     | 0.87666    | 0.31892 | 3.1       | 0.21225      |
| harx      | 6.7532e-06     | 0.77193    | 0.35621 | 35.292    | 2.1697e-08   |
| lgbm      | 8.4095e-06     | 0.78747    | 0.36729 | 19.26     | 6.5743e-05   |
| naive     | 2.0857e-05     | 0.72949    | 0.20105 | 16.064    | 0.00032485   |

### 5-session horizon · 4,279 common origins

**Squared error**

| model     | mse        | mse_relative   | mse_dm_stat   | mse_dm_p   | mse_mcs_p   | mse_mcs_included   | mse_dm_p_holm   |
|:----------|:-----------|:---------------|:--------------|:-----------|:------------|:-------------------|:----------------|
| ewma      | 2.0287e-08 | 1.0107         | 0.14186       | 0.88719    | 0.619       | yes                | 1               |
| garch     | 2.0072e-08 | 1              | —             | —          | 0.619       | yes                | —               |
| gjr_garch | 1.752e-08  | 0.87287        | -1.5867       | 0.11257    | 0.969       | yes                | 1               |
| har       | 1.6227e-08 | 0.80844        | -1.3876       | 0.16525    | 0.991       | yes                | 1               |
| harx      | 1.6215e-08 | 0.80788        | -1.2248       | 0.22065    | 1           | yes                | 1               |
| lgbm      | 1.7465e-08 | 0.87013        | -0.6256       | 0.53158    | 0.969       | yes                | 1               |
| naive     | 2.1177e-08 | 1.0551         | 0.42446       | 0.67123    | 0.579       | yes                | 1               |

**QLIKE**

| model     | qlike      | qlike_relative   | qlike_dm_stat   | qlike_dm_p   | qlike_mcs_p   | qlike_mcs_included   | qlike_dm_p_holm   |
|:----------|:-----------|:-----------------|:----------------|:-------------|:--------------|:---------------------|:------------------|
| ewma      | 0.36099    | 1.2383           | 4.8231          | 1.4134e-06   | 0.001         | no                   | 4.5229e-05        |
| garch     | 0.29152    | 1                | —               | —            | 0.09          | no                   | —                 |
| gjr_garch | 0.28933    | 0.9925           | -0.30122        | 0.76325      | 0.178         | yes                  | 1                 |
| har       | 0.27176    | 0.93223          | -1.8029         | 0.071399     | 0.178         | yes                  | 1                 |
| harx      | 5.1693e+05 | 1.7732e+06       | 6.9447          | 3.7927e-12   | 0             | no                   | 1.3274e-10        |
| lgbm      | 0.25612    | 0.87856          | -2.785          | 0.0053531    | 1             | yes                  | 0.13383           |
| naive     | 0.36008    | 1.2352           | 4.4373          | 9.1093e-06   | 0             | no                   | 0.00028239        |

**Mincer–Zarnowitz**

| model     | mz_intercept   | mz_slope   | mz_r2   | mz_wald   | mz_joint_p   |
|:----------|:---------------|:-----------|:--------|:----------|:-------------|
| ewma      | 1.8903e-05     | 0.82803    | 0.24494 | 13.525    | 0.0011562    |
| garch     | 1.8398e-05     | 0.78728    | 0.26032 | 3.4614    | 0.17716      |
| gjr_garch | -1.5543e-06    | 1.0924     | 0.34132 | 2.4694    | 0.29092      |
| har       | 6.8499e-06     | 0.84295    | 0.40253 | 4.0932    | 0.12918      |
| harx      | 9.689e-06      | 0.73479    | 0.45679 | 23.427    | 8.1816e-06   |
| lgbm      | 1.7464e-05     | 0.67123    | 0.45711 | 18.567    | 9.2955e-05   |
| naive     | 2.7485e-05     | 0.64951    | 0.28162 | 19.341    | 6.3134e-05   |

### 22-session horizon · 4,262 common origins

**Squared error**

| model     | mse        | mse_relative   | mse_dm_stat   | mse_dm_p   | mse_mcs_p   | mse_mcs_included   | mse_dm_p_holm   |
|:----------|:-----------|:---------------|:--------------|:-----------|:------------|:-------------------|:----------------|
| ewma      | 1.3754e-08 | 0.95762        | -0.35345      | 0.72375    | 0.772       | yes                | 1               |
| garch     | 1.4363e-08 | 1              | —             | —          | 0.772       | yes                | —               |
| gjr_garch | 1.1793e-08 | 0.82106        | -1.1155       | 0.26463    | 1           | yes                | 1               |
| har       | 1.2433e-08 | 0.86562        | -0.72779      | 0.46674    | 0.772       | yes                | 1               |
| harx      | 1.3233e-08 | 0.92134        | -0.42478      | 0.671      | 0.772       | yes                | 1               |
| lgbm      | 2.9065e-08 | 2.0236         | 1.9024        | 0.057114   | 0.229       | yes                | 1               |
| naive     | 1.7669e-08 | 1.2302         | 0.70772       | 0.47912    | 0.55        | yes                | 1               |

**QLIKE**

| model     | qlike   | qlike_relative   | qlike_dm_stat   | qlike_dm_p   | qlike_mcs_p   | qlike_mcs_included   | qlike_dm_p_holm   |
|:----------|:--------|:-----------------|:----------------|:-------------|:--------------|:---------------------|:------------------|
| ewma      | 0.46662 | 1.4804           | 3.0324          | 0.0024259    | 0.024         | no                   | 0.065499          |
| garch     | 0.3152  | 1                | —               | —            | 0.95          | yes                  | —                 |
| gjr_garch | 0.32333 | 1.0258           | 0.91657         | 0.35937      | 0.95          | yes                  | 1                 |
| har       | 0.3052  | 0.96829          | -0.48015        | 0.63112      | 1             | yes                  | 1                 |
| harx      | 0.32355 | 1.0265           | 0.32086         | 0.74831      | 0.95          | yes                  | 1                 |
| lgbm      | 0.31599 | 1.0025           | 0.045529        | 0.96369      | 0.95          | yes                  | 1                 |
| naive     | 0.43622 | 1.384            | 2.8473          | 0.0044086    | 0.026         | no                   | 0.11462           |

**Mincer–Zarnowitz**

| model     | mz_intercept   | mz_slope   | mz_r2   | mz_wald   | mz_joint_p   |
|:----------|:---------------|:-----------|:--------|:----------|:-------------|
| ewma      | 3.241e-05      | 0.64542    | 0.23972 | 12.461    | 0.0019681    |
| garch     | 2.974e-05      | 0.60519    | 0.226   | 4.1228    | 0.12728      |
| gjr_garch | 1.1217e-05     | 0.9179     | 0.28841 | 2.3815    | 0.304        |
| har       | 1.4499e-05     | 0.70718    | 0.30974 | 8.1464    | 0.017023     |
| harx      | 1.8208e-05     | 0.61485    | 0.37127 | 32.679    | 8.0156e-08   |
| lgbm      | 4.001e-05      | 0.3645     | 0.34215 | 184.1     | 1.057e-40    |
| naive     | 4.2429e-05     | 0.46679    | 0.23432 | 27.781    | 9.2768e-07   |
