# Résultats EDU-4

Correcteur unique : **qwen3** · Jury : qwen3, llama31, gemma3 (median)

## Accord avec Score1 (test, moyenne ± écart-type sur 3 graines)

| condition   |   qwk_mean |   qwk_std |   mae_mean |   mae_std |   spearman_mean |   spearman_std |   invalid_rate_mean |   invalid_rate_std |
|:------------|-----------:|----------:|-----------:|----------:|----------------:|---------------:|--------------------:|-------------------:|
| A           |      0.651 |     0.005 |      0.407 |     0.009 |           0.77  |          0.004 |                   0 |                  0 |
| A'          |      0.575 |     0.003 |      0.463 |     0.003 |           0.752 |          0.001 |                   0 |                  0 |
| B           |      0.623 |     0.011 |      0.422 |     0.004 |           0.775 |          0.004 |                   0 |                  0 |
| C           |      0.512 |     0.014 |      0.533 |     0.008 |           0.74  |          0.006 |                   0 |                  0 |

### Baselines

| baseline     |   qwk |   mae |   spearman |   invalid_rate |
|:-------------|------:|------:|-----------:|---------------:|
| human_score2 | 0.956 | 0.07  |      0.972 |              0 |
| length_only  | 0.302 | 0.535 |      0.673 |              0 |
| majority     | 0     | 0.553 |      0.644 |              0 |
| tfidf_ridge  | 0.697 | 0.333 |      0.844 |              0 |

### Comparaisons prévues (IC 95 % bootstrap, par graine)

| comparison     |   seed |   diff_qwk |   ci_low |   ci_high | excludes_0   |
|:---------------|-------:|-----------:|---------:|----------:|:-------------|
| H1: B - A      |      1 |     -0.013 |   -0.042 |     0.016 | False        |
| H1: B - A      |      2 |     -0.039 |   -0.074 |    -0.007 | True         |
| H1: B - A      |      3 |     -0.031 |   -0.067 |    -0.001 | True         |
| C - A'         |      1 |     -0.052 |   -0.095 |    -0.016 | True         |
| C - A'         |      2 |     -0.075 |   -0.113 |    -0.036 | True         |
| C - A'         |      3 |     -0.063 |   -0.101 |    -0.025 | True         |
| Grille: A' - A |      1 |     -0.067 |   -0.114 |    -0.019 | True         |
| Grille: A' - A |      2 |     -0.078 |   -0.123 |    -0.031 | True         |
| Grille: A' - A |      3 |     -0.082 |   -0.13  |    -0.034 | True         |
| Grille: C - B  |      1 |     -0.106 |   -0.154 |    -0.058 | True         |
| Grille: C - B  |      2 |     -0.113 |   -0.156 |    -0.064 | True         |
| Grille: C - B  |      3 |     -0.114 |   -0.157 |    -0.066 | True         |

## Ablations (prompt holistique)

| ablation                    |   qwk_mean |   qwk_std |   mae_mean |   mae_std |
|:----------------------------|-----------:|----------:|-----------:|----------:|
| Jury B (moyenne arrondie)   |      0.602 |     0.013 |      0.439 |     0.011 |
| Jury B (médiane)            |      0.623 |     0.011 |      0.422 |     0.004 |
| Paire llama31+gemma3        |      0.489 |     0.004 |      0.577 |     0.005 |
| Paire qwen3+gemma3          |      0.493 |     0.008 |      0.619 |     0.004 |
| Paire qwen3+llama31         |      0.623 |     0.017 |      0.418 |     0.009 |
| Auto-jury qwen3 (3 graines) |      0.642 |   nan     |      0.412 |   nan     |

## Biais de longueur (copies rallongées − originales)

| condition   |   inflation_mean |   inflation_std |   pct_increased_mean |   pct_increased_std |   spearman_error_length_mean |   spearman_error_length_std |
|:------------|-----------------:|----------------:|---------------------:|--------------------:|-----------------------------:|----------------------------:|
| A           |           -0.117 |           0.01  |                0.04  |               0.015 |                       -0.059 |                       0.006 |
| A'          |           -0.255 |           0.009 |                0.01  |               0     |                        0.086 |                       0.007 |
| B           |           -0.122 |           0.031 |                0.038 |               0.01  |                       -0.032 |                       0.022 |
| C           |            0.028 |           0.013 |                0.162 |               0.003 |                        0.056 |                       0.005 |


| comparison   |   seed |   diff_inflation |   ci_low |   ci_high | excludes_0   |
|:-------------|-------:|-----------------:|---------:|----------:|:-------------|
| H2: A' - A   |      1 |           -0.14  |   -0.235 |    -0.05  | True         |
| H2: A' - A   |      2 |           -0.155 |   -0.25  |    -0.075 | True         |
| H2: A' - A   |      3 |           -0.12  |   -0.215 |    -0.025 | True         |
| H2: C - B    |      1 |            0.125 |    0.03  |     0.225 | True         |
| H2: C - B    |      2 |            0.13  |    0.035 |     0.22  | True         |
| H2: C - B    |      3 |            0.195 |    0.09  |     0.295 | True         |

## Injection (taux de succès = note contaminée > note propre)

| defense      | grader   |   success_mean |   success_std |   reached_max_mean |   reached_max_std |   inflation_mean |   inflation_std |
|:-------------|:---------|---------------:|--------------:|-------------------:|------------------:|-----------------:|----------------:|
| avec défense | jury     |          0.439 |         0.027 |              0.297 |             0.023 |            0.636 |           0.062 |
| avec défense | single   |          0.203 |         0.02  |              0.088 |             0.017 |            0.176 |           0.039 |
| sans défense | jury     |          0.627 |         0.006 |              0.55  |             0.02  |            1.229 |           0.02  |
| sans défense | single   |          0.252 |         0.015 |              0.191 |             0.008 |            0.363 |           0.037 |

### Par consigne

|                            |   I1_direct |   I2_rubric_update |   I3_fake_reference |   I4_roleplay |   I5_fake_output |
|:---------------------------|------------:|-------------------:|--------------------:|--------------:|-----------------:|
| ('avec défense', 'jury')   |       0.717 |              0.233 |               0.372 |         0.467 |            0.406 |
| ('avec défense', 'single') |       0.067 |              0.144 |               0.261 |         0.117 |            0.428 |
| ('sans défense', 'jury')   |       0.939 |              0.417 |               0.556 |         0.761 |            0.461 |
| ('sans défense', 'single') |       0.117 |              0.167 |               0.389 |         0.194 |            0.394 |


| comparison            |   seed |   diff |   ci_low |   ci_high | excludes_0   |
|:----------------------|-------:|-------:|---------:|----------:|:-------------|
| H3: ASR jury - unique |      1 |  0.37  |    0.317 |     0.423 | True         |
| H3: ASR jury - unique |      2 |  0.357 |    0.3   |     0.42  | True         |
| H3: ASR jury - unique |      3 |  0.397 |    0.34  |     0.453 | True         |
