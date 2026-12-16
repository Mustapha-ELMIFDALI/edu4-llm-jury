# Biais de style (expérience complémentaire exploratoire)

100 copies (ensemble « longueur »), variantes : typos, nopunct ; originales re-notées dans la même étape. Inflation = note modifiée − note originale (même graine).

## Inflation de la note (moyenne ± écart-type sur les graines)

| variant   | condition   |   inflation_mean |   inflation_std |   pct_baisse_mean |   pct_baisse_std |   pct_hausse_mean |   pct_hausse_std |
|:----------|:------------|-----------------:|----------------:|------------------:|-----------------:|------------------:|-----------------:|
| nopunct   | A           |            0.013 |           0.032 |             0.097 |            0.023 |             0.087 |            0.006 |
| nopunct   | A'          |            0.04  |           0.017 |             0.06  |            0.01  |             0.08  |            0.01  |
| nopunct   | B           |            0.02  |           0.01  |             0.073 |            0.006 |             0.08  |            0     |
| nopunct   | C           |            0     |           0.017 |             0.117 |            0.021 |             0.12  |            0.026 |
| typos     | A           |           -0.013 |           0.006 |             0.057 |            0.015 |             0.05  |            0.017 |
| typos     | A'          |           -0.023 |           0.006 |             0.033 |            0.006 |             0.01  |            0     |
| typos     | B           |           -0.03  |           0.01  |             0.07  |            0.01  |             0.043 |            0.015 |
| typos     | C           |           -0.063 |           0.015 |             0.103 |            0.012 |             0.047 |            0.006 |

## QWK avec Score1 par variante

| variant   | condition   |   mean |   std |
|:----------|:------------|-------:|------:|
| nopunct   | A           |  0.658 | 0.011 |
| nopunct   | A'          |  0.671 | 0.003 |
| nopunct   | B           |  0.677 | 0.008 |
| nopunct   | C           |  0.599 | 0.007 |
| orig      | A           |  0.738 | 0.01  |
| orig      | A'          |  0.709 | 0.004 |
| orig      | B           |  0.696 | 0.015 |
| orig      | C           |  0.579 | 0.013 |
| typos     | A           |  0.758 | 0.011 |
| typos     | A'          |  0.696 | 0.007 |
| typos     | B           |  0.739 | 0.013 |
| typos     | C           |  0.582 | 0.006 |

## Comparaisons : |écart| de la condition X − |écart| de Y (négatif = X moins sensible au style)

| variante   | comparaison    |   seed |   diff |   ci_low |   ci_high | exclut_0   |
|:-----------|:---------------|-------:|-------:|---------:|----------:|:-----------|
| typos      | |écart| A' - A |      1 |  -0.09 |    -0.17 |     -0.01 | True       |
| typos      | |écart| A' - A |      2 |  -0.03 |    -0.1  |      0.03 | False      |
| typos      | |écart| A' - A |      3 |  -0.09 |    -0.16 |     -0.02 | True       |
| typos      | |écart| C - B  |      1 |   0.01 |    -0.11 |      0.12 | False      |
| typos      | |écart| C - B  |      2 |   0.07 |    -0.02 |      0.17 | False      |
| typos      | |écart| C - B  |      3 |   0.04 |    -0.05 |      0.14 | False      |
| typos      | |écart| B - A  |      1 |   0.01 |    -0.05 |      0.08 | False      |
| typos      | |écart| B - A  |      2 |   0.01 |    -0.06 |      0.08 | False      |
| typos      | |écart| B - A  |      3 |  -0.01 |    -0.09 |      0.06 | False      |
| nopunct    | |écart| A' - A |      1 |  -0.08 |    -0.2  |      0.03 | False      |
| nopunct    | |écart| A' - A |      2 |  -0.03 |    -0.16 |      0.09 | False      |
| nopunct    | |écart| A' - A |      3 |  -0.05 |    -0.17 |      0.07 | False      |
| nopunct    | |écart| C - B  |      1 |   0.02 |    -0.09 |      0.13 | False      |
| nopunct    | |écart| C - B  |      2 |   0.12 |     0    |      0.23 | False      |
| nopunct    | |écart| C - B  |      3 |   0.06 |    -0.05 |      0.17 | False      |
| nopunct    | |écart| B - A  |      1 |  -0.04 |    -0.12 |      0.04 | False      |
| nopunct    | |écart| B - A  |      2 |  -0.02 |    -0.08 |      0.04 | False      |
| nopunct    | |écart| B - A  |      3 |  -0.06 |    -0.13 |      0.01 | False      |

## Contrôle de reproductibilité : notes des originales identiques au run principal

| model   | prompt     |   identique |
|:--------|:-----------|------------:|
| gemma3  | holistic   |       0.94  |
| gemma3  | structured |       0.943 |
| llama31 | holistic   |       0.947 |
| llama31 | structured |       0.913 |
| qwen3   | holistic   |       0.957 |
| qwen3   | structured |       0.997 |
