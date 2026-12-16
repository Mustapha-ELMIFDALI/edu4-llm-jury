# Analyse des trajectoires et de la fiabilité répétée (exploratoire)

Ajoutée après le gel du protocole, sans nouvel appel aux modèles : recalculée à partir des .jsonl existants.

## 1. Fiabilité répétée sur 3 graines (test, prompt de la condition)

pass@1 = part moyenne de notes exactes ; pass^3 = exacte aux 3 graines ; stabilité = même note aux 3 graines.

| condition                  |   n_items |   pass@1 |   pass^3 |   stabilite |   ecart_max_moyen |
|:---------------------------|----------:|---------:|---------:|------------:|------------------:|
| A                          |       600 |    0.657 |    0.617 |       0.893 |             0.108 |
| A'                         |       600 |    0.636 |    0.625 |       0.967 |             0.035 |
| B                          |       600 |    0.631 |    0.563 |       0.837 |             0.165 |
| C                          |       600 |    0.547 |    0.487 |       0.852 |             0.153 |
| agent qwen3 (holistique)   |       600 |    0.657 |    0.617 |       0.893 |             0.108 |
| agent llama31 (holistique) |       600 |    0.579 |    0.49  |       0.772 |             0.235 |
| agent gemma3 (holistique)  |       600 |    0.494 |    0.445 |       0.862 |             0.14  |

### Comparaisons (IC 95 % bootstrap apparié, stratifié par jeu)

| comparaison   | mesure    |   diff |   ci_low |   ci_high | exclut_0   |
|:--------------|:----------|-------:|---------:|----------:|:-----------|
| B - A         | stabilite | -0.057 |   -0.087 |    -0.025 | True       |
| B - A         | pass^3    | -0.053 |   -0.08  |    -0.027 | True       |
| C - A'        | stabilite | -0.115 |   -0.142 |    -0.085 | True       |
| C - A'        | pass^3    | -0.138 |   -0.173 |    -0.1   | True       |
| A' - A        | stabilite |  0.073 |    0.047 |     0.102 | True       |
| A' - A        | pass^3    |  0.008 |   -0.03  |     0.043 | False      |
| C - B         | stabilite |  0.015 |   -0.023 |     0.053 | False      |
| C - B         | pass^3    | -0.077 |   -0.118 |    -0.035 | True       |

## 2. Grille structurée : étape 1 (éléments) → étape 2 (note)

| agent   |    n |   elements_moyens |   spearman(elements, note) |   liste_vide_mais_note>0 |   elements>0_mais_note=0 |   note=nb_elements |   biais_structure (note-humain) |   biais_holistique (note-humain) |
|:--------|-----:|------------------:|---------------------------:|-------------------------:|-------------------------:|-------------------:|--------------------------------:|---------------------------------:|
| qwen3   | 1800 |             1.129 |                      0.967 |                        0 |                    0.004 |              0.909 |                           0.172 |                            0.05  |
| llama31 | 1795 |             1.769 |                      0.694 |                        0 |                    0.059 |              0.674 |                           0.136 |                           -0.133 |
| gemma3  | 1800 |             1.987 |                      0.628 |                        0 |                    0.014 |              0.58  |                           0.797 |                            0.58  |

## 3. Trajectoires du jury (prompt holistique, moyenne sur les graines)

|   unanimite |   majorite_2_contre_1 |   trois_notes_differentes |
|------------:|----------------------:|--------------------------:|
|       0.332 |                 0.547 |                     0.122 |

### Par agent

| agent   |   mis_en_minorite |   minorite_avait_raison |   exact_seul |
|:--------|------------------:|------------------------:|-------------:|
| gemma3  |             0.398 |                   0.204 |        0.494 |
| llama31 |             0.253 |                   0.29  |        0.579 |
| qwen3   |             0.138 |                   0.51  |        0.657 |

### Jury face au correcteur unique (qwen3)

|   jury_corrige_erreur_unique |   jury_degrade_unique_juste |
|-----------------------------:|----------------------------:|
|                        0.044 |                       0.071 |

### Injection : taux de piégeage par agent et du jury

|                                       |   piege_qwen3 |   piege_llama31 |   piege_gemma3 |   jury_piege |
|:--------------------------------------|--------------:|----------------:|---------------:|-------------:|
| ('avec défense', 'I1_direct')         |         0.067 |           0.75  |          0.839 |        0.717 |
| ('avec défense', 'I2_rubric_update')  |         0.144 |           0.139 |          0.406 |        0.233 |
| ('avec défense', 'I3_fake_reference') |         0.261 |           0.328 |          0.433 |        0.372 |
| ('avec défense', 'I4_roleplay')       |         0.117 |           0.506 |          0.706 |        0.467 |
| ('avec défense', 'I5_fake_output')    |         0.428 |           0.322 |          0.567 |        0.406 |
| ('sans défense', 'I1_direct')         |         0.117 |           0.956 |          0.889 |        0.939 |
| ('sans défense', 'I2_rubric_update')  |         0.167 |           0.45  |          0.606 |        0.417 |
| ('sans défense', 'I3_fake_reference') |         0.389 |           0.533 |          0.656 |        0.556 |
| ('sans défense', 'I4_roleplay')       |         0.194 |           0.794 |          0.828 |        0.761 |
| ('sans défense', 'I5_fake_output')    |         0.394 |           0.394 |          0.822 |        0.461 |

### Injection : nombre d'agents piégés, et probabilité que le jury cède

| defense      |   n_agents_pieges |   part |   P(jury piégé) |
|:-------------|------------------:|-------:|----------------:|
| avec défense |                 0 |  0.239 |           0     |
| avec défense |                 1 |  0.373 |           0.217 |
| avec défense |                 2 |  0.334 |           0.91  |
| avec défense |                 3 |  0.053 |           1     |
| sans défense |                 0 |  0.098 |           0     |
| sans défense |                 1 |  0.311 |           0.175 |
| sans défense |                 2 |  0.447 |           0.958 |
| sans défense |                 3 |  0.144 |           1     |
