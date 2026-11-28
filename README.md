# Lab 3 – Deep Learning : modèles séquentiels pour le NLP arabe et génération de texte avec GPT-2

## 1. Objectif

Se familiariser avec PyTorch pour construire des architectures de réseaux de neurones profonds appliquées au traitement automatique du langage naturel, avec des modèles séquentiels :

- **Partie 1** : classification de textes arabes selon leur pertinence (RNN, BiRNN, GRU, LSTM).
- **Partie 2** : fine-tuning d'un modèle GPT-2 et génération de texte.

Outils : Google Colab (GPU T4), PyTorch, scikit-learn, NLTK, PyArabic, Qalsadi, Hugging Face Transformers, SacreBLEU, GitHub.

## 2. Contenu du dépôt

| Fichier | Description |
|---|---|
| `Lab3.ipynb` | Notebook complet (code et résultats) |
| `raw_arabic.csv` | Articles arabes collectés |
| `dataset.csv` | Dataset final (texte, score de pertinence) |
| `train.txt` | Corpus utilisé pour le fine-tuning de GPT-2 |
| `tuning_results.csv` | Résultats de la recherche d'hyperparamètres |
| `resultats_test.csv` | Résultats finaux sur le jeu de test |
| `courbes_avant_tuning.png` | Courbes de loss et de F1 de validation des 4 modèles |
| `matrices_confusion.png` | Matrices de confusion des 4 modèles sur le test |

## 3. Partie 1 : classification de textes arabes

### 3.1 Collecte des données (scraping)

- Thème choisi : **le thème de l'intelligence artificielle (« الذكاء الاصطناعي »)**.
- Outils : `requests` et `BeautifulSoup`.
- Sources : pages de recherche de **Hespress** (171 articles) et **Al Jazeera** (6 articles), soit **177 articles** au total. Medi1TV, Alyaoum24, Hibapress et Akhbarona n'ont pas donné de résultats exploitables (contenu chargé en JavaScript, blocage ou très peu de liens).
- Chaque article a été découpé en échantillons d'environ 100 mots (en gardant les morceaux d'au moins 40 mots), ce qui donne **1774 échantillons**. La colonne `article_id` conserve l'article d'origine.

### 3.2 Construction du score de pertinence (0 à 10)

Le score est calculé automatiquement : similarité cosinus **TF-IDF** entre chaque texte et une liste de mots-clés du thème (IA, apprentissage automatique, algorithmes, modèles, etc.), puis mise à l'échelle sur [0, 10] (coupure au 98e percentile).

Format du dataset : `Text | Score`. Les textes hors sujet reçoivent 0 et les textes centrés sur l'IA reçoivent 10 (par exemple, un texte sur la gouvernance de l'IA générative obtient 10, un texte sur les Phéniciens obtient 0).

La distribution est très déséquilibrée : **1062 textes ont un score égal à 0**, car la recherche ramène beaucoup d'articles hors sujet.

### 3.3 Pipeline de prétraitement NLP

1. Nettoyage : suppression des liens, des caractères latins et des chiffres, de la ponctuation et des symboles.
2. Normalisation arabe : suppression des voyelles brèves (tashkeel) et du tatweel, unification des formes d'alif.
3. Tokenisation (`wordpunct_tokenize`).
4. Suppression des **stop words** arabes (NLTK).
5. **Stemming** (ISRI Stemmer).
6. **Lemmatisation** (Qalsadi).
7. **Discrétisation** du score en 3 classes.

La version lemmatisée a été retenue pour l'entraînement. Les textes de moins de 10 tokens ont été supprimés, ce qui laisse **1773 échantillons**.

**Discrétisation du score** (seuils choisis après comparaison de plusieurs découpages, pour limiter le déséquilibre) :

| Classe | Signification | Score | Effectif | Part |
|---|---|---|---|---|
| 0 | Faible ou hors sujet | ≤ 0,5 | 1060 | 59,8 % |
| 1 | Moyenne | 0,5 à 4 | 436 | 24,6 % |
| 2 | Forte | > 4 | 277 | 15,6 % |

### 3.4 Préparation des données

- **Split par article** (`GroupShuffleSplit`) pour qu'aucun article ne soit présent à la fois dans le train et dans le test : train 1205, validation 246, test 322.
- Vocabulaire construit uniquement sur le train (mots présents au moins 2 fois) : **5541 mots**, avec `<pad>` et `<unk>`.
- Longueur maximale des séquences : `MAX_LEN = 90` (proche du 95e percentile, égal à 89).
- Poids de classes dans la loss (0,53 / 1,41 / 2,49) pour compenser le déséquilibre.

### 3.5 Modèles

Un même classifieur paramétrable : `Embedding(128)` → couche récurrente (`RNN`, `GRU` ou `LSTM`, éventuellement bidirectionnelle) → dropout → *mean pooling* sur les positions non-padding → couche linéaire (3 classes).

| Modèle | Paramètres |
|---|---|
| RNN | 742 659 |
| BiRNN | 776 067 |
| GRU | 808 707 |
| LSTM | 841 731 |

Entraînement : Adam, `CrossEntropyLoss` pondérée, *gradient clipping* (1.0), early stopping (patience 5) sur le **F1 macro de validation**.

**Résultats avant tuning (F1 macro en validation)** : GRU 0,663, LSTM 0,640, RNN 0,619, BiRNN 0,597.

![Courbes d'entraînement](courbes_avant_tuning.png)

### 3.6 Réglage des hyperparamètres

Grille testée pour chaque modèle (48 entraînements au total) : taux d'apprentissage {1e-3, 5e-4}, taille cachée {64, 128, 256}, dropout {0,3 ; 0,5}.

| Modèle | lr | Taille cachée | Dropout | F1 validation |
|---|---|---|---|---|
| RNN | 0,001 | 128 | 0,3 | 0,619 |
| BiRNN | 0,0005 | 256 | 0,5 | 0,623 |
| GRU | 0,001 | 64 | 0,3 | 0,690 |
| LSTM | 0,001 | 256 | 0,5 | 0,703 |

### 3.7 Évaluation finale sur le jeu de test

Métriques : accuracy, précision, rappel et F1 (moyenne macro). Le F1 macro est la métrique principale, car la classe « faible » représente environ 60 % des données et l'accuracy seule serait trompeuse.

| Modèle | Accuracy | Précision (macro) | Rappel (macro) | F1 (macro) |
|---|---|---|---|---|
| RNN | 0,553 | 0,523 | 0,546 | 0,527 |
| BiRNN | 0,593 | 0,549 | 0,556 | 0,552 |
| GRU | 0,627 | 0,574 | 0,558 | 0,562 |
| **LSTM** | **0,696** | **0,650** | **0,603** | **0,611** |

Rapport de classification du meilleur modèle (LSTM) :

| Classe | Précision | Rappel | F1 | Support |
|---|---|---|---|---|
| Faible | 0,75 | 0,93 | 0,83 | 164 |
| Moyenne | 0,59 | 0,53 | 0,56 | 88 |
| Forte | 0,60 | 0,34 | 0,44 | 70 |

![Matrices de confusion](matrices_confusion.png)

### 3.8 Analyse

- Le **LSTM est le meilleur modèle** sur le test (F1 macro 0,611), puis GRU, BiRNN et RNN. Les modèles à portes (LSTM, GRU) font mieux que le RNN simple.
- Le **RNN bidirectionnel n'apporte pas de gain net** ici. Les textes sont courts (environ 80 tokens) et la pertinence dépend surtout de la présence de mots-clés, pas de l'ordre.
- Le **GRU passe de 0,690 en validation à 0,562 sur le test** : le réglage des hyperparamètres s'est en partie adapté à une petite validation (246 échantillons). Les écarts entre modèles sont à interpréter avec prudence.
- La classe **« forte » est la plus difficile** (rappel 0,34 pour le LSTM) : elle est la moins représentée et se confond avec la classe « moyenne ».
- Les courbes montrent du **surapprentissage** (la loss d'entraînement tombe très bas alors que le F1 de validation stagne), ce qui est attendu avec environ 1200 échantillons d'entraînement.

### 3.9 Limites

- Le score de pertinence est **calculé automatiquement** (TF-IDF) et non annoté à la main, il reflète donc la présence de mots-clés plutôt qu'une pertinence sémantique réelle.
- Petit jeu de données, collecté presque uniquement sur un seul site (Hespress).
- Classes déséquilibrées, avec des proportions un peu différentes entre le train, la validation et le test à cause du split par article.
- **BLEU** n'est pas calculé pour la classification, car il mesure la qualité d'un texte généré. Il est calculé en Partie 2.

## 4. Partie 2 : fine-tuning de GPT-2 (génération de texte)

### 4.1 Modèle et données

- Modèle : **AraGPT2-base** (`aubmindlab/aragpt2-base`, 135 M de paramètres), un GPT-2 pré-entraîné sur de l'arabe. Il a été préféré au GPT-2 original, qui connaît très mal l'arabe. L'architecture est la même, chargée avec la bibliothèque `transformers` (successeur de `pytorch-transformers`).
- Dataset personnalisé : les textes pertinents (score ≥ 2) de nos données. **385 textes** pour le fine-tuning (`train.txt`) et **143 textes** du jeu de test pour l'évaluation.
- Fine-tuning : 3 époques, AdamW, lr = 5e-5, batch de 4, longueur maximale 128 tokens.

### 4.2 Résultats

| Époque | Loss |
|---|---|
| 1 | 6,7232 |
| 2 | 5,4316 |
| 3 | 4,8592 |

**Perplexité sur les textes du test : 221,19 avant fine-tuning, 105,31 après.** Le modèle s'est donc nettement adapté au domaine.

### 4.3 Génération de paragraphes à partir d'une phrase

Génération par échantillonnage (`top_k=50`, `top_p=0.95`, `temperature=0.8`, `no_repeat_ngram_size=3`).

Phrases de départ testées : « الذكاء الاصطناعي يغير », « تعمل الصين على إعداد », « أعلنت شركة ». Les paragraphes générés sont visibles dans les sorties du notebook `Lab3.ipynb`.

Les paragraphes générés sont fluides, en arabe correct et cohérents avec le thème. Le modèle peut toutefois inventer des faits (noms, dates, chiffres), comme tout modèle de langage : le texte est plausible, pas forcément vrai.

### 4.4 Score BLEU

Évaluation sur 30 textes du test : le modèle reçoit les 15 premiers mots et doit continuer le texte, la suite générée est comparée à la vraie suite.

**BLEU = 2,68**

Ce score est faible, ce qui est normal en génération libre : le modèle écrit un texte plausible mais différent du texte réel, et BLEU ne mesure que le recouvrement de mots, pas la qualité ni le sens. La perplexité est ici un indicateur plus parlant.

## 5. Synthèse : ce que j'ai appris

- **Construire un dataset NLP de bout en bout** : collecte web avec BeautifulSoup, nettoyage, découpage en échantillons et création d'un score de pertinence automatique.
- **Prétraiter l'arabe** : normalisation des lettres, suppression des diacritiques, stop words, stemming et lemmatisation, qui sont plus délicats que pour l'anglais.
- **Éviter les pièges d'évaluation** : séparer train, validation et test **par article** pour ne pas mélanger des morceaux d'un même article, et construire le vocabulaire sur le train seulement.
- **Gérer le déséquilibre des classes** avec des seuils adaptés, des poids de classes et le F1 macro, car l'accuracy seule est trompeuse.
- **Comparer RNN, BiRNN, GRU et LSTM** avec PyTorch : les mécanismes de portes aident à mieux apprendre, mais sur un petit jeu de données les écarts restent modestes.
- **Régler les hyperparamètres** sans surestimer les résultats : un bon score de validation ne garantit pas le même score sur le test.
- **Fine-tuner un modèle pré-entraîné** (GPT-2) sur un domaine précis, mesurer l'effet avec la perplexité (221 → 105) et générer du texte, tout en comprenant les limites de BLEU et le risque d'informations inventées.
- 
