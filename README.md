# 🧠 Projet Deep Learning — EMSI Casablanca 2025-2026

Projet de fin de module **Deep Learning** — Filière IA et Data, EMSI Casablanca.

Conception, implémentation, comparaison et analyse critique de trois familles d'architectures de deep learning, appliquées à trois types de données réels : **tabulaire**, **image** et **séquentiel**.

## 🎯 Objectif

Démontrer qu'il n'existe pas d'architecture de deep learning universelle : le choix du modèle doit être guidé par la structure intrinsèque des données traitées.

| Partie | Type de données | Architecture | Dataset |
|---|---|---|---|
| **I** | Tabulaire | MLP (Perceptron multicouche) | Adult Income (UCI) |
| **II** | Image | CNN (LeNet + variantes) | Fashion-MNIST |
| **III** | Séquence / texte | RNN, LSTM, GRU, Seq2Seq | Traduction anglais → français |

## 📁 Contenu du dépôt

```
├── Partie1_MLP_Adult_Income_FINAL.ipynb        # Classification du revenu (MLP)
├── Partie2_CNN_FashionMNIST_FINAL_v2.ipynb     # Classification d'images (CNN)
├── Partie3_RNN_Seq2Seq_FINAL.ipynb             # Traduction automatique (RNN/Seq2Seq)
├── Rapport_Final_Deep_Learning_Salma_Chah.docx # Rapport académique complet (28 pages)
└── *.png                                       # Figures générées par les notebooks
```

## 🔑 Résultats clés

### Partie I — MLP / Adult Income
- **Accuracy** : 85,14 % — **F1-score macro** : 78,97 %
- Comparaison de 3 stratégies d'initialisation (Gaussienne, Constante, Xavier) → Xavier retenue
- Deux implémentations équivalentes : `nn.Sequential` et classe personnalisée `nn.Module`

### Partie II — CNN / Fashion-MNIST
- **CNN optimisé (ReLU + MaxPool)** : 88,5 % — **LeNet historique (Sigmoid + AvgPool)** : 72,9 %
- Étude expérimentale à 4 facteurs : padding, stride, nombre de filtres, convolution 1×1
- Implémentation manuelle de la corrélation croisée 2D et du pooling, validée contre PyTorch

### Partie III — RNN / LSTM / GRU / Seq2Seq
- Comparaison RNN vs LSTM vs GRU sur la modélisation de langage (perplexité)
- Système Seq2Seq complet (encodeur-décodeur) avec teacher forcing
- Décodage glouton vs Beam Search, évaluation par score BLEU

## 🛠️ Stack technique

- **Python 3.12** · **PyTorch 2.12** (CPU)
- `scikit-learn`, `pandas`, `matplotlib`, `seaborn`

## ⚠️ Limites assumées

- Entraînement effectué sur CPU uniquement, avec sous-échantillonnage pour la partie II afin de limiter les temps de calcul.
- Le corpus de traduction (partie III) est généré de façon synthétique : le téléchargement du corpus réel Tatoeba a échoué (erreur réseau), ce qui explique le score BLEU artificiellement élevé.

Ces limites sont discutées en détail et de façon transparente dans le rapport complet.

## 👤 Auteur

**Salma Chah** — Filière IA et Data, EMSI Casablanca — 2025-2026
