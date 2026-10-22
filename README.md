# Telegram Censorship: Predicting Deleted Messages with Graph Neural Networks

A graph machine learning pipeline that predicts which Telegram messages get deleted, and imputes deletion labels for channels where they are missing.

**Project page:** https://parsa-kamali.de/projects/telegram-censorship-gnn.php

## Idea
Telegram discussions are modelled as graphs of users and messages connected by replies. Instead of a text-only classifier, the model uses:
- reply-chain structure and sender behaviour
- temporal activity patterns
- topic and propaganda labels

## Model
GATv2 graph attention network (PyTorch Geometric, with GraphSAGE layers and neighbour sampling), trained for an imbalanced deletion-classification task and compared with an XGBoost baseline. Evaluated with ROC-AUC and average precision, with a tuned decision threshold.

## Repository contents
| File | Description |
|---|---|
| `main.ipynb` | Feature engineering, graph construction, GNN training and evaluation |

## Tech stack
Python, PyTorch, PyTorch Geometric, XGBoost, pandas, NetworkX, scikit-learn

## Data
The Telegram message data is not included in this repository.
