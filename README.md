# gnn-molecular-property-prediction
End-to-end 3-layer Graph Convolutional Network (GCN) pipeline in PyTorch Geometric &amp; RDKit for ESOL aqueous solubility regression and multi-task Tox21 toxicity screening.
# GNN Drug Discovery & Molecular Property Prediction

An end-to-end **Graph Neural Network (GCN)** pipeline built with **PyTorch Geometric** and **RDKit** for predicting molecular properties directly from chemical graphs—bypassing fixed handcrafted fingerprints.

The project benchmarks a 3-layer GCN architecture across two standard **MoleculeNet** tasks:
1. **Aqueous Solubility Regression (ESOL):** 1,128 compounds (LogS).
2. **Multi-Task Toxicity Screening (Tox21):** 12 simultaneous binary bio-assay targets with missing label masking.

---

## Key Results

| Task | Dataset | Model | Primary Metric | Training Score | Test Performance |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Solubility Regression | ESOL (1,128 compounds) | 3-Layer GCN | MAE / MSE | 1.4268 MSE | **0.9900 MAE** |
| Toxicity Screening | Tox21 (12 Bio-Assays) | Multi-Task GCN | Mean ROC-AUC | 0.2324 BCE Loss | **0.7417 ROC-AUC** |

### Real Pharmaceutical Case Studies (ESOL GCN Inference)
Qualitative solubility predictions from SMILES strings converted into PyTorch Geometric graph objects via RDKit:

| Compound | SMILES | Predicted LogS | Solubility Interpretation |
| :--- | :--- | :--- | :--- |
| **Caffeine** | `CN1C=NC2=C1C(=O)N(C(=O)N2C)C` | **-0.909** | Moderately Soluble |
| **Aspirin** | `CC(=O)OC1=CC=CC=C1C(=O)O` | **-1.696** | Slightly Soluble |
| **Ibuprofen** | `CC(C)CC1=CC=C(C=C1)C(C)C(=O)O` | **-2.207** | Lipophilic / Low Water Solubility |

---

## Methodology & Architecture

1. **Graph Construction (`RDKit`):** SMILES strings are parsed into undirected molecular graphs where atoms act as nodes (atomic number, degree, formal charge, hybridization, aromaticity) and chemical bonds act as edges.
2. **3-Layer GCN Backbone (`PyTorch Geometric`):** Three `GCNConv` message-passing layers (`hidden_channels = 64`) with ReLU activations iteratively aggregate local atomic neighborhood information across chemical bonds.
3. **Global Pooling & Head:** `global_mean_pool` summarizes node embeddings into a single graph-level vector, followed by dropout (`p = 0.2`) and a linear prediction head (1 output for ESOL regression; 12 outputs for Tox21 multi-task classification).
4. **Handling Sparse Labels (Tox21):** Uses a custom **Masked Binary Cross-Entropy loss (`BCEWithLogitsLoss`)** to ignore missing (`NaN`) experimental assay measurements during backpropagation and evaluation.

---

## Repository Contents

* [Colab Notebook (.ipynb)](https://github.com/yerrapragadam-web/gnn-molecular-property-prediction/blob/main/solubitlity_and_toxicity.ipynb) — Complete runnable code for ESOL training, drug case-study inference, and Tox21 multi-task toxicity screening.
* [Project Technical Report (PDF)](https://github.com/yerrapragadam-web/gnn-molecular-property-prediction/blob/main/GNN_Drug_Discovery_Report%20(3).pdf) — 2-page summary of architecture, training progression, and benchmark metrics.

---

## Tech Stack
`Python` | `PyTorch` | `PyTorch Geometric` | `RDKit` | `scikit-learn` | `NumPy`

## Quick Notes & Planned Extensions
* **Scaffold Splitting:** Replace random 80/20 splits with Bemis-Murcko scaffold splits to evaluate true out-of-distribution generalization.
* **Bond Features & Edge Attention:** Upgrade from `GCNConv` to **GIN / GAT / MPNN** layers to explicitly incorporate bond order, stereochemistry, and ring membership.
* **Multi-Seed Validation:** Report mean ± standard deviation across 5 random seeds for robust benchmarking.
