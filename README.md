<div align="center">

# 🤖 AI Model Building & Development Bootcamp

### Tuwaiq Academy

A collection of all my projects and assignments from the **AI Model Building & Development Bootcamp** at Tuwaiq Academy, from data cleaning and classic machine learning onward.

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-2.x-150458?logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7-F7931E?logo=scikitlearn&logoColor=white)
![Status](https://img.shields.io/badge/bootcamp-in%20progress-brightgreen)

</div>

---

## 📂 Projects

| # | Project | Topic | Description | Highlights |
|:-:|---|:-:|---|---|
| 1 | [**Supervised ML Tasks**](machine_learning/supervised_ML_Tasks/) | Supervised Learning | Predict customer spending from messy e-commerce data. One **classification** project (will the customer be a high spender?) and one **regression** project (how much will they spend?). | 13 models compared · GridSearchCV tuning · best: **SVC** (ROC-AUC 0.764) and **SVR** (R² 0.467) |
| 2 | [**Unsupervised ML Task**](machine_learning/unsupervised_ML_Tasks/) | Unsupervised Learning | Segment the same customers with **no target**: clustering (K-Means, Hierarchical, DBSCAN), PCA and anomaly detection (Isolation Forest, LOF). | 3 customer segments · loyal high-value group has a **62%** high-spender rate · 13 unusual customers found |

> Each project lives in its own folder with its own README and notebooks. Click a project name to open it. Projects 1 and 2 use the same customer data, which is cleaned once by `machine_learning/supervised_ML_Tasks/data_prep.py`.

---

## 🗂️ Repository Structure

```
.
├── README.md                     ← you are here
└── machine_learning/
    ├── supervised_ML_Tasks/      ← Project 1: Supervised Learning
    │   ├── README.md
    │   ├── data_prep.py          (shared data cleaning)
    │   ├── data/
    │   ├── classification/
    │   └── regression/
    └── unsupervised_ML_Tasks/    ← Project 2: Unsupervised Learning
        ├── README.md
        └── customer_segmentation.ipynb
```

---

## 🚀 Getting Started

```bash
git clone https://github.com/Ilomilo8/AI-Model-Building-Development-Bootcamp---Tuwaiq-Academy.git
cd AI-Model-Building-Development-Bootcamp---Tuwaiq-Academy/machine_learning/supervised_ML_Tasks
pip install -r requirements.txt      # same packages for both ML projects
cd ..                                # then open any project folder
jupyter notebook
```

---

## 🛠️ Tech Stack

`Python` · `pandas` · `NumPy` · `scikit-learn` · `matplotlib` · `seaborn` · `Jupyter`

---

<div align="center">

**Built during the Tuwaiq Academy AI Bootcamp** 🇸🇦

</div>
