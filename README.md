# mlops-project
MLOps project with model training pipeline

mlops-project/
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── data/
│   ├── raw/
│   │   └── data.csv
│   └── processed/
│
├── models/
│
├── notebooks/
│   └── experimentation.ipynb
│
├── src/
│   ├── data_ingestion.py
│   ├── preprocess.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
│
├── mlruns/
│
├── dvc.yaml
├── dvc.lock
├── params.yaml
├── requirements.txt
├── .gitignore
├── README.md
└── setup.py



1. Create Project
mkdir mlops-project
cd mlops-project

git init
2. Create Virtual Environment
Windows
python -m venv .venv
.venv\Scripts\activate
Linux/Mac
python3 -m venv .venv
source .venv/bin/activate
3. Install Dependencies
pip install pandas numpy scikit-learn mlflow dvc

Generate requirements:

pip freeze > requirements.txt
4. Initialize DVC
dvc init
git add .
git commit -m "Initialize DVC"
5. Add Dataset
mkdir data

Place dataset:

data/raw/data.csv

Track with DVC:

dvc add data/raw/data.csv

Commit:

git add data/raw/data.csv.dvc .gitignore
git commit -m "Track dataset using DVC"
6. Training Script

src/train.py

import mlflow
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

df = pd.read_csv("data/raw/data.csv")

X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

mlflow.set_experiment("Customer Churn")

with mlflow.start_run():

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    accuracy = accuracy_score(y_test, preds)

    mlflow.log_param("n_estimators", 100)
    mlflow.log_metric("accuracy", accuracy)

    mlflow.sklearn.log_model(
        model,
        "random_forest_model"
    )

    print("Accuracy:", accuracy)
7. Run MLflow

Start tracking server:

mlflow ui

Open:

http://localhost:5000

Train:

python src/train.py
8. DVC Pipeline

Create dvc.yaml

stages:
  train:
    cmd: python src/train.py
    deps:
      - src/train.py
      - data/raw/data.csv
    outs:
      - models

Run:

dvc repro

Commit:

git add .
git commit -m "Add DVC pipeline"
9. GitHub Repository

Create repository on GitHub

Add remote:

git remote add origin https://github.com/JagatjyotiMohanty007/mlops-project.git

Push:

git branch -M main

git push -u origin main
10. GitHub Actions CI/CD

Create:

.github/workflows/ci.yml
name: MLOps CI

on:
  push:
    branches:
      - main

jobs:
  train:
    runs-on: ubuntu-latest

    steps:

      - name: Checkout Code
        uses: actions/checkout@v4

      - name: Setup Python
        uses: actions/setup-python@v5
        with:
          python-version: "3.12"

      - name: Install Dependencies
        run: |
          pip install -r requirements.txt

      - name: Run Training
        run: |
          python src/train.py

Commit:

git add .
git commit -m "Add GitHub Actions CI pipeline"
git push
11. Typical Daily Workflow

When modifying code:

git status

git add .

git commit -m "Improve model training"

git push

When dataset changes:

dvc add data/raw/data.csv

git add data/raw/data.csv.dvc

git commit -m "Update dataset version"

git push

When rerunning pipeline:

dvc repro

When viewing experiments:

mlflow ui
Interview-Level MLOps Stack
Component	Tool
Source Control	Git, GitHub
Experiment Tracking	MLflow
Data Versioning	DVC
CI/CD	GitHub Actions
Model Training	Scikit-Learn
Containerization	Docker
Deployment	FastAPI
Orchestration	Airflow
Monitoring	Prometheus, Grafana
Cloud	AWS, Azure, GCP

