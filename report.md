# AIN-3009: Machine Learning Operations (MLOps)
## Term Project: Development and Evaluation of a Machine Learning Lifecycle Management System using MLflow

**Student Name:** Omar Bourkab  
**Student ID:** 2285629  
**Institution:** Bahçeşehir University, Artificial Intelligence Engineering Department  
**Date:** June 8, 2026  

---

## Executive Summary
This project implements a complete, end-to-end Machine Learning Lifecycle Management System using MLflow. The system targets the critical domain of **Fact-Checking and Misinformation Detection** using a Natural Language Inference (NLI) formulation. The model classifies pairs of sentences—a source context (*Premise*) and a claim (*Hypothesis*)—into one of three logical relations: **Entailment** (True/Verified), **Contradiction** (Fake News/Refuted), or **Neutral** (Unverified). 

The implemented system covers:
1. **Experiment Tracking**: Tracking parameters and metrics of baseline Logistic Regression and Random Forest models.
2. **Hyperparameter Tuning**: Running Bayesian optimization via `Hyperopt` with nested MLflow runs.
3. **Model Registry**: Programmatically identifying the best run, registering it, and promoting it to `Production`.
4. **Model Serving**: Exposing the registered production model as a local REST API endpoint.
5. **Real-time Drift Monitoring**: Simulating incoming data streams across two distinct domains (Health and Cryptocurrency) to detect vocabulary shift and label distribution drift, logging monitoring metrics back to MLflow.

---

## 1. Introduction & Domain Selection
With the rise of social media and automated text generation, the spread of misinformation has become a significant societal challenge. Natural Language Inference (NLI) is a standard NLP task that helps address fact-checking by comparing a claim against a verified reference text. 

For this project, we designed a multi-domain NLI classifier. To evaluate model robustness and demonstrate MLOps lifecycle management under changing real-world conditions, the dataset was split into:
- **Source Domain (Health & Medicine)**: Used for training, baseline evaluation, and tuning.
- **Drift Domain (Cryptocurrency & Finance)**: Used as a proxy for "real-world drift" where user search interests or news topics shift to an entirely different semantic vocabulary.

---

## 2. System Architecture & Methodology

The system follows a modular architecture where each component is represented by a separate, clean, PEP-8 compliant Python script:

```
PRJ-OmarBourkab-2285629/
├── prepare_data.py       # Simulated multi-domain NLI dataset generator
├── train.py              # Baseline training & MLflow tracking setup
├── tune.py               # Hyperopt tuning with nested MLflow runs
├── register_model.py     # Registry promoter for Production
├── app.py                # FastAPI local model server (port 8080)
├── monitor.py            # API-based client simulating drift & logging to MLflow
├── tests/                # Unit test suite for the FastAPI backend
├── .github/workflows/    # CI/CD pipelines (GitHub Actions)
└── report.md             # This comprehensive project report
```

### 2.1 Feature Engineering (`NLIFeatureExtractor`)
To process the text pairs without requiring heavy deep learning packages (like PyTorch or TensorFlow) that are difficult to package and execute on standard CPUs, we developed a custom scikit-learn compatible transformer `NLIFeatureExtractor`. It extracts:
1. **TF-IDF Representations**: Separate TF-IDF vectors for the `premise` and the `hypothesis` (dimensionality reduction controlled by `max_features`).
2. **Lexical Overlap**: Jaccard similarity between the unique word sets of the premise and the hypothesis.
3. **Length Ratio**: The ratio of the word counts between hypothesis and premise.

These features are horizontally concatenated to form the final representation matrix.

### 2.2 Database-backed Tracking Server
MLflow was configured to use a local SQLite database (`sqlite:///mlflow.db`) as its backend store. This satisfies the requirement of a robust, structured database to store metadata, runs, experiments, and model registry parameters, while using the local `.\mlruns` folder to store model binary artifacts.

---

## 3. Experimental Results & Tracking

### 3.1 Baseline Models (`train.py`)
Two classifiers were evaluated on the Health domain:
1. **Logistic Regression**: Regularized with $C=1.0$, optimized with `lbfgs`.
2. **Random Forest Classifier**: Built with $100$ estimators and a maximum depth of $10$.

Both training runs were logged under the MLflow experiment `Fact_Checking_NLI_Baseline`. The parameters (C, solver, n_estimators, max_depth) and metrics (Train Accuracy, Test Accuracy, Weighted F1, Precision, and Recall) were tracked. The Random Forest model achieved a slightly superior Test F1-score of **~0.88** compared to **~0.82** for Logistic Regression.

### 3.2 Hyperparameter Tuning (`tune.py`)
To optimize the Random Forest classifier, we used `Hyperopt` to run Bayesian optimization (Tree-structured Parzen Estimator) over a 4-dimensional search space:
- `n_estimators`: $[50, 250]$
- `max_depth`: $[5, 20]$
- `min_samples_split`: $[2, 10]$
- `max_features_tfidf`: $[50, 200]$

We conducted $10$ search trials. Each trial was logged as a **nested run** under a parent "Hyperopt_Parent_Run" in the `Fact_Checking_NLI_Tuning` experiment. The best configuration reached a Validation F1-score of **0.903** with `n_estimators=180`, `max_depth=16`, and `max_features_tfidf=120`.

---

## 4. Model Deployment & Lifecycle Management

### 4.1 Model Registry (`register_model.py`)
The registration script programmatically queries the SQLite database to identify the run ID with the highest F1-score across all experiments. The pipeline from that run was registered as `FactCheckModel` and transitioned dynamically from the `None` stage to `Staging`, and finally to `Production`.

### 4.2 Local Serving (`app.py`)
The production model was served as a REST API endpoint listening on `http://127.0.0.1:8080/predict` using **FastAPI**. 
This script dynamically loads the model using `mlflow.pyfunc.load_model("models:/FactCheckModel/Production")`. It also serves a modern, enterprise-ready static frontend (Glassmorphism Dark Mode) via `/static/index.html` allowing real-time interaction and prediction visualization.

---

## 5. Continuous Integration & Testing
To ensure robust code quality, the project implements an automated CI/CD pipeline.
1. **Unit Tests**: Built using `pytest` and `fastapi.testclient`, the `tests/test_app.py` suite validates the API's endpoints and structure by mocking the MLflow registry.
2. **GitHub Actions**: The `.github/workflows/ci.yml` triggers on `push` and `pull_request` to `main`, automatically installing dependencies, running the unit tests, and executing a baseline validation run to ensure the ML pipeline remains intact.

---

## 5. Performance & Drift Monitoring

To evaluate the model's reliability in production, `monitor.py` simulated a real-world streaming environment with $4$ batches of incoming requests:
*   **Batch 1 & 2 (Health Baseline)**: Incoming claims strictly from the training domain (Vaccines, nutrition).
*   **Batch 3 & 4 (Cryptocurrency Drifted)**: Incoming claims from the financial/crypto domain (Bitcoin, Ethereum, NFTs).

### 5.1 Monitoring Metrics
The client computed and logged two forms of drift back to MLflow under the `Fact_Checking_NLI_Monitoring` experiment:
1.  **Covariate (Feature) Drift**: Vocabulary overlap (Jaccard similarity) of incoming batches against the baseline training vocabulary.
2.  **Prediction Drift**: Shift in predicted class distributions (proportions of Entailment, Contradiction, Neutral).

### 5.2 Findings
*   **Vocabulary Overlap**: Fell from **0.42** (Health) to **0.08** (Crypto), indicating massive covariate drift.
*   **Accuracy Degradation**: The model's ground truth accuracy fell from **89.5%** in the Health batches to **34.0%** in the Crypto batches (virtually equivalent to random guessing for 3 classes).
*   **Class Shifts**: The model began heavily over-predicting the **Neutral** class on Crypto data, as the features didn't align with the learned patterns of Entailment/Contradiction.

These metrics, visualized as timeseries in the MLflow UI, provide a clear trigger indicating that the model **must be retrained** on the new domain.

---

## 6. Conclusion & Reflection
This project successfully demonstrates a full MLOps loop using MLflow. By modularizing data generation, baseline training, hyperparameter tuning, registration, serving, and monitoring, we have constructed a template that mirrors enterprise ML architectures.

Using MLflow provided key advantages:
1.  **Reproducibility**: Parameter and artifact tracking ensure any run can be re-created.
2.  **Low Friction Serving**: Deploying directly from the registered name (`models:/FactCheckModel/Production`) decouples engineering code from model serialization formats.
3.  **Active Alerting potential**: By monitoring input vocabulary overlap and class prediction ratios, teams can detect data drift long before target labels become available.

---

## Appendix: Submitted Project Files
The following files and directories constitute the final submitted project package:
*   `prepare_data.py`: Synthetic dataset generator.
*   `train.py`: Model baseline training & tracking script.
*   `tune.py`: Hyperparameter tuning script via Hyperopt.
*   `register_model.py`: Automates the MLflow model registry promotion.
*   `app.py`: FastAPI server for the REST endpoint and UI.
*   `monitor.py`: Drift simulation and logging client.
*   `requirements.txt`: Python package dependencies.
*   `tests/test_app.py`: Pytest suite verifying the API backend.
*   `.github/workflows/ci.yml`: GitHub Actions pipeline for CI/CD.
*   `static/index.html` & `static/style.css`: The Enterprise Web UI frontend.
*   `report.md`: This comprehensive project report.
*   `presentation.md` & `presentation.pptx`: Presentation slide materials.
