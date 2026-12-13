# Fact-Checking NLI Lifecycle Management System with MLflow & FastAPI
**Student:** Omar Bourkab (ID: 2285629)  
**Course:** AIN-3009 MLOps Term Project, Bahçeşehir University  

This repository contains the complete implementation of a Natural Language Inference (NLI) Fact-Checking lifecycle management system built using MLflow and FastAPI. It tracks experiments, tunes hyperparameters, registers the best model, serves a REST API, and hosts a premium interactive web frontend.

---

## Prerequisites & Installation
Ensure you have Python 3.8+ installed on your PC.

1.  **Open your terminal (PowerShell or Command Prompt) and navigate to the project directory:**
    ```powershell
    cd C:\Users\bourk\.gemini\antigravity\scratch\PRJ-OmarBourkab-2285629
    ```
2.  **Activate the virtual environment:**
    ```powershell
    .\.venv\Scripts\Activate.ps1
    ```
3.  **Upgrade pip and install dependencies:**
    ```powershell
    python -m pip install --upgrade pip
    pip install -r requirements.txt
    ```

---

## Step-by-Step Execution Guide

### Step 1: Generate the Datasets
Generate the synthetic NLI dataset containing Health (source) and Cryptocurrency (drift) domains:
```powershell
.\.venv\Scripts\python prepare_data.py
```
This generates `data/train.csv`, `data/test.csv`, and `data/drift.csv`.

### Step 2: Train Baseline Models
Train baseline Logistic Regression and Random Forest models and log them to MLflow:
```powershell
.\.venv\Scripts\python train.py
```

### Step 3: Run Hyperparameter Tuning
Optimize Random Forest hyperparameters using Bayesian search with Hyperopt:
```powershell
.\.venv\Scripts\python tune.py
```
This logs 10 trials as nested runs inside a parent run in the `Fact_Checking_NLI_Tuning` experiment.

### Step 4: Promote and Register the Best Model
Query the experiments to automatically locate the model with the highest validation F1-score, register it in the Model Registry, and transition its stage to `Production`:
```powershell
.\.venv\Scripts\python register_model.py
```

### Step 5: Start the MLflow UI Dashboard Server
To view all experiments, tuning runs, and registered models, start the MLflow Tracking Server (uses SQLite as its database backend):
```powershell
.\.venv\Scripts\mlflow server --backend-store-uri sqlite:///mlflow.db --port 5000
```
Open [http://127.0.0.1:5000](http://127.0.0.1:5000) in your web browser. **Keep this terminal window running.**

### Step 6: Start the Interactive Web Dashboard (FastAPI & UI)
Open a **new, second PowerShell window**, navigate to the project directory, and run the FastAPI launcher:
```powershell
.\start_app.ps1
```
Open [http://127.0.0.1:8080](http://127.0.0.1:8080) in your browser. 
*   This UI allows you to type custom claim/context pairs or click the **presets** to see predictions (Entailment, Contradiction, Neutral) in real-time.
*   **Keep this terminal window running.**

### Step 7: Run the Monitoring and Drift Client
Open a **third PowerShell window**, navigate to the project directory, and execute the monitoring client to simulate drift:
```powershell
.\.venv\Scripts\python monitor.py
```
This script streams batches of incoming data (Health followed by Cryptocurrency), queries the served REST endpoint, calculates vocabulary and prediction drift, and logs these metrics to a dedicated monitoring experiment in MLflow.

---

## Project Deliverables Included
*   **Source Code**: Full Python scripts containing model pipelines, tuning, registry, and monitoring code.
*   **FastAPI backend & Frontend UI**: Real-time interface for the live demo.
*   **`report.md`**: Academic report outlining the methodology, results, and architecture.
*   **`presentation.md`**: Outlines the slides for the 5-minute project presentation.
