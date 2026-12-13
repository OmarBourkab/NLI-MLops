import os
import time
import json
import requests
import pandas as pd
import numpy as np
import mlflow
from train import DB_PATH

# Configure MLflow
mlflow.set_tracking_uri(DB_PATH)
mlflow.set_experiment("Fact_Checking_NLI_Monitoring")

API_URL = "http://127.0.0.1:5001/invocations"

def calculate_vocabulary_overlap(batch_texts, baseline_vocab):
    """Calculates the Jaccard similarity of vocabulary between batch and baseline."""
    batch_words = set(" ".join(batch_texts).lower().split())
    # Remove standard punctuation/noise
    batch_words = {word.strip(".,!?\"'()[]{}") for word in batch_words if len(word) > 2}
    
    intersection = batch_words.intersection(baseline_vocab)
    union = batch_words.union(baseline_vocab)
    
    return len(intersection) / len(union) if union else 0.0

def query_model(batch_df):
    """Sends a batch of text pairs to the served MLflow model API."""
    # MLflow expects the 'dataframe_split' format
    payload = {
        "dataframe_split": {
            "columns": ["premise", "hypothesis"],
            "data": batch_df[["premise", "hypothesis"]].values.tolist()
        }
    }
    
    headers = {"Content-Type": "application/json"}
    
    try:
        response = requests.post(API_URL, json=payload, headers=headers)
        if response.status_code == 200:
            result = response.json()
            # MLflow returns {"predictions": [label_1, label_2, ...]}
            return result.get("predictions", [])
        else:
            print(f"Error from server (Status {response.status_code}): {response.text}")
            return None
    except requests.exceptions.ConnectionError:
        print(f"\n[ERROR] Connection refused at {API_URL}.")
        print("Please make sure the model server is running in another terminal window!")
        print("You can start it by running: .\\.venv\Scripts\\mlflow models serve -m \"models:/FactCheckModel/Production\" --port 5001 --no-conda")
        return None

def monitor_batch(batch_name, batch_df, baseline_vocab, run_id):
    """Queries the model for a batch, computes drift metrics, and logs them to MLflow."""
    print(f"\nProcessing Batch: {batch_name} ({len(batch_df)} samples)")
    
    # Combined text for vocabulary comparison
    batch_texts = list(batch_df['premise']) + list(batch_df['hypothesis'])
    vocab_overlap = calculate_vocabulary_overlap(batch_texts, baseline_vocab)
    print(f"  - Vocabulary overlap with training data: {vocab_overlap:.4f}")
    
    # Send request to served API
    predictions = query_model(batch_df)
    if predictions is None:
        return False
        
    predictions = np.array(predictions)
    
    # Compute label distributions
    total_preds = len(predictions)
    pct_entailment = np.sum(predictions == 0) / total_preds
    pct_contradiction = np.sum(predictions == 1) / total_preds
    pct_neutral = np.sum(predictions == 2) / total_preds
    
    print(f"  - Predicted class distribution:")
    print(f"    * Entailment: {pct_entailment:.2%}")
    print(f"    * Contradiction: {pct_contradiction:.2%}")
    print(f"    * Neutral: {pct_neutral:.2%}")
    
    # Compute accuracy if ground truth labels are present (monitoring target drift)
    accuracy = None
    if 'label' in batch_df.columns:
        accuracy = np.sum(predictions == batch_df['label'].values) / total_preds
        print(f"  - Ground Truth Accuracy: {accuracy:.4%}")
        
    # Log metrics to MLflow under the current run
    # We use step=timestamp to visualize these metrics over time in the MLflow UI
    step_time = int(time.time())
    
    # We log with batch prefix to see the metrics side-by-side or combined
    mlflow.log_metric(f"{batch_name}_vocab_overlap", vocab_overlap, step=step_time)
    mlflow.log_metric(f"{batch_name}_pct_entailment", pct_entailment, step=step_time)
    mlflow.log_metric(f"{batch_name}_pct_contradiction", pct_contradiction, step=step_time)
    mlflow.log_metric(f"{batch_name}_pct_neutral", pct_neutral, step=step_time)
    if accuracy is not None:
        mlflow.log_metric(f"{batch_name}_accuracy", accuracy, step=step_time)
        
    return True

def main():
    if not os.path.exists("data/train.csv") or not os.path.exists("data/drift.csv"):
        print("Data files not found. Please run prepare_data.py first.")
        return
        
    # Load training vocabulary to act as our baseline
    train_df = pd.read_csv("data/train.csv")
    train_texts = list(train_df['premise']) + list(train_df['hypothesis'])
    baseline_vocab = set(" ".join(train_texts).lower().split())
    baseline_vocab = {word.strip(".,!?\"'()[]{}") for word in baseline_vocab if len(word) > 2}
    
    # Load test data (Health - clean) and drift data (Crypto - drifted)
    test_df = pd.read_csv("data/test.csv")
    drift_df = pd.read_csv("data/drift.csv")
    
    # Split into mock streaming batches
    batches = {
        "Batch_1_Health_Baseline": test_df.iloc[:25],
        "Batch_2_Health_Baseline": test_df.iloc[25:50],
        "Batch_3_Crypto_Drifted": drift_df.iloc[:25],
        "Batch_4_Crypto_Drifted": drift_df.iloc[25:50]
    }
    
    # Start MLflow run to log monitoring session
    with mlflow.start_run(run_name="Drift_Monitoring_Session") as run:
        print("Starting real-time model monitoring session...")
        print("Connecting to served model at", API_URL)
        
        for batch_name, batch_df in batches.items():
            success = monitor_batch(batch_name, batch_df, baseline_vocab, run.info.run_id)
            if not success:
                print("\nMonitoring stopped early due to connection issues.")
                break
            time.sleep(2)  # Pause to simulate real-time interval
            
        print("\nMonitoring session complete. Check MLflow UI for logged drift charts!")

if __name__ == "__main__":
    main()
