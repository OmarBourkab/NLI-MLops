import os
import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from hyperopt import fmin, tpe, hp, STATUS_OK, Trials
from train import NLIFeatureExtractor, DB_PATH

# tracking URI 
mlflow.set_tracking_uri(DB_PATH)
mlflow.set_experiment("Fact_Checking_NLI_Tuning")

# Global variables for training data 
train_x, train_y = None, None
test_x, test_y = None, None
trial_counter = 0

def objective(params):
    """Objective function for Hyperopt. Fits a pipeline and logs results to MLflow."""
    global trial_counter
    trial_counter += 1
    
    # Cast hyperparameters to their correct types
    n_estimators = int(params['n_estimators'])
    max_depth = int(params['max_depth'])
    min_samples_split = int(params['min_samples_split'])
    max_features_tfidf = int(params['max_features_tfidf'])
    
    # Start a nested run under the parent run
    with mlflow.start_run(run_name=f"Trial_{trial_counter}", nested=True):
        # Initialize pipeline
        pipeline = Pipeline([
            ('features', NLIFeatureExtractor(max_features=max_features_tfidf)),
            ('clf', RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                random_state=42
            ))
        ])
        
        # Fit model
        pipeline.fit(train_x, train_y)
        
        # Predict & Evaluate
        preds = pipeline.predict(test_x)
        f1 = f1_score(test_y, preds, average='weighted')
        
        # Log parameters to MLflow
        mlflow.log_param("trial_id", trial_counter)
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        mlflow.log_param("min_samples_split", min_samples_split)
        mlflow.log_param("max_features_tfidf", max_features_tfidf)
        
        # Log metric to MLflow
        mlflow.log_metric("val_f1_score", f1)
        
        # Log model artifact for the best trials
        # We log model artifact here to ensure every trial can be retrieved later if needed
        mlflow.sklearn.log_model(
            sk_model=pipeline,
            artifact_path="model"
        )
        
        print(f"Trial {trial_counter}: n_estimators={n_estimators}, max_depth={max_depth}, F1={f1:.4f}")
        
        # Hyperopt minimizes the objective, so return negative F1
        return {'loss': -f1, 'status': STATUS_OK}

def main():
    global train_x, train_y, test_x, test_y, trial_counter
    
    if not os.path.exists("data/train.csv"):
        print("Data files not found. Please run prepare_data.py first.")
        return
        
    # Load dataset
    train_df = pd.read_csv("data/train.csv")
    test_df = pd.read_csv("data/test.csv")
    
    train_x = train_df[['premise', 'hypothesis']]
    train_y = train_df['label']
    test_x = test_df[['premise', 'hypothesis']]
    test_y = test_df['label']
    
    # Define hyperparameter search space
    space = {
        'n_estimators': hp.quniform('n_estimators', 50, 250, 10),
        'max_depth': hp.quniform('max_depth', 5, 20, 1),
        'min_samples_split': hp.quniform('min_samples_split', 2, 10, 1),
        'max_features_tfidf': hp.quniform('max_features_tfidf', 50, 200, 10)
    }
    
    print("Starting hyperparameter tuning using Hyperopt...")
    
    # Start a parent run to group all hyperopt trials together
    with mlflow.start_run(run_name="Hyperopt_Parent_Run"):
        mlflow.log_param("optimizer", "TPE")
        mlflow.log_param("search_space", str(space))
        
        trials = Trials()
        best = fmin(
            fn=objective,
            space=space,
            algo=tpe.suggest,
            max_evals=10,  
            trials=trials
        )
        
        # Log the best hyperparameters to the parent run
        best_n_estimators = int(best['n_estimators'])
        best_max_depth = int(best['max_depth'])
        best_min_samples_split = int(best['min_samples_split'])
        best_max_features = int(best['max_features_tfidf'])
        
        mlflow.log_param("best_n_estimators", best_n_estimators)
        mlflow.log_param("best_max_depth", best_max_depth)
        mlflow.log_param("best_min_samples_split", best_min_samples_split)
        mlflow.log_param("best_max_features", best_max_features)
        
        # Calculate best loss (F1-score)
        best_f1 = -trials.best_trial['result']['loss']
        mlflow.log_metric("best_f1_score", best_f1)
        
        print("\nOptimization Complete!")
        print(f"Best parameters found: {best}")
        print(f"Best Validation F1-score: {best_f1:.4f}")

if __name__ == "__main__":
    main()
