import mlflow
from mlflow.tracking import MlflowClient
from train import DB_PATH

def main():
    # Configure MLflow
    mlflow.set_tracking_uri(DB_PATH)
    client = MlflowClient()
    
    print("Searching for the best performing run across all experiments...")
    
    # Get all experiments
    experiments = client.search_experiments()
    experiment_ids = [exp.experiment_id for exp in experiments]
    
    if not experiment_ids:
        print("No experiments found. Please run train.py or tune.py first.")
        return
        
    # Search runs across all experiments
    runs = mlflow.search_runs(
        experiment_ids=experiment_ids,
        order_by=["metrics.test_f1 DESC", "metrics.val_f1_score DESC"]
    )
    
    if runs.empty:
        print("No runs found in any experiment.")
        return
        
    # Extract the best run details
    best_run = runs.iloc[0]
    best_run_id = best_run["run_id"]
    
    # Try to find the metric value
    best_f1 = best_run.get("metrics.test_f1")
    if pd.isna(best_f1) or best_f1 is None:
        best_f1 = best_run.get("metrics.val_f1_score")
        
    experiment_name = client.get_experiment(best_run["experiment_id"]).name
    
    print(f"\nBest Run Identified:")
    print(f"  - Experiment: {experiment_name}")
    print(f"  - Run ID: {best_run_id}")
    print(f"  - Model Name: {best_run.get('params.model_type', 'Random Forest (Tuned)')}")
    print(f"  - F1-Score: {best_f1:.4f}")
    
    model_name = "FactCheckModel"
    model_uri = f"runs:/{best_run_id}/model"
    
    # Register the model
    print(f"\nRegistering model '{model_name}' using artifact URI: {model_uri}...")
    try:
        model_version = mlflow.register_model(model_uri, model_name)
        print(f"Model version {model_version.version} registered successfully!")
    except Exception as e:
        print(f"Error during registration: {e}")
        return
        
    # Transition the stage to 'Staging'
    print(f"Transitioning version {model_version.version} to 'Staging' stage...")
    client.transition_model_version_stage(
        name=model_name,
        version=model_version.version,
        stage="Staging",
        archive_existing_versions=False
    )
    
    # Transition the stage to 'Production'
    print(f"Transitioning version {model_version.version} to 'Production' stage (archiving older production models)...")
    client.transition_model_version_stage(
        name=model_name,
        version=model_version.version,
        stage="Production",
        archive_existing_versions=True
    )
    
    print(f"\nModel lifecycle transitions complete! Model '{model_name}' version {model_version.version} is now in 'Production'.")

if __name__ == "__main__":
    import pandas as pd # import pandas here as it might be needed for pd.isna
    main()
