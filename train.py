import os
import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from mlflow.models.signature import infer_signature

# Configure MLflow to use a local SQLite database 
DB_PATH = "sqlite:///mlflow.db"
mlflow.set_tracking_uri(DB_PATH)
mlflow.set_experiment("Fact_Checking_NLI_Baseline")

class NLIFeatureExtractor(BaseEstimator, TransformerMixin):
    """Custom transformer to extract NLI features from text pairs."""
    def __init__(self, max_features=150):
        self.max_features = max_features
        self.premise_tfidf = TfidfVectorizer(max_features=max_features, stop_words='english')
        self.hypothesis_tfidf = TfidfVectorizer(max_features=max_features, stop_words='english')
        
    def fit(self, X, y=None):
        self.premise_tfidf.fit(X['premise'].fillna(''))
        self.hypothesis_tfidf.fit(X['hypothesis'].fillna(''))
        return self
        
    def transform(self, X):
        p_features = self.premise_tfidf.transform(X['premise'].fillna('')).toarray()
        h_features = self.hypothesis_tfidf.transform(X['hypothesis'].fillna('')).toarray()
        
        # Extract lexical overlap and length ratios
        meta_features = []
        for _, row in X.iterrows():
            p_words = set(str(row['premise']).lower().split())
            h_words = set(str(row['hypothesis']).lower().split())
            intersection = p_words.intersection(h_words)
            union = p_words.union(h_words)
            jaccard = len(intersection) / len(union) if union else 0.0
            len_ratio = len(h_words) / len(p_words) if p_words else 0.0
            meta_features.append([jaccard, len_ratio])
            
        meta_features = np.array(meta_features)
        return np.hstack((p_features, h_features, meta_features))

def train_and_log_model(model_name, classifier, train_x, train_y, test_x, test_y, hyperparams, max_features):
  """Trains a classifier and logs metrics, parameters, and model artifact to MLflow."""
  pipeline = Pipeline([
    ('features', NLIFeatureExtractor(max_features=max_features)),
    ('clf', classifier)
  ])
    
  with mlflow.start_run(run_name=model_name):
    print(f"Training {model_name}...")
    pipeline.fit(train_x, train_y)
        
    # Make predictions
    train_preds = pipeline.predict(train_x)
    test_preds = pipeline.predict(test_x)
        
    # Calculate metrics
    train_acc = accuracy_score(train_y, train_preds)
    test_acc = accuracy_score(test_y, test_preds)
        
    precision, recall, f1, _ = precision_recall_fscore_support(test_y, test_preds, average='weighted')
        
    # Log parameters
    mlflow.log_param("model_type", model_name)
    mlflow.log_param("max_features", max_features)
    for param_name, param_val in hyperparams.items():
      mlflow.log_param(param_name, param_val)
            
      # Log metrics
      mlflow.log_metric("train_accuracy", train_acc)
      mlflow.log_metric("test_accuracy", test_acc)
      mlflow.log_metric("test_f1", f1)
      mlflow.log_metric("test_precision", precision)
      mlflow.log_metric("test_recall", recall)
        
      # Infer model signature for schema validation
      signature = infer_signature(test_x, test_preds)
        
      # Log the trained pipeline model
      mlflow.sklearn.log_model(
          sk_model=pipeline,
          artifact_path="model",
          signature=signature,
          registered_model_name=None
      )
        
  print(f"{model_name} logged successfully: Test Acc={test_acc:.4f}, Test F1={f1:.4f}")
  return test_acc

def main():
  if not os.path.exists("data/train.csv"):
      print("Data files not found. Please run prepare_data.py first.")
      return
        
    # Load datasets
  train_df = pd.read_csv("data/train.csv")
  test_df = pd.read_csv("data/test.csv")
    
  train_x = train_df[['premise', 'hypothesis']]
  train_y = train_df['label']
  test_x = test_df[['premise', 'hypothesis']]
  test_y = test_df['label']
    
  max_features = 150
    
    # 1. Baseline Model: Logistic Regression
  lr_params = {"C": 1.0, "max_iter": 500, "solver": "lbfgs"}
  lr_clf = LogisticRegression(C=lr_params["C"], max_iter=lr_params["max_iter"], solver=lr_params["solver"])
  train_and_log_model("Logistic_Regression", lr_clf, train_x, train_y, test_x, test_y, lr_params, max_features)
    
    # 2. Baseline Model: Random Forest
  rf_params = {"n_estimators": 100, "max_depth": 10, "random_state": 42}
  rf_clf = RandomForestClassifier(
      n_estimators=rf_params["n_estimators"], 
      max_depth=rf_params["max_depth"], 
      random_state=rf_params["random_state"]
  )
  train_and_log_model("Random_Forest", rf_clf, train_x, train_y, test_x, test_y, rf_params, max_features)

if __name__ == "__main__":
    main()
