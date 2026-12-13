import os
import uvicorn
import pandas as pd
import mlflow
import mlflow.pyfunc
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from fastapi.staticfiles import StaticFiles

app = FastAPI(title="Fact-Checking NLI Dashboard")

# Mount static files folder
app.mount("/static", StaticFiles(directory="static"), name="static")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Set MLflow tracking URI
mlflow.set_tracking_uri("sqlite:///mlflow.db")

# Global model container
model = None

def get_model():
    global model
    if model is None:
        try:
            model = mlflow.pyfunc.load_model("models:/FactCheckModel/Production")
        except Exception as e:
            print(f"Error loading model from registry: {e}")
            # Fallback to loading the best run if production stage is not updated yet
            try:
                # Query all experiments to find the best run
                runs = mlflow.search_runs(
                    order_by=["metrics.test_f1 DESC", "metrics.val_f1_score DESC"]
                )
                if not runs.empty:
                    best_run_id = runs.iloc[0]["run_id"]
                    print(f"Loading best run ID directly: {best_run_id}")
                    model = mlflow.pyfunc.load_model(f"runs:/{best_run_id}/model")
            except Exception as ex:
                print(f"Fallback loading failed: {ex}")
    return model

class FactCheckRequest(BaseModel):
    premise: str
    hypothesis: str

@app.post("/predict")
def predict(request: FactCheckRequest):
    clf = get_model()
    if clf is None:
        raise HTTPException(status_code=500, detail="NLI model is not loaded or registered. Run register_model.py first.")
        
    df = pd.DataFrame([{"premise": request.premise, "hypothesis": request.hypothesis}])
    try:
        preds = clf.predict(df)
        label_idx = int(preds[0])
        labels = ["Entailment (Verified / True)", "Contradiction (Refuted / Fake)", "Neutral (Unverified / Unknown)"]
        colors = ["#10b981", "#ef4444", "#6b7280"] # Green, Red, Grey
        badge_texts = ["Verified / True", "Refuted / Fake", "Unverified / Unknown"]
        
        return {
            "label_index": label_idx,
            "label": labels[label_idx],
            "badge_text": badge_texts[label_idx],
            "color": colors[label_idx],
            "status": "success"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {e}")

@app.get("/")
def read_root():
    static_file = os.path.join("static", "index.html")
    if os.path.exists(static_file):
        return FileResponse(static_file)
    return {"message": "NLI Fact-Checking Server is running. Frontend static/index.html is missing."}

if __name__ == "__main__":
    os.makedirs("static", exist_ok=True)
    uvicorn.run(app, host="127.0.0.1", port=8060)
