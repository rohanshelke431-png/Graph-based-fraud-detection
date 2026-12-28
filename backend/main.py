from fastapi import FastAPI, File, UploadFile, HTTPException, Request, Form
from contextlib import asynccontextmanager
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import io
import os
import sys

# Ensure backend directory is in path for imports
sys.path.append(os.path.dirname(__file__))

from model_loader import model_loader, GCN, RealGCN, AE, EnsembleModel
import utils

# Inject classes into __main__ to fix unpickling errors from notebook-saved models
import sys
main_module = sys.modules['__main__']
main_module.EnsembleModel = EnsembleModel
main_module.RealGCN = RealGCN
main_module.GCN = GCN
main_module.AE = AE

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Adjust models_dir path if running from root
    model_loader.models_dir = "models"
    model_loader.load_all()
    yield

app = FastAPI(title="AI Fraud Detection Dashboard", lifespan=lifespan)

# Mount Static Files and Templates
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# Enable CORS
from fastapi.middleware.cors import CORSMiddleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Session state
class SessionData:
    def __init__(self):
        self.df = None
        self.edges_df = None
        self.predictions = None
        self.probabilities = None
        self.last_result = None
        self.feature_names = None

session = SessionData()

# --- Page Routes ---

@app.get("/", response_class=HTMLResponse)
async def login_page(request: Request):
    return templates.TemplateResponse(request=request, name="login.html")

@app.get("/dashboard", response_class=HTMLResponse)
async def dashboard_page(request: Request):
    return templates.TemplateResponse(request=request, name="dashboard.html")

@app.get("/results", response_class=HTMLResponse)
async def results_page(request: Request):
    return templates.TemplateResponse(request=request, name="results.html")

# --- API Endpoints ---

@app.post("/login")
async def login(username: str = Form(...), password: str = Form(...)):
    if username == "admin" and password == "admin123":
        return RedirectResponse(url="/dashboard", status_code=303)
    raise HTTPException(status_code=401, detail="Invalid credentials")

@app.get("/models")
async def get_models():
    return model_loader.get_model_list()

@app.post("/upload_files")
async def upload_files(
    features: UploadFile = File(...),
    edges: UploadFile = File(...),
    classes: UploadFile = File(...)
):
    try:
        feat_df = pd.read_csv(io.BytesIO(await features.read()), header=None)
        edge_df = pd.read_csv(io.BytesIO(await edges.read()))
        class_df = pd.read_csv(io.BytesIO(await classes.read()))
        feat_df.columns = ['txId', 'timestep'] + [f'feat_{i}' for i in range(feat_df.shape[1]-2)]
        class_df['y'] = class_df['class'].replace('unknown', '3').apply(lambda x: 1 if x == '1' else 0)
        session.df = feat_df.merge(class_df[['txId', 'y']], on='txId')
        session.edges_df = edge_df
        session.feature_names = [c for c in session.df.columns if c not in ['txId', 'class', 'y']]
        print(f"Successfully loaded data: {len(session.df)} nodes, {len(session.edges_df)} edges")
        return {"status": "success", "rows": len(session.df)}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/upload_zip")
async def upload_zip(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        extracted = utils.extract_zip(contents)
        feat_df = extracted['features']
        feat_df.columns = ['txId', 'timestep'] + [f'feat_{i}' for i in range(feat_df.shape[1]-2)]
        if 'classes' in extracted:
            class_df = extracted['classes']
            class_df['y'] = class_df['class'].replace('unknown', '3').apply(lambda x: 1 if x == '1' else 0)
            session.df = feat_df.merge(class_df[['txId', 'y']], on='txId')
        else:
            session.df = feat_df
        session.edges_df = extracted.get('edges', pd.DataFrame(columns=['txId1', 'txId2']))
        session.feature_names = [c for c in session.df.columns if c not in ['txId', 'class', 'y']]
        print(f"Successfully loaded ZIP: {len(session.df)} nodes, {len(session.edges_df)} edges")
        return {"status": "success", "rows": len(session.df)}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

class AnalyzeRequest(BaseModel):
    model: str

@app.post("/analyze")
async def analyze(req: AnalyzeRequest):
    if session.df is None:
        raise HTTPException(status_code=400, detail="No data loaded.")
    
    model_name = req.model.lower()
    model = model_loader.models.get(model_name)
    if model is None:
        raise HTTPException(status_code=404, detail=f"Model {model_name} not found")

    X = session.df[session.feature_names].values
    X_scaled = model_loader.scaler.transform(X) if model_loader.scaler else X
    probs = np.zeros(len(X))
    
    if hasattr(model, "predict_proba") or isinstance(model, EnsembleModel):
        if isinstance(model, EnsembleModel):
            scores_dict = {}
            m_keys = getattr(model, "keys", [])
            for k in m_keys:
                k_l = k.lower()
                if k_l in model_loader.models:
                    m = model_loader.models[k_l]
                    if k_l == "gcn":
                        with torch.no_grad():
                            A_hat = utils.build_adj_matrix(session.df, session.edges_df)
                            scores_dict[k.upper()] = torch.sigmoid(m(torch.FloatTensor(X_scaled), A_hat)).numpy()
                    elif k_l == "ae" or k_l == "gnn_ae":
                        if hasattr(m, "forward") and not isinstance(m, EnsembleModel):
                            with torch.no_grad():
                                X_t = torch.FloatTensor(X_scaled)
                                recon = m(X_t)
                                scores_dict[k.upper()] = ((recon - X_t)**2).mean(1).numpy()
                        else:
                            scores_dict[k.upper()] = np.zeros(len(X))
                    else:
                        if hasattr(m, "predict_proba"):
                            scores_dict[k.upper()] = m.predict_proba(X_scaled)[:, 1]
                        else:
                            scores_dict[k.upper()] = np.zeros(len(X))
                else:
                    scores_dict[k.upper()] = np.zeros(len(X))
            probs = model.predict_proba(scores_dict)
        else:
            probs = model.predict_proba(X_scaled)[:, 1]
    elif isinstance(model, (RealGCN, GCN)):
        X_t = torch.FloatTensor(X_scaled)
        with torch.no_grad():
            A_hat = utils.build_adj_matrix(session.df, session.edges_df)
            probs = torch.sigmoid(model(X_t, A_hat)).numpy() if isinstance(model, RealGCN) else torch.sigmoid(model(X_t)).numpy()
    
    preds = (probs > 0.5).astype(int)
    session.predictions = preds
    session.probabilities = probs
    
    # --- REPRESENTATIVE SAMPLING ---
    # Show 300 nodes for a "real" graph structure
    TOTAL_GRAPH_NODES = 300
    fraud_rate = np.mean(preds)
    
    # We show a boosted but more realistic ratio: 
    # If fraud is 1%, we show ~10% (30 nodes) so user can see them, 
    # but not 50% (which looked "inaccurate" to the user).
    num_fraud = int(max(10, min(60, TOTAL_GRAPH_NODES * fraud_rate * 5)))
    
    fraud_indices = np.where(preds == 1)[0]
    normal_indices = np.where(preds == 0)[0]
    
    sample_fraud = fraud_indices[:num_fraud]
    sample_normal = normal_indices[:(TOTAL_GRAPH_NODES - len(sample_fraud))]
    sample_indices = np.sort(np.concatenate([sample_fraud, sample_normal]))
    
    plot_df = session.df.iloc[sample_indices]
    plot_preds = preds[sample_indices]
    
    details = []
    for idx in sample_indices:
        tx_id = int(session.df.iloc[idx]['txId'])
        prob = float(probs[idx])
        neighbors = session.edges_df[(session.edges_df['txId1'] == tx_id) | (session.edges_df['txId2'] == tx_id)]
        # Dynamic explanations
        expl = utils.get_explanations(tx_id, X_scaled[idx], prob, model_name, session.feature_names, {"total_count": len(neighbors)})
        details.append({"txId": tx_id, "probability": prob, "prediction": int(preds[idx]), "explanations": expl})
        
    result = {
        "stats": {
            "total": len(preds),
            "fraud_count": int(np.sum(preds)),
            "fraud_percentage": round(float(fraud_rate) * 100, 2),
            "model": model_name
        },
        "details": details,
        "nodes": utils.build_graph_data(plot_df, session.edges_df, plot_preds)["nodes"],
        "edges": utils.build_graph_data(plot_df, session.edges_df, plot_preds)["edges"]
    }
    session.last_result = result
    return result

@app.get("/result_data")
async def get_result_data():
    if not session.last_result:
        raise HTTPException(status_code=404, detail="No result found")
    return session.last_result

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
