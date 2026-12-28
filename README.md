# Graph-based fraud detection

This project explores fraud detection on the Elliptic Bitcoin transaction network. It includes Python notebooks, saved model files and a local FastAPI dashboard for comparing predictions and inspecting connections between transactions.

## Explore the project

- [Mid-semester notebook](graph_fraud_midsem_full.ipynb) explores the transaction graph and compares detection methods.
- [Research pipeline](Research_Fraud_Pipeline_Final.ipynb) contains the experimental workflow.
- [Architecture diagram](architecture.jpeg) outlines the proposed approach.
- [Dashboard API](backend/main.py) serves the pages in `templates/` and the assets in `static/`. The separate `frontend/` directory contains additional interface files.
- [Model loader](backend/model_loader.py) reads the scaler, classifiers and graph model from `models/`.

## Run the dashboard locally

Use an isolated Python environment and run the following from the repository root. The commands cover the dashboard. Individual notebooks may need additional packages.

```bash
python -m pip install fastapi uvicorn jinja2 python-multipart pandas numpy scipy scikit-learn joblib torch
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open [the local dashboard](http://127.0.0.1:8000). Use the demo login and upload the Elliptic feature, edge list and class CSV files together, or provide them in a ZIP. Select a model to view its predictions and transaction graph. The dataset is not included.

| Input | Expected format |
| --- | --- |
| Features | Headerless CSV starting with the transaction ID and time step, followed by numerical features |
| Edge list | CSV with columns `txId1` and `txId2` |
| Classes | CSV with columns `txId` and `class` |

## Scope and limitations

The dashboard uses a prefilled demo login and shares state across requests. Keep it local and use sample data only. Load serialized models only from trusted sources. Package versions may need to match the training environment.

The dashboard maps unknown labels to the negative class during upload. Account for that choice when interpreting results. Model predictions are experimental and do not establish that a transaction is fraudulent.
