import joblib
import torch
import torch.nn as nn
import os
import glob

# Essential class definitions for unpickling
class GCN(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, 64)
        self.fc2 = nn.Linear(64, 1)
    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x))).squeeze()

class RealGCN(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, 64)
        self.fc2 = nn.Linear(64, 1)
    def forward(self, X, A):
        H = torch.sparse.mm(A, X)
        H = torch.relu(self.fc1(H))
        H = torch.sparse.mm(A, H)
        return self.fc2(H).squeeze()

class AE(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.enc = nn.Linear(dim, 32)
        self.dec = nn.Linear(32, dim)
    def forward(self, x):
        return self.dec(torch.relu(self.enc(x)))

class EnsembleModel:
    def __init__(self, keys, weights=None):
        self.keys = keys
        if weights is None:
            self.weights = [1.0/len(keys)] * len(keys)
        else:
            self.weights = weights
    def normalize(self, x):
        return (x - x.min()) / (x.max() - x.min() + 1e-8)
    def predict_proba(self, scores_dict):
        import numpy as np
        stack = []
        for k in self.keys:
            stack.append(self.normalize(scores_dict[k]))
        stack = np.vstack(stack)
        return np.dot(self.weights, stack)

class ModelLoader:
    def __init__(self, models_dir="../models"):
        self.models_dir = models_dir
        self.models = {}
        self.scaler = None

    def load_all(self):
        print(f"Scanning models directory: {self.models_dir}")
        
        # 1. Load Scaler (Required)
        scaler_path = os.path.join(self.models_dir, "scaler.pkl")
        if os.path.exists(scaler_path):
            self.scaler = joblib.load(scaler_path)
            print("Scaler loaded.")
        else:
            print("Warning: scaler.pkl not found.")

        # 2. Load Pickle models (.pkl)
        pkl_files = glob.glob(os.path.join(self.models_dir, "*.pkl"))
        for f in pkl_files:
            name = os.path.basename(f).replace(".pkl", "").lower()
            if name == "scaler": continue
            try:
                self.models[name] = joblib.load(f)
                print(f"Loaded model: {name}")
            except Exception as e:
                print(f"Error loading {f}: {e}")

        # 3. Load Torch models (.pt)
        pt_files = glob.glob(os.path.join(self.models_dir, "*.pt"))
        for f in pt_files:
            name = os.path.basename(f).replace(".pt", "").lower()
            try:
                # Infer feature dim from scaler if available
                feat_dim = self.scaler.mean_.shape[0] if self.scaler else 166
                
                # Check if it's a state_dict or full model
                # We assume RealGCN for 'gcn'
                if name == "gcn":
                    model = RealGCN(feat_dim)
                    model.load_state_dict(torch.load(f, map_location=torch.device('cpu')))
                    model.eval()
                    self.models[name] = model
                    print(f"Loaded GNN model: {name}")
                else:
                    self.models[name] = torch.load(f, map_location=torch.device('cpu'))
                    print(f"Loaded torch model: {name}")
            except Exception as e:
                print(f"Error loading torch model {f}: {e}")

    def get_model_list(self):
        return list(self.models.keys())

model_loader = ModelLoader()
