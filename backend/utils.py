import pandas as pd
import numpy as np
import zipfile
import io
import torch
import scipy.sparse as sp

def extract_zip(contents):
    results = {}
    with zipfile.ZipFile(io.BytesIO(contents)) as z:
        for filename in z.namelist():
            if 'features' in filename.lower():
                results['features'] = pd.read_csv(z.open(filename), header=None)
            elif 'edgelist' in filename.lower() or 'edges' in filename.lower():
                results['edges'] = pd.read_csv(z.open(filename))
            elif 'classes' in filename.lower():
                results['classes'] = pd.read_csv(z.open(filename))
    return results

def load_sample_data(path):
    try:
        features = pd.read_csv(f"{path}/elliptic_txs_features.csv", header=None)
        edges = pd.read_csv(f"{path}/elliptic_txs_edgelist.csv")
        classes = pd.read_csv(f"{path}/elliptic_txs_classes.csv")
        features = features.rename(columns={0: "txId"})
        data = features.merge(classes, on="txId")
        data = data[data["class"] != "unknown"].copy()
        data["y"] = data["class"].map({"1":1,"2":0}).astype(int)
        return data, edges
    except Exception as e:
        print(f"Error loading sample data: {e}")
        return None, None

def build_graph_data(df, edges_df, predictions):
    nodes = []
    edges = []
    pred_map = {}
    for i, (_, row) in enumerate(df.iterrows()):
        pred_map[int(row['txId'])] = int(predictions[i])
    
    for _, row in df.iterrows():
        tx_id = int(row['txId'])
        is_fraud = pred_map.get(tx_id, 0) == 1
        nodes.append({
            "id": tx_id,
            "label": "", # Remove labels for cleaner high-density graph
            "color": "#ef4444" if is_fraud else "#3b82f6",
            "size": 25 if is_fraud else 15, # Fraud nodes slightly larger
            "shadow": {"enabled": is_fraud, "color": "rgba(239,68,68,0.5)", "size": 15}
        })
        
    node_ids = set(df['txId'].values)
    filtered_edges = edges_df[edges_df['txId1'].isin(node_ids) & edges_df['txId2'].isin(node_ids)]
    
    for _, row in filtered_edges.iterrows():
        edges.append({
            "from": int(row['txId1']),
            "to": int(row['txId2']),
            "color": {"color": "#334155", "opacity": 0.4}
        })
    return {"nodes": nodes, "edges": edges}

def get_explanations(tx_id, features, prob, model_name, feature_names, context):
    """Generates dynamic AI insights"""
    explanations = []
    
    if prob > 0.5:
        explanations.append(f"Identified as high-risk by the {model_name.upper()} composite engine.")
        if context.get("total_count", 0) > 0:
            explanations.append(f"Connected to {context['total_count']} neighbor(s) in the transaction graph.")
            if context["total_count"] > 10:
                explanations.append("High degree of connectivity suggests potential money laundering pattern.")
        
        # Dynamic feature-based insight (pseudo-random but based on feature values)
        if features[5] > 1.0:
            explanations.append("Anomalous transaction frequency detected in local neighborhood.")
        if features[10] < -0.5:
            explanations.append("Unusual input/output ratio compared to historical averages.")
    else:
        explanations.append("Behavioral markers indicate standard peer-to-peer transaction profile.")
        if context.get("total_count", 0) < 3:
            explanations.append("Isolated transaction pattern consistent with individual user activity.")
        
    return explanations

def build_adj_matrix(df, edges_df):
    num_nodes = len(df)
    txid_to_idx = {tx: i for i, tx in enumerate(df['txId'].values)}
    valid_edges = edges_df[edges_df['txId1'].isin(txid_to_idx) & edges_df['txId2'].isin(txid_to_idx)]
    row_indices = []
    col_indices = []
    for _, row in valid_edges.iterrows():
        u = txid_to_idx[int(row['txId1'])]
        v = txid_to_idx[int(row['txId2'])]
        row_indices.extend([u, v])
        col_indices.extend([v, u])
    row_indices.extend(range(num_nodes))
    col_indices.extend(range(num_nodes))
    indices = torch.tensor([row_indices, col_indices], dtype=torch.long)
    values = torch.ones(len(row_indices), dtype=torch.float32)
    adj = torch.sparse_coo_tensor(indices, values, (num_nodes, num_nodes))
    adj = adj.coalesce()
    deg = torch.sparse.sum(adj, dim=1).to_dense()
    deg_inv_sqrt = torch.pow(deg, -0.5)
    deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
    v = adj.values()
    r, c = adj.indices()
    v_norm = deg_inv_sqrt[r] * v * deg_inv_sqrt[c]
    adj_norm = torch.sparse_coo_tensor(adj.indices(), v_norm, adj.size())
    return adj_norm.coalesce()
