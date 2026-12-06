import pickle
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, f1_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from core.dataset_builder import build_dataset_for_repo
from ml.gnn_model import ArchitecturalDriftGAT

ARTIFACTS_DIR = Path("ml/artifacts")
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

def train_pipeline():
    # 1. Build temporal graph dataset across multiple repositories
    repos = ["data/httpx", "data/fastapi", "data/flask"]
    train_graphs, test_graphs = [], []

    for repo in repos:
        if not Path(repo).exists():
            print(f"Skipping missing repo: {repo}")
            continue
        repo_graphs = build_dataset_for_repo(repo, lookahead_steps=2)
        # Chronological 80/20 split per repo to prevent future data leakage
        split_idx = int(len(repo_graphs) * 0.8)
        train_graphs.extend(repo_graphs[:split_idx])
        test_graphs.extend(repo_graphs[split_idx:])

    print(f"\nTotal Train Snapshots: {len(train_graphs)} | Held-Out Test Snapshots: {len(test_graphs)}")

    # 2. Fit StandardScaler strictly on training snapshots
    scaler = StandardScaler()
    train_x_all = torch.cat([g.x for g in train_graphs], dim=0).numpy()
    scaler.fit(train_x_all)

    for g in train_graphs + test_graphs:
        g.x = torch.tensor(scaler.transform(g.x.numpy()), dtype=torch.float)

    # 3. Train GATv2Conv model
    model = ArchitecturalDriftGAT(in_channels=10, hidden_channels=32, heads=4)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([3.0]))

    print("\nTraining GATv2Conv across multi-repo graphs...")
    model.train()
    for epoch in range(1, 61):
        total_loss = 0.0
        for g in train_graphs:
            optimizer.zero_grad()
            logits, _ = model(g.x, g.edge_index)
            loss = criterion(logits, g.y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        if epoch % 15 == 0:
            print(f"  Epoch {epoch:02d} | Loss: {total_loss / len(train_graphs):.4f}")

    # 4. Extract GNN embeddings + probabilities for late-fusion
    model.eval()
    def build_matrices(graph_list):
        X_tab, X_fused, y_list = [], [], []
        with torch.no_grad():
            for g in graph_list:
                logits, emb = model(g.x, g.edge_index)
                probs = torch.sigmoid(logits).unsqueeze(1)
                X_tab.append(g.x.numpy())
                X_fused.append(torch.cat([g.x, probs, emb], dim=1).numpy())
                y_list.append(g.y.numpy())
        return np.vstack(X_tab), np.vstack(X_fused), np.concatenate(y_list)

    X_train_tab, X_train_fused, y_train = build_matrices(train_graphs)
    X_test_tab, X_test_fused, y_test = build_matrices(test_graphs)

    pos_ratio = max(1.0, (len(y_train) - y_train.sum()) / max(1.0, y_train.sum()))

    # 5. Baseline Ablation: Tabular XGBoost Only (No GNN)
    xgb_base = XGBClassifier(
        n_estimators=100, max_depth=4, learning_rate=0.05,
        scale_pos_weight=pos_ratio, eval_metric="logloss", random_state=42
    )
    xgb_base.fit(X_train_tab, y_train)
    base_probs = xgb_base.predict_proba(X_test_tab)[:, 1]
    base_pr_auc = average_precision_score(y_test, base_probs)
    base_f1 = f1_score(y_test, (base_probs >= 0.5).astype(int), zero_division=0)

    # 6. Full Hybrid Model: GATv2Conv Embeddings + Tabular XGBoost
    xgb = XGBClassifier(
        n_estimators=100, max_depth=4, learning_rate=0.05,
        scale_pos_weight=pos_ratio, eval_metric="logloss", random_state=42
    )
    xgb.fit(X_train_fused, y_train)
    test_probs = xgb.predict_proba(X_test_fused)[:, 1]
    pr_auc = average_precision_score(y_test, test_probs)
    f1 = f1_score(y_test, (test_probs >= 0.5).astype(int), zero_division=0)

    print("\n--- Capstone Ablation Results (Held-Out Future Snapshots) ---")
    print(f"Baseline (Tabular XGBoost Only) -> PR-AUC: {base_pr_auc:.3f} | F1-Score: {base_f1:.3f}")
    print(f"Hybrid   (GATv2Conv + XGBoost)  -> PR-AUC: {pr_auc:.3f} | F1-Score: {f1:.3f}")

    # 7. Save calibrated artifacts
    torch.save(model.state_dict(), ARTIFACTS_DIR / "gat.pt")
    xgb.save_model(ARTIFACTS_DIR / "xgb.json")
    with open(ARTIFACTS_DIR / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    print("\nSaved calibrated gat.pt, xgb.json, and scaler.pkl to ml/artifacts/")

if __name__ == "__main__":
    train_pipeline()