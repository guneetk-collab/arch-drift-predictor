import pickle
from pathlib import Path
import torch
from xgboost import XGBClassifier
from core.churn_miner import extract_churn_metrics
from core.dataset_builder import extract_node_features
from core.graph_builder import build_repo_graph
from ml.gnn_model import ArchitecturalDriftGAT

ARTIFACTS_DIR = Path("ml/artifacts")

def _load_models():
    with open(ARTIFACTS_DIR / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    gat = ArchitecturalDriftGAT(in_channels=10, hidden_channels=32, heads=4)
    gat.load_state_dict(torch.load(ARTIFACTS_DIR / "gat.pt", map_location="cpu", weights_only=True))
    gat.eval()
    xgb = XGBClassifier()
    xgb.load_model(ARTIFACTS_DIR / "xgb.json")
    return scaler, gat, xgb

def analyze_pr(repo_path: str, head_sha: str, changed_files: list[str]) -> dict:
    G = build_repo_graph(repo_path)
    churn = extract_churn_metrics(repo_path, to_commit=head_sha, lookback_commits=80)
    nodes, raw_x, edge_index = extract_node_features(G, churn)
    node_to_idx = {n: i for i, n in enumerate(nodes)}

    scaler, gat, xgb = _load_models()
    scaled_x = torch.tensor(scaler.transform(raw_x.numpy()), dtype=torch.float)

    with torch.no_grad():
        logits, emb, (att_edge_index, att_weights) = gat(scaled_x, edge_index, return_attention=True)
        gnn_probs = torch.sigmoid(logits).unsqueeze(1)
        fused_features = torch.cat([scaled_x, gnn_probs, emb], dim=1).numpy()
        xgb_probs = xgb.predict_proba(fused_features)[:, 1]

    # Map each node to its highest-attention dependency edge
    top_culprit = {}
    if att_edge_index.numel() > 0:
        src_nodes = att_edge_index[0].tolist()
        dst_nodes = att_edge_index[1].tolist()
        weights = att_weights.squeeze(-1).tolist()
        for s, d, w in zip(src_nodes, dst_nodes, weights):
            if s != d and (s not in top_culprit or w > top_culprit[s][1]):
                top_culprit[s] = (nodes[d], round(w, 2))

    file_reports = []
    for f in changed_files:
        if f not in node_to_idx:
            continue
        idx = node_to_idx[f]
        risk_pct = int(round(float(xgb_probs[idx]) * 100))
        culprit_file, att_score = top_culprit.get(idx, ("None", 0.0))
        c = churn.get(f, {"co_changes": 0})

        file_reports.append({
            "file": f,
            "risk": risk_pct,
            "instability": round(G.nodes[f]["instability"], 2),
            "co_changes": c["co_changes"],
            "culprit": f"{culprit_file} (att: {att_score})" if culprit_file != "None" else "None",
        })

    overall = max((r["risk"] for r in file_reports), default=10)
    return {"overall_risk": overall, "files": file_reports}

def format_pr_comment(results: dict) -> str:
    lines = [
        "### Architectural Drift & Coupling Report (GATv2 + XGBoost)",
        f"**Overall PR Risk:** `{results['overall_risk']} / 100`",
        "",
        "| Modified File | Drift Risk | Instability | Co-Changes | Primary Coupling Culprit |",
        "| :--- | :---: | :---: | :---: | :--- |",
    ]
    for r in results["files"]:
        lines.append(
            f"| `{r['file']}` | **{r['risk']}%** | `{r['instability']}` | {r['co_changes']} | `{r['culprit']}` |"
        )
    return "\n".join(lines)