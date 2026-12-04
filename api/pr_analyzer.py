from core.graph_builder import build_repo_graph
from core.churn_miner import extract_churn_metrics

def analyze_pr(repo_path: str, head_sha: str, changed_files: list[str]) -> dict:
    G = build_repo_graph(repo_path)
    churn = extract_churn_metrics(repo_path, to_commit=head_sha, lookback_commits=80)

    file_reports = []
    for f in changed_files:
        if f not in G:
            continue
        node = G.nodes[f]
        c = churn.get(f, {"commits": 0, "co_changes": 0})
        # Heuristic baseline score until trained GAT + XGBoost weights are loaded
        raw_score = min(99, int(node["instability"] * 50 + min(c["co_changes"] * 4, 45)))
        neighbors = list(G.successors(f))
        culprit = neighbors[0] if neighbors else "None"

        file_reports.append({
            "file": f,
            "risk": raw_score,
            "instability": round(node["instability"], 2),
            "co_changes": c["co_changes"],
            "culprit": culprit,
        })

    overall = max((r["risk"] for r in file_reports), default=10)
    return {"overall_risk": overall, "files": file_reports}

def format_pr_comment(results: dict) -> str:
    lines = [
        "### Architectural Drift & Coupling Report",
        f"**Overall PR Risk:** `{results['overall_risk']} / 100`",
        "",
        "| Modified File | Drift Risk | Instability | Co-Changes | Top Dependency |",
        "| :--- | :---: | :---: | :---: | :--- |",
    ]
    for r in results["files"]:
        lines.append(
            f"| `{r['file']}` | **{r['risk']}%** | `{r['instability']}` | {r['co_changes']} | `{r['culprit']}` |"
        )
    return "\n".join(lines)