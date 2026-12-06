import subprocess
import networkx as nx
import torch
from torch_geometric.data import Data
from core.graph_builder import build_repo_graph
from core.churn_miner import extract_churn_metrics

FEATURE_COLS = [
    "loc", "in_degree", "out_degree", "instability", "betweenness", "pagerank",
    "commits", "unique_authors", "lines_churn", "co_changes"
]

def get_snapshot_commits(repo_path: str, step: int = 35, max_snapshots: int = 25) -> list[str]:
    out = subprocess.check_output(
        ["git", "-C", repo_path, "log", "--first-parent", "--reverse", "--format=%H"]
    ).decode().splitlines()
    return out[::step][-max_snapshots:]

def compute_drift_labels(G_now: nx.DiGraph, G_future: nx.DiGraph) -> dict[str, int]:
    future_cycles = {n for c in nx.simple_cycles(G_future) if len(c) > 1 for n in c}
    now_cycles = {n for c in nx.simple_cycles(G_now) if len(c) > 1 for n in c}

    labels = {}
    for node in G_now.nodes():
        if node not in G_future:
            labels[node] = 0
            continue
        deg_now = G_now.in_degree(node) + G_now.out_degree(node)
        deg_fut = G_future.in_degree(node) + G_future.out_degree(node)
        entered_cycle = (node in future_cycles) and (node not in now_cycles)
        coupling_spiked = (deg_fut - deg_now) >= 2
        labels[node] = int(entered_cycle or coupling_spiked)
    return labels

def extract_node_features(G: nx.DiGraph, churn: dict) -> tuple[list[str], torch.Tensor, torch.Tensor]:
    nodes = list(G.nodes())
    node_idx = {n: i for i, n in enumerate(nodes)}

    x_rows = []
    for n in nodes:
        g = G.nodes[n]
        c = churn.get(n, {"commits": 0, "unique_authors": 0, "lines_churn": 0, "co_changes": 0})
        x_rows.append([
            g["loc"], g["in_degree"], g["out_degree"],
            g["instability"], g["betweenness"], g["pagerank"],
            c["commits"], c["unique_authors"], c["lines_churn"], c["co_changes"]
        ])

    edges = [[node_idx[u], node_idx[v]] for u, v in G.edges()]
    if edges:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)

    return nodes, torch.tensor(x_rows, dtype=torch.float), edge_index

def build_dataset_for_repo(repo_path: str, lookahead_steps: int = 2) -> list[Data]:
    commits = get_snapshot_commits(repo_path, step=35, max_snapshots=25)
    print(f"Mining {len(commits)} snapshots from {repo_path}...")
    snapshots = []

    for idx, sha in enumerate(commits):
        subprocess.run(["git", "-C", repo_path, "checkout", "-q", sha], check=True)
        G = build_repo_graph(repo_path)
        churn = extract_churn_metrics(repo_path, to_commit=sha, lookback_commits=60)
        snapshots.append((sha, G, churn))
        print(f"  [{idx+1}/{len(commits)}] {sha[:7]} -> {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    subprocess.run(["git", "-C", repo_path, "checkout", "-q", "-"], check=False)

    pyg_graphs = []
    for i in range(len(snapshots) - lookahead_steps):
        sha_now, G_now, churn_now = snapshots[i]
        _, G_fut, _ = snapshots[i + lookahead_steps]
        if G_now.number_of_nodes() < 5 or G_now.number_of_edges() < 2:
            continue

        labels = compute_drift_labels(G_now, G_fut)
        nodes, x, edge_index = extract_node_features(G_now, churn_now)
        y = torch.tensor([labels[n] for n in nodes], dtype=torch.float)
        pyg_graphs.append(Data(x=x, edge_index=edge_index, y=y, node_names=nodes, commit_sha=sha_now))

    return pyg_graphs