from collections import defaultdict
from itertools import combinations
from pydriller import Repository

def extract_churn_metrics(repo_path: str, to_commit: str | None = None, lookback_commits: int = 80) -> dict:
    stats = defaultdict(lambda: {"commits": 0, "authors": set(), "lines_churn": 0, "co_changes": 0})
    commits = list(Repository(repo_path, to_commit=to_commit, order="reverse").traverse_commits())[:lookback_commits]

    for commit in commits:
        modified_py = [
            m.new_path.replace("\\", "/")
            for m in commit.modified_files
            if m.new_path and m.new_path.endswith(".py")
        ]
        for m in commit.modified_files:
            if m.new_path and m.new_path.endswith(".py"):
                path = m.new_path.replace("\\", "/")
                s = stats[path]
                s["commits"] += 1
                s["authors"].add(commit.author.email)
                s["lines_churn"] += m.added_lines + m.deleted_lines

        if 1 < len(modified_py) <= 15:
            for f1, f2 in combinations(modified_py, 2):
                stats[f1]["co_changes"] += 1
                stats[f2]["co_changes"] += 1

    return {
        path: {
            "commits": d["commits"],
            "unique_authors": len(d["authors"]),
            "lines_churn": d["lines_churn"],
            "co_changes": d["co_changes"],
        }
        for path, d in stats.items()
    }