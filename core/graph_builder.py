from pathlib import Path
import networkx as nx
from tree_sitter import Language, Parser, Query, QueryCursor
import tree_sitter_python as tspython

PY_LANGUAGE = Language(tspython.language())
parser = Parser(PY_LANGUAGE)

IMPORT_QUERY = Query(
    PY_LANGUAGE,
    """
    (import_statement name: (dotted_name) @abs_imp)
    (import_from_statement module_name: (dotted_name) @abs_imp)
    (import_from_statement module_name: (relative_import) @rel_imp)
    """,
)

def extract_imports(code_bytes: bytes, rel_path: str) -> list[str]:
    tree = parser.parse(code_bytes)
    imports = []
    captures = QueryCursor(IMPORT_QUERY).captures(tree.root_node)

    for node in captures.get("abs_imp", []):
        imports.append(code_bytes[node.start_byte:node.end_byte].decode("utf-8"))

    # Resolve relative imports (e.g., ".models" or "..utils") against current file's package
    pkg_parts = rel_path.replace("\\", "/").split("/")[:-1]
    for node in captures.get("rel_imp", []):
        raw = code_bytes[node.start_byte:node.end_byte].decode("utf-8")
        dots = len(raw) - len(raw.lstrip("."))
        remainder = raw[dots:]
        up = dots - 1
        base = pkg_parts[: len(pkg_parts) - up] if up <= len(pkg_parts) else []
        resolved = ".".join(base + ([remainder] if remainder else []))
        if resolved:
            imports.append(resolved)

    return imports

def build_repo_graph(repo_path: str) -> nx.DiGraph:
    root = Path(repo_path)
    G = nx.DiGraph()
    module_map = {}

    py_files = [
        p for p in root.rglob("*.py")
        if ".venv" not in p.parts and "test" not in p.name.lower()
    ]

    for f in py_files:
        rel_path = f.relative_to(root).as_posix()
        mod_name = rel_path.replace("/", ".").removesuffix(".py")
        if mod_name.endswith(".__init__"):
            mod_name = mod_name.removesuffix(".__init__")
        module_map[mod_name] = rel_path
        code_bytes = f.read_bytes()
        G.add_node(rel_path, loc=len(code_bytes.splitlines()), mod_name=mod_name)

    for rel_path in list(G.nodes()):
        code_bytes = (root / rel_path).read_bytes()
        for imp in extract_imports(code_bytes, rel_path):
            for mod_name, target_path in module_map.items():
                if (imp == mod_name or imp.startswith(mod_name + ".")) and rel_path != target_path:
                    G.add_edge(rel_path, target_path)

    in_deg = dict(G.in_degree())
    out_deg = dict(G.out_degree())
    betweenness = nx.betweenness_centrality(G) if len(G) > 0 else {}
    pagerank = nx.pagerank(G) if len(G) > 0 else {}

    for node in G.nodes():
        ca, ce = in_deg.get(node, 0), out_deg.get(node, 0)
        G.nodes[node]["in_degree"] = ca
        G.nodes[node]["out_degree"] = ce
        G.nodes[node]["instability"] = ce / (ca + ce) if (ca + ce) > 0 else 0.0
        G.nodes[node]["betweenness"] = betweenness.get(node, 0.0)
        G.nodes[node]["pagerank"] = pagerank.get(node, 0.0)

    return G