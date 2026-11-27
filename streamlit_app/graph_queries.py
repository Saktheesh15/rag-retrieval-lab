"""Bounded multi-hop queries and relationship coverage checks for the local graph."""

from __future__ import annotations

import pandas as pd


def graph_coverage(products: pd.DataFrame, graph) -> tuple[pd.DataFrame, pd.DataFrame]:
    relation_nodes: dict[str, set[str]] = {}
    for source, target, data in graph.edges(data=True):
        relation = data.get("relation")
        if relation in {"COMPATIBLE_WITH", "SUCCESSOR_OF"}:
            relation_nodes.setdefault(relation, set()).update((source, target))

    product_gaps = []
    for _, product in products.iterrows():
        product_id = str(product["product_id"])
        missing = [
            relation
            for relation in ("COMPATIBLE_WITH", "SUCCESSOR_OF")
            if product_id not in relation_nodes.get(relation, set())
        ]
        if missing:
            product_gaps.append({
                "product_id": product_id,
                "title": product["title"],
                "category": product["category"],
                "missing relations": ", ".join(missing),
            })

    covered_categories = {
        source for source, _, data in graph.edges(data=True)
        if data.get("relation") == "GOVERNED_BY"
    }
    category_gaps = [
        {
            "category node": node,
            "category": data.get("label", node),
        }
        for node, data in graph.nodes(data=True)
        if data.get("kind") == "category" and node not in covered_categories
    ]
    return (
        pd.DataFrame(
            product_gaps,
            columns=["product_id", "title", "category", "missing relations"],
        ),
        pd.DataFrame(category_gaps, columns=["category node", "category"]),
    )


def run_multi_hop_query(
    graph,
    start_node: str,
    relations: list[str],
    direction: str = "out",
    max_paths: int = 200,
) -> tuple[pd.DataFrame, bool]:
    if start_node not in graph:
        raise ValueError(f"Unknown starting node: {start_node}.")
    if not 1 <= len(relations) <= 3:
        raise ValueError("Choose between one and three relation hops.")
    if direction not in {"out", "in", "both"}:
        raise ValueError("Direction must be 'out', 'in', or 'both'.")
    if max_paths < 1:
        raise ValueError("Maximum paths must be greater than zero.")

    frontier = [(start_node, [])]
    truncated = False
    for relation in relations:
        following = []
        for current, path in frontier:
            edges = []
            if direction in {"out", "both"}:
                edges.extend(
                    (current, target, key, data)
                    for _, target, key, data in graph.out_edges(
                        current, keys=True, data=True
                    )
                )
            if direction in {"in", "both"}:
                edges.extend(
                    (source, current, key, data)
                    for source, _, key, data in graph.in_edges(
                        current, keys=True, data=True
                    )
                )
            for source, target, key, data in edges:
                if data.get("relation", key) != relation:
                    continue
                next_node = target if source == current else source
                following.append((next_node, path + [(source, target, relation)]))
                if len(following) > max_paths:
                    truncated = True
                    break
            if truncated:
                break
        frontier = following[:max_paths]
        if not frontier:
            break

    rows = []
    for terminal, path in frontier:
        description = []
        for source, target, relation in path:
            source_label = graph.nodes[source].get("label", source)
            target_label = graph.nodes[target].get("label", target)
            description.append(f"{source_label} --{relation}--> {target_label}")
        rows.append({
            "node_id": terminal,
            "node": graph.nodes[terminal].get("label", terminal),
            "kind": graph.nodes[terminal].get("kind", "unknown"),
            "path": " | ".join(description),
        })
    return pd.DataFrame(rows, columns=["node_id", "node", "kind", "path"]), truncated
