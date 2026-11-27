import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import charts
import graph_queries as gq
import rag_core as rc
import ui


def _product_id_by_model(engine, model: str) -> str:
    matches = engine.products.loc[engine.products["subcategory"] == model, "product_id"]
    return matches.iloc[0]


def _compatibility(engine) -> None:
    product_id = _product_id_by_model(engine, "XPS 15 9530")
    graph = engine.graph
    neighbours = rc.neighbours(graph, product_id, "COMPATIBLE_WITH", "both")
    frame = pd.DataFrame([
        {"product_id": node, "title": graph.nodes[node]["label"],
         "category": graph.nodes[node]["category"],
         "price_inr": graph.nodes[node]["price_inr"],
         "warranty_months": graph.nodes[node]["warranty_months"],
         "path": f"{rc.node_label(graph, product_id)} --COMPATIBLE_WITH--> {graph.nodes[node]['label']}"}
        for node in neighbours
    ]).sort_values("price_inr")
    st.markdown(f"**Seed:** {graph.nodes[product_id]['label']} · {len(frame)} compatible products")
    st.dataframe(
        frame[["product_id", "title", "category", "price_inr", "warranty_months"]],
        hide_index=True, use_container_width=True,
        column_config={"price_inr": st.column_config.NumberColumn("price", format="₹%d")},
    )
    with st.expander("Show provenance paths", expanded=False):
        for path in frame["path"].head(6):
            st.code(path, language="text")


def _succession(engine) -> None:
    graph = engine.graph
    start = _product_id_by_model(engine, "WH-1000XM4")
    chain, current = [start], start
    for _ in range(6):
        following = rc.neighbours(graph, current, "SUCCESSOR_OF", "out")
        if not following:
            break
        current = following[0]
        chain.append(current)

    rows = []
    for position, node in enumerate(chain):
        data = graph.nodes[node]
        rows.append({
            "step": position,
            "product_id": node,
            "title": data["label"],
            "price_inr": data["price_inr"],
            "warranty_months": data["warranty_months"],
            "role": "newest" if position == len(chain) - 1 else f"step {position}",
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True,
                 column_config={"price_inr": st.column_config.NumberColumn("price", format="₹%d")})
    st.markdown("**Provenance**")
    for older, newer in zip(chain, chain[1:]):
        st.code(f"{rc.node_label(graph, older)} --SUCCESSOR_OF--> {rc.node_label(graph, newer)}",
                language="text")


def _aggregation(engine, min_warranty: int) -> None:
    graph = engine.graph
    rows = []
    for laptop in engine.products.loc[engine.products["category"] == "Laptops", "product_id"]:
        for accessory in rc.neighbours(graph, laptop, "COMPATIBLE_WITH", "both"):
            data = graph.nodes[accessory]
            if data["kind"] != "product" or data["category"] == "Laptops":
                continue
            if data["warranty_months"] >= min_warranty:
                rows.append({"brand": data["brand"], "accessory": data["label"],
                             "category": data["category"], "price_inr": data["price_inr"],
                             "warranty_months": data["warranty_months"],
                             "for_laptop": graph.nodes[laptop]["label"]})
    if not rows:
        st.info("No edges matched — a coverage gap, which is the graph's failure mode.")
        return
    frame = pd.DataFrame(rows)
    ranking = (frame.groupby("brand")
               .agg(accessories=("accessory", "nunique"),
                    avg_price=("price_inr", "mean"),
                    max_warranty=("warranty_months", "max"))
               .sort_values("accessories", ascending=False).reset_index())
    ranking["avg_price"] = ranking["avg_price"].round(0).astype(int)
    st.dataframe(ranking, hide_index=True, use_container_width=True,
                 column_config={"avg_price": st.column_config.NumberColumn("avg price", format="₹%d")})
    top_brand = ranking.iloc[0]["brand"]
    st.markdown(f"**Top brand:** {top_brand} — {int(ranking.iloc[0]['accessories'])} qualifying accessories")
    st.dataframe(
        frame[frame["brand"] == top_brand][["accessory", "category", "price_inr", "warranty_months", "for_laptop"]],
        hide_index=True, use_container_width=True,
        column_config={"price_inr": st.column_config.NumberColumn("price", format="₹%d")},
    )


def _policy(engine) -> None:
    graph = engine.graph
    category = "CAT:Earbuds"
    policies = rc.neighbours(graph, category, "GOVERNED_BY", "out")
    st.markdown(f"**Seed:** {rc.node_label(graph, category)}")
    for policy_id in policies:
        row = engine.policies.set_index("policy_id").loc[policy_id]
        st.markdown(f"**{policy_id} — {row['title']}**")
        st.write(row["text"])
        st.code(f"Earbuds --GOVERNED_BY--> {row['title']}", language="text")


def _multi_hop_query_builder(engine) -> None:
    graph = engine.graph
    labels = {
        node: f"{data.get('label', node)} ({data.get('kind', 'unknown')}: {node})"
        for node, data in graph.nodes(data=True)
    }
    node_options = sorted(graph.nodes, key=lambda node: labels[node].casefold())
    relation_options = sorted({
        data.get("relation", key)
        for _, _, key, data in graph.edges(keys=True, data=True)
    })
    if not node_options or not relation_options:
        st.info("The graph has no nodes or relations to query.")
        return

    default_start = _product_id_by_model(engine, "XPS 15 9530")
    controls = st.columns([2, 1, 1])
    start_node = controls[0].selectbox(
        "Starting node", node_options, index=node_options.index(default_start),
        format_func=lambda node: labels[node],
        key="graph_query_start",
    )
    hops = controls[1].slider("Hops", 1, 3, 2, key="graph_query_hops")
    direction_labels = {
        "out": "Follow outgoing edges",
        "in": "Follow incoming edges",
        "both": "Follow either direction",
    }
    direction = controls[2].selectbox(
        "Direction", list(direction_labels),
        format_func=lambda value: direction_labels[value],
        key="graph_query_direction",
    )
    chosen_relations = []
    relation_cols = st.columns(hops)
    for index in range(hops):
        preferred = ("COMPATIBLE_WITH", "IN_CATEGORY")[min(index, 1)]
        relation_index = (
            relation_options.index(preferred) if preferred in relation_options else 0
        )
        chosen_relations.append(relation_cols[index].selectbox(
            f"Hop {index + 1} relation",
            relation_options,
            index=relation_index,
            key=f"graph_query_relation_{index + 1}",
        ))

    results, truncated = gq.run_multi_hop_query(
        graph, start_node, chosen_relations, direction=direction
    )
    st.caption(
        "The query follows only the selected relationship sequence; it does not execute "
        "user-provided code or issue network requests."
    )
    if results.empty:
        st.info("No paths match this starting node and relation sequence.")
        return
    st.dataframe(results.drop(columns=["node_id"]), hide_index=True, use_container_width=True)
    if truncated:
        st.warning("Showing the first 200 paths. Narrow the query to inspect fewer results.")


def _local_graph_editor(engine) -> None:
    st.markdown("#### Add a local graph relation")
    relation = st.selectbox(
        "Relation type",
        sorted(rc.RELATION_ENDPOINT_KINDS),
        key="local_relation_type",
    )
    source_kind, target_kind = rc.RELATION_ENDPOINT_KINDS[relation]
    source_options = [
        node for node, data in engine.graph.nodes(data=True)
        if data.get("kind") == source_kind
    ]
    target_options = [
        node for node, data in engine.graph.nodes(data=True)
        if data.get("kind") == target_kind
    ]
    labels = {node: data.get("label", node) for node, data in engine.graph.nodes(data=True)}

    with st.form("local_graph_relation_form"):
        source = st.selectbox("Source node", source_options,
                              format_func=lambda node: f"{labels[node]} ({node})")
        target = st.selectbox("Target node", target_options,
                              format_func=lambda node: f"{labels[node]} ({node})")
        submitted = st.form_submit_button("Add relation")

    if submitted:
        error = rc.validate_graph_relation(engine.graph, source, target, relation)
        if error:
            st.error(error)
        else:
            rc.add_custom_relation(engine, source, target, relation)
            st.success("Relation saved locally and added to the active graph.")
            st.rerun()

    custom_rows = [
        {"source": source_id, "relation": edge_key, "target": target_id,
         "source_label": labels.get(source_id, source_id),
         "target_label": labels.get(target_id, target_id)}
        for source_id, target_id, edge_key, data
        in engine.graph.edges(keys=True, data=True)
        if data.get("custom")
    ]
    if not custom_rows:
        st.caption("No custom local relations have been added.")
        return

    custom_frame = pd.DataFrame(custom_rows)
    st.dataframe(
        custom_frame[["source_label", "relation", "target_label"]],
        hide_index=True,
        use_container_width=True,
    )
    selected = st.selectbox(
        "Locally added relation to remove",
        custom_frame.index.tolist(),
        format_func=lambda index: (
            f"{custom_frame.loc[index, 'source_label']} "
            f"--{custom_frame.loc[index, 'relation']}--> "
            f"{custom_frame.loc[index, 'target_label']}"
        ),
        key="local_relation_remove",
    )
    if st.button("Remove selected relation", key="remove_local_relation"):
        row = custom_frame.loc[selected]
        rc.delete_custom_relation(engine, row["source"], row["target"], row["relation"])
        st.rerun()


def render() -> None:
    engine = ui.get_engine()
    graph = engine.graph
    kinds = pd.Series([data["kind"] for _, data in graph.nodes(data=True)]).value_counts()

    ui.page_header(
        "Graph retrieval: facts that are edges, not sentences",
        "Compatibility, succession and policy paths. Every answer arrives with the "
        "traversal that produced it, which is the point.",
        tag="Graph",
    )

    ui.kpi_row([
        ("nodes", f"{graph.number_of_nodes():,}", "graph"),
        ("edges", f"{graph.number_of_edges():,}", "graph"),
        ("products", f"{kinds.get('product', 0)}", "semantic"),
        ("policies", f"{kinds.get('policy', 0)}", "hybrid"),
    ])

    left, right = ui.demo_panel()
    with left:
        product_ids = engine.products.sort_values("title")["product_id"].tolist()
        chosen = st.selectbox(
            "Neighbourhood of a product",
            product_ids,
            index=product_ids.index(_product_id_by_model(engine, "XPS 15 9530")),
            format_func=lambda pid: engine.products.set_index("product_id").loc[pid, "title"],
            key="graph_product",
        )
        with st.spinner("Laying out the 2-hop subgraph…"):
            fig, node_count, edge_count = charts.subgraph_figure(engine, chosen, radius=2,
                                                                 dark=ui.is_dark())
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        st.caption(f"2-hop neighbourhood: {node_count} nodes, {edge_count} edges. "
                   "Blue products, orange brands, green categories, purple policies.")

        st.markdown("### Entity linking")
        link_query = st.text_input(
            "Free text → seed nodes",
            value="I am looking at the Dell XPS 15 9530 — what works with it?",
            key="graph_link_query",
        )
        links = rc.link_entities(engine, link_query)
        if links:
            st.dataframe(
                pd.DataFrame(links, columns=["node", "kind", "match length"]),
                hide_index=True, use_container_width=True,
            )
        else:
            st.warning("No entity matched. The graph cannot answer what it cannot link.")
    with right:
        ui.note_card("kg")

    ui.divider("Four traversal demos")

    demo = st.segmented_control(
        "Choose a traversal",
        ["Compatibility", "Succession", "Aggregation", "Policy path"],
        default="Compatibility",
        key="graph_demo",
    )

    demo_left, demo_right = ui.demo_panel()
    with demo_left:
        if demo == "Succession":
            _succession(engine)
        elif demo == "Aggregation":
            threshold = st.slider("Minimum warranty (months)", 6, 36, 12, step=6,
                                  key="graph_warranty")
            _aggregation(engine, threshold)
        elif demo == "Policy path":
            _policy(engine)
        else:
            _compatibility(engine)
    with demo_right:
        key = {"Compatibility": "compat", "Succession": "successor",
               "Aggregation": "aggregation", "Policy path": "policy"}.get(demo, "compat")
        ui.note_card(key)

    ui.divider("Graph coverage")
    coverage = pd.Series({
        "products with a compatibility edge": int(engine.products["product_id"].isin(
            {source for source, _, data in graph.edges(data=True) if data["relation"] == "COMPATIBLE_WITH"}
            | {target for _, target, data in graph.edges(data=True) if data["relation"] == "COMPATIBLE_WITH"}
        ).sum()),
        "products with a successor edge": int(engine.products["product_id"].isin(
            {source for source, _, data in graph.edges(data=True) if data["relation"] == "SUCCESSOR_OF"}
            | {target for _, target, data in graph.edges(data=True) if data["relation"] == "SUCCESSOR_OF"}
        ).sum()),
        "categories mapped to a policy": len({source for source, _, data in graph.edges(data=True)
                                                     if data["relation"] == "GOVERNED_BY"
                                                     and source.startswith("CAT:")}),
    })
    fig = charts.bar_figure(coverage, horizontal=True, color=rc.PALETTE["graph"],
                            title="How much of the catalogue is connected?")
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    st.caption(
        "Coverage is the graph's honest weakness: a missing edge is a silent failure. "
        "Vectors can improvise; a graph cannot."
    )
    product_gaps, category_gaps = gq.graph_coverage(engine.products, graph)
    gap_products, gap_categories = st.tabs(["Product relation gaps", "Policy coverage gaps"])
    with gap_products:
        if product_gaps.empty:
            st.success("Every product has both compatibility and succession coverage.")
        else:
            st.warning(f"{len(product_gaps):,} products lack one or more relation types.")
            st.dataframe(product_gaps, hide_index=True, use_container_width=True)
    with gap_categories:
        if category_gaps.empty:
            st.success("Every category has a mapped policy.")
        else:
            st.warning(f"{len(category_gaps):,} categories have no mapped policy.")
            st.dataframe(category_gaps, hide_index=True, use_container_width=True)

    ui.divider("Multi-hop graph query builder")
    _multi_hop_query_builder(engine)

    ui.divider("Local graph editor and validation")
    st.caption(
        "Added edges are stored in the local SQLite database. Shipped CSV relations are not edited."
    )
    _local_graph_editor(engine)
