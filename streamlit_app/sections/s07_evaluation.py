import hashlib
import json
import time

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import batch_evaluation as be
import charts
import feedback_evaluation as fe
import rag_core as rc
import regression_benchmarks as rb
import ui


def _batch_evaluation(engine) -> None:
    st.markdown("#### Batch-evaluate labeled queries")
    st.caption(
        "Upload a UTF-8 CSV with query and relevant_ids columns. Separate multiple "
        "product or policy IDs with a vertical bar (|). The optional intent column "
        "accepts exact-id, conceptual, relational, or custom."
    )
    sample_rows = [
        {
            "query": query,
            "intent": intent,
            "relevant_ids": "|".join(sorted(relevant)),
        }
        for query, (intent, relevant) in list(engine.qrels.items())[:3]
    ]
    template = pd.DataFrame(sample_rows, columns=["query", "intent", "relevant_ids"])
    st.download_button(
        "Download labeled-query CSV template",
        data=template.to_csv(index=False).encode("utf-8"),
        file_name="rag_lab_batch_queries_template.csv",
        mime="text/csv",
        key="batch_eval_template",
    )
    upload = st.file_uploader(
        "Upload labeled-query CSV",
        type=["csv"],
        key="batch_eval_upload",
        max_upload_size=1,
        help="Maximum 500 queries and 1 MB.",
    )
    if upload is None:
        return

    payload = upload.getvalue()
    payload_hash = hashlib.sha256(payload).hexdigest()
    if st.session_state.get("batch_eval_payload_hash") != payload_hash:
        st.session_state.pop("batch_eval_frame", None)
        st.session_state.pop("batch_eval_signature", None)
        st.session_state["batch_eval_payload_hash"] = payload_hash

    valid_ids = set(engine.products["product_id"]) | set(engine.policies["policy_id"])
    try:
        qrels = be.parse_labeled_queries_csv(payload, valid_ids)
    except ValueError as error:
        st.error(f"Could not load batch labels: {error}")
        return

    k = st.slider("Batch evaluation top-k", 1, 10, 5, key="batch_eval_k")
    signature = f"{payload_hash}:{k}"
    if st.session_state.get("batch_eval_signature") != signature:
        st.session_state.pop("batch_eval_frame", None)
    st.success(f"Validated {len(qrels):,} labeled queries.")

    if st.button("Run batch evaluation", key="batch_eval_run"):
        with st.spinner(f"Evaluating {len(qrels):,} queries…"):
            st.session_state["batch_eval_frame"] = rc.evaluate_all(
                engine, k=k, qrels=qrels
            )
        st.session_state["batch_eval_signature"] = signature

    frame = st.session_state.get("batch_eval_frame")
    if frame is None or st.session_state.get("batch_eval_signature") != signature:
        return

    metrics = [f"hit@{k}", f"precision@{k}", f"recall@{k}", "mrr", f"ndcg@{k}"]
    summary = frame.groupby("retriever")[metrics].mean().round(3)
    st.markdown("#### Batch metrics by retriever")
    st.dataframe(summary.reset_index(), hide_index=True, use_container_width=True)
    st.dataframe(frame, hide_index=True, use_container_width=True)
    st.download_button(
        "Download per-query metrics (CSV)",
        data=frame.to_csv(index=False).encode("utf-8"),
        file_name="rag_lab_batch_evaluation.csv",
        mime="text/csv",
        key="batch_eval_results_download",
    )


def _custom_evaluation(engine) -> None:
    if "custom_qrels" not in st.session_state:
        st.session_state["custom_qrels"] = engine.store.load_custom_qrels()
    custom_qrels = st.session_state["custom_qrels"]
    methods = ["sparse", "graph", "hybrid"]
    if engine.embedding_available:
        methods.insert(0, "semantic")
    titles = dict(zip(engine.products["product_id"], engine.products["title"]))
    titles.update(dict(zip(engine.policies["policy_id"], engine.policies["title"])))
    options = sorted(titles)
    query_choices = ["New query"] + list(custom_qrels)
    selected_query = st.selectbox("Choose a query to add or edit", query_choices,
                                  key="custom_eval_selected")
    current_intent, current_relevant = custom_qrels.get(selected_query, ("conceptual", set()))
    query_key = f"custom_eval_query_{selected_query}"
    intent_key = f"custom_eval_intent_{selected_query}"
    relevant_key = f"custom_eval_relevant_{selected_query}"

    with st.form("custom_eval_form"):
        query = st.text_input(
            "Test query",
            value="" if selected_query == "New query" else selected_query,
            key=query_key,
        )
        intent = st.selectbox(
            "Query type", ["exact-id", "conceptual", "relational", "custom"],
            index=["exact-id", "conceptual", "relational", "custom"].index(current_intent),
            key=intent_key,
        )
        relevant = st.multiselect(
            "Relevant products or policies",
            options,
            default=sorted(current_relevant),
            format_func=lambda item: f"{titles[item]} ({item})",
            key=relevant_key,
        )
        saved = st.form_submit_button("Save query label")

    if saved:
        normalized_query = query.strip()
        if not normalized_query:
            st.error("Enter a query before saving.")
        elif not relevant:
            st.error("Choose at least one relevant product or policy.")
        else:
            if selected_query != "New query" and selected_query != normalized_query:
                custom_qrels.pop(selected_query, None)
            custom_qrels[normalized_query] = (intent, set(relevant))
            engine.store.save_custom_qrels(custom_qrels)
            st.session_state.pop("custom_eval_frame", None)
            st.success(f"Saved relevance labels for: {normalized_query}")

    if not custom_qrels:
        st.info("Add a query and mark the products or policies that count as relevant.")
        return

    rows = [
        {"query": query_text, "intent": query_intent,
         "relevant": json.dumps(sorted(relevant_ids))}
        for query_text, (query_intent, relevant_ids) in custom_qrels.items()
    ]
    labels = pd.DataFrame(rows)
    st.dataframe(labels, hide_index=True, use_container_width=True)
    st.download_button(
        "Download custom labels (CSV)",
        data=labels.to_csv(index=False).encode("utf-8"),
        file_name="rag_lab_custom_qrels.csv",
        mime="text/csv",
        key="custom_eval_download",
    )

    remove_query = st.selectbox(
        "Query to remove", list(custom_qrels), key="custom_eval_remove_query"
    )
    if st.button("Remove query", key="custom_eval_remove"):
        del custom_qrels[remove_query]
        engine.store.save_custom_qrels(custom_qrels)
        st.session_state.pop("custom_eval_frame", None)
        st.rerun()

    if st.button("Run evaluation on custom queries", key="custom_eval_run"):
        with st.spinner("Scoring custom queries against available retrievers…"):
            st.session_state["custom_eval_frame"] = rc.evaluate_all(
                engine, k=5, qrels=custom_qrels
            )

    custom_frame = st.session_state.get("custom_eval_frame")
    if custom_frame is not None:
        metrics = ["hit@5", "precision@5", "recall@5", "mrr", "ndcg@5"]
        summary = (custom_frame.groupby("retriever")[metrics].mean()
                   .reindex(methods).round(3))
        st.markdown("#### Custom-query metrics")
        st.dataframe(summary.reset_index(), hide_index=True, use_container_width=True)
        st.dataframe(
            custom_frame[["retriever", "intent", "query", "hit@5", "mrr", "ndcg@5"]],
            hide_index=True, use_container_width=True,
        )


def _feedback_evaluation(engine) -> None:
    feedback = engine.store.list_result_feedback()
    st.markdown("#### Evaluate explicit relevance feedback")
    if not feedback:
        st.info("Mark results as relevant or not relevant in the Playground first.")
        return

    signature = hashlib.sha256(
        json.dumps(feedback, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    k = st.slider("Feedback evaluation top-k", 1, 10, 5, key="feedback_eval_k")
    run_signature = f"{signature}:{k}"
    if st.session_state.get("feedback_eval_signature") != run_signature:
        st.session_state.pop("feedback_eval_frame", None)
    if st.button("Evaluate retrievers against saved judgments",
                 key="feedback_eval_run"):
        with st.spinner("Comparing retrievers with explicitly judged results…"):
            st.session_state["feedback_eval_frame"] = fe.evaluate_feedback(
                engine, feedback, k=k
            )
        st.session_state["feedback_eval_signature"] = run_signature

    frame = st.session_state.get("feedback_eval_frame")
    if frame is None or st.session_state.get("feedback_eval_signature") != run_signature:
        return
    st.caption(
        "Only explicitly judged results count: unjudged results are excluded from "
        "feedback precision. Feedback recall uses all results marked relevant."
    )
    metric_columns = [
        f"feedback_precision@{k}", f"feedback_recall@{k}",
        f"judged@{k}", f"irrelevant@{k}",
    ]
    summary = frame.groupby("retriever")[metric_columns].mean().round(3)
    st.dataframe(summary.reset_index(), hide_index=True, use_container_width=True)
    st.dataframe(frame, hide_index=True, use_container_width=True)
    with st.expander("Saved relevance judgments"):
        st.dataframe(pd.DataFrame(feedback), hide_index=True, use_container_width=True)


def _benchmark_metadata(engine, retrievers: list[str]) -> dict:
    qrels_payload = json.dumps(
        {
            query: [intent, sorted(relevant)]
            for query, (intent, relevant) in sorted(engine.qrels.items())
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    graph_edges = sorted(
        (
            str(source), str(target), str(data.get("relation", key)),
            float(data.get("weight", 1.0)),
        )
        for source, target, key, data in engine.graph.edges(
            keys=True, data=True
        )
    )
    graph_payload = json.dumps(graph_edges, ensure_ascii=False)
    return {
        "k": 5,
        "corpus_hash": rc.corpus_hash(engine.chunks),
        "qrels_hash": hashlib.sha256(qrels_payload.encode("utf-8")).hexdigest(),
        "graph_hash": hashlib.sha256(graph_payload.encode("utf-8")).hexdigest(),
        "retrievers": retrievers,
        "embedding_source": engine.embedding_info.get("source", "unknown"),
    }


def _regression_benchmarks(engine, frame: pd.DataFrame) -> None:
    st.markdown("#### Save and compare regression benchmarks")
    st.caption(
        "Benchmarks are local snapshots of per-retriever nDCG@5. Comparison is blocked "
        "when the corpus, relevance labels, graph, or available retrievers differ."
    )
    metrics = ["hit@5", "mrr", "ndcg@5"]
    current_metrics = (
        frame.groupby("retriever")[metrics].mean().round(6).to_dict("index")
    )
    metadata = _benchmark_metadata(engine, sorted(current_metrics))
    name = st.text_input(
        "Benchmark name", value="Local retrieval baseline",
        key="regression_benchmark_name",
    )
    if st.button("Save current evaluation as benchmark",
                 disabled=not name.strip(), key="regression_benchmark_save"):
        benchmark_id = engine.store.save_benchmark(
            name, metadata, current_metrics
        )
        st.success(f"Saved benchmark #{benchmark_id}.")

    benchmarks = engine.store.list_benchmarks()
    if not benchmarks:
        st.info("Save a baseline to enable regression comparisons.")
        return
    benchmark_by_id = {item["id"]: item for item in benchmarks}
    selected_id = st.selectbox(
        "Compare against",
        list(benchmark_by_id),
        format_func=lambda item: (
            f"#{item} · {benchmark_by_id[item]['name']} · "
            f"{benchmark_by_id[item]['created_at']}"
        ),
        key="regression_benchmark_selected",
    )
    threshold = st.slider(
        "Flag an absolute nDCG@5 drop greater than",
        0.0, 0.5, 0.05, 0.01,
        key="regression_benchmark_threshold",
    )
    baseline = engine.store.load_benchmark(selected_id)
    if baseline["metadata"] != metadata:
        st.warning(
            "This baseline is incompatible with the current corpus, labels, graph, "
            "retrievers, or evaluation cutoff. Save a new benchmark before comparing."
        )
        return

    comparison_frame = rb.compare_ndcg(
        current_metrics, baseline["metrics"], threshold
    )
    if comparison_frame.empty:
        st.info("The selected benchmark has no retrievers in common.")
        return
    st.dataframe(comparison_frame, hide_index=True, use_container_width=True)
    if (comparison_frame["status"] == "Regression").any():
        st.error("One or more retrievers exceeded the configured nDCG@5 drop threshold.")
    else:
        st.success("No retriever exceeded the configured nDCG@5 drop threshold.")


def _compute(engine) -> tuple[pd.DataFrame, pd.DataFrame]:
    started = time.perf_counter()
    frame = rc.evaluate_all(engine, k=5)
    frame.attrs["seconds"] = time.perf_counter() - started

    latency = {}
    queries = list(engine.qrels)
    functions = {
        "semantic": lambda query: rc.dense_rank_ids(engine, query, 10),
        "sparse": lambda query: rc.sparse_rank_ids(engine, query, 10),
        "graph": lambda query: rc.graph_rank_ids(engine, query, 10),
        "hybrid": lambda query: rc.hybrid_search(engine, query, k=10)["doc_id"].tolist(),
    }
    if not engine.embedding_available:
        functions.pop("semantic")
    for name, function in functions.items():
        function(queries[0])
        started = time.perf_counter()
        for query in queries:
            function(query)
        latency[name] = (time.perf_counter() - started) / len(queries) * 1000
    return frame, pd.Series(latency)


def render() -> None:
    engine = ui.get_engine()
    methods = ["sparse", "graph", "hybrid"]
    if engine.embedding_available:
        methods.insert(0, "semantic")

    eval_signature = hashlib.sha256(
        json.dumps(
            _benchmark_metadata(engine, sorted(methods)),
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()
    if st.session_state.get("eval_signature") != eval_signature:
        with st.spinner("Scoring available retrievers against 12 labelled queries…"):
            st.session_state["eval_frame"], st.session_state["eval_latency"] = _compute(engine)
        st.session_state["eval_signature"] = eval_signature

    frame = st.session_state["eval_frame"]
    latency = st.session_state["eval_latency"]
    metrics = ["hit@5", "precision@5", "recall@5", "mrr", "ndcg@5"]
    overall = (frame.groupby("retriever")[metrics].mean()
               .reindex(methods).round(3))

    ui.page_header(
        "Evaluation: prove it, do not vibe it",
        "Twelve queries with labels derived from the data, five metrics, sliced by intent. "
        "This is where opinions about retrievers become numbers.",
        tag="Evaluation",
    )

    hybrid = overall.loc["hybrid"]
    ui.kpi_row([
        ("hybrid nDCG@5", f"{hybrid['ndcg@5']:.3f}", "hybrid"),
        ("hybrid Hit@5", f"{hybrid['hit@5']:.3f}", "semantic"),
        ("hybrid MRR", f"{hybrid['mrr']:.3f}", "sparse"),
        ("queries labelled", f"{len(engine.qrels)}", "graph"),
    ])

    left, right = ui.demo_panel()
    with left:
        st.markdown("#### Aggregate metrics")
        styled = overall.reset_index().rename(columns={"retriever": "retriever"})
        st.dataframe(styled, hide_index=True, use_container_width=True)
        st.caption(
            "Hit@5 asks whether anything relevant appeared. MRR asks how high the first "
            "relevant hit was. nDCG discounts each relevant item by its position."
        )

        st.markdown("#### Latency (mean per query, CPU)")
        ui.latency_chips({name: float(value) for name, value in latency.items()})
        fig = charts.latency_figure(latency, dark=ui.is_dark())
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    with right:
        ui.note_card("metrics")

    ui.divider("The slice that matters: intent")

    intent_left, intent_right = ui.demo_panel()
    with intent_left:
        by_intent = (frame.groupby(["retriever", "intent"])["ndcg@5"].mean()
                     .unstack("intent")
                     .reindex(methods).round(3))
        fig = charts.heatmap_figure(by_intent, dark=ui.is_dark())
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        st.dataframe(by_intent.reset_index(), hide_index=True, use_container_width=True)
        st.caption(
            "Graph scores 0.000 on exact-id and conceptual by design: the router never runs "
            "it there. When it does run, on relational queries, it is the only retriever that works."
        )
    with intent_right:
        ui.note_card("honesty")

    ui.divider("Per-query detail")

    per_query = (frame.pivot_table(index=["intent", "query"], columns="retriever", values="ndcg@5")
                 .reindex(columns=methods).round(3).reset_index())
    st.dataframe(per_query, hide_index=True, use_container_width=True, height=380)

    wins = per_query.melt(id_vars=["intent", "query"], var_name="retriever", value_name="ndcg")
    best = wins.loc[wins.groupby("query")["ndcg"].idxmax()]
    summary = best["retriever"].value_counts().rename_axis("best retriever").reset_index(name="queries won")
    st.markdown("**Who wins each query?**")
    summary_left, summary_right = st.columns([1, 1.6], gap="large")
    with summary_left:
        st.dataframe(summary, hide_index=True, use_container_width=True)
    with summary_right:
        st.markdown(
            """
            Nobody wins everything. Sparse owns exact identifiers, dense owns the
            paraphrase gap, graph owns relations, and the hybrid wins the aggregate
            because it never collapses on a query type.
            """
        )

    with st.expander("How the labels were built (no hand-labelling)", expanded=False):
        rows = []
        for query, (intent, relevant) in engine.qrels.items():
            rows.append({"query": query, "intent": intent, "n_relevant": len(relevant),
                         "sample ids": ", ".join(sorted(relevant)[:6])})
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        st.caption("Labels are derived from catalogue attributes and graph edges, so every "
                   "label is auditable.")

    ui.divider("Build and evaluate your own labelled queries")
    _custom_evaluation(engine)

    ui.divider("Playground relevance feedback")
    _feedback_evaluation(engine)

    ui.divider("Regression checks")
    _regression_benchmarks(engine, frame)

    ui.divider("Evaluate a labeled query batch")
    _batch_evaluation(engine)
