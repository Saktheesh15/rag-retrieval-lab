from datetime import datetime, timezone
import hashlib
import time

import pandas as pd
import streamlit as st

import experiment_export
import rag_core as rc
import retrieval_trace as rt
import ui


def _unfiltered_candidates(engine, method: str, query: str) -> pd.DataFrame:
    limit = len(engine.chunks)
    if method == "semantic":
        return rc.semantic_search(engine, query, k=limit)
    if method == "sparse":
        return rc.enrich(engine, rc.bm25_search(engine, query, k=limit))
    if method == "graph":
        return rc.search(engine, method, query, k=limit)
    return rc.hybrid_search(engine, query, k=limit)


def _render_feedback(store, query: str, method: str, frame: pd.DataFrame) -> None:
    st.markdown("#### Label results")
    if not query.strip() or frame.empty:
        st.caption("Enter a query with results to add relevance feedback.")
        return
    query_key = hashlib.sha256(query.strip().encode("utf-8")).hexdigest()[:12]
    seen = set()
    position = 0
    for row in frame.itertuples(index=False):
        doc_id = rc.doc_key(str(row.doc_id))
        if doc_id in seen:
            continue
        seen.add(doc_id)
        position += 1
        existing = store.get_result_feedback(query, doc_id)
        if existing is None:
            status = "Not judged"
        else:
            status = "Relevant" if existing["relevant"] else "Not relevant"
        st.caption(f"{position}. {row.title} ({doc_id}) — saved judgment: {status}")
        relevant_col, irrelevant_col = st.columns(2)
        if relevant_col.button(
            "Mark relevant",
            key=f"pg_feedback_relevant_{method}_{query_key}_{doc_id}_{position}",
        ):
            store.save_result_feedback(query, doc_id, True, method)
            st.rerun()
        if irrelevant_col.button(
            "Mark not relevant",
            key=f"pg_feedback_irrelevant_{method}_{query_key}_{doc_id}_{position}",
        ):
            store.save_result_feedback(query, doc_id, False, method)
            st.rerun()


def _render_saved_history(store) -> None:
    ui.divider("Saved local experiment history")
    saved_runs = store.list_experiments()
    if not saved_runs:
        st.caption("No saved runs yet. Save a Playground run to keep it here.")
        return

    run_by_id = {run["id"]: run for run in saved_runs}
    summary = pd.DataFrame([
        {
            "name": run["name"],
            "saved": run["created_at"],
            "query": run["settings"].get("query", ""),
            "retrievers": ", ".join(run["settings"].get("retrievers", [])),
            "top_k": run["settings"].get("top_k"),
        }
        for run in saved_runs
    ])
    st.dataframe(summary, hide_index=True, use_container_width=True)

    selected_id = st.selectbox(
        "Reopen a saved run",
        list(run_by_id),
        format_func=lambda item: (
            f"#{item} · {run_by_id[item]['name']} · {run_by_id[item]['created_at']}"
        ),
        key="pg_history_open",
    )
    selected_run = store.load_experiment(selected_id)
    try:
        _, frames = experiment_export.read_experiment_archive(
            selected_run["archive"]
        )
    except ValueError as error:
        st.error(f"Could not reopen this saved run: {error}")
        return

    with st.expander("Run details and results", expanded=False):
        st.json(selected_run["settings"])
        if frames:
            result_tabs = st.tabs(list(frames))
            for tab, frame in zip(result_tabs, frames.values()):
                with tab:
                    st.dataframe(frame, hide_index=True, use_container_width=True)
        st.download_button(
            "Download saved experiment bundle (ZIP)",
            data=selected_run["archive"],
            file_name=f"rag_lab_experiment_{selected_id}.zip",
            mime="application/zip",
            key=f"pg_history_download_{selected_id}",
        )
        if st.checkbox(
            "Confirm permanent deletion of this saved run",
            key=f"pg_history_confirm_delete_{selected_id}",
        ) and st.button(
            "Delete saved run",
            key=f"pg_history_delete_{selected_id}",
        ):
            store.delete_experiment(selected_id)
            st.session_state.pop("pg_history_open", None)
            st.session_state.pop("pg_history_compare", None)
            st.rerun()

    st.markdown("#### Compare two saved runs")
    compare_ids = st.multiselect(
        "Choose up to two runs",
        list(run_by_id),
        format_func=lambda item: f"#{item} · {run_by_id[item]['name']}",
        max_selections=2,
        key="pg_history_compare",
    )
    if len(compare_ids) == 2:
        run_a, run_b = (store.load_experiment(item) for item in compare_ids)
        st.caption(
            f"Comparing {run_a['name']} ({run_a['settings'].get('query', '')!r}) "
            f"with {run_b['name']} ({run_b['settings'].get('query', '')!r}). "
            "Top-result overlap is most useful when both runs use the same query."
        )
        try:
            _, frames_a = experiment_export.read_experiment_archive(run_a["archive"])
            _, frames_b = experiment_export.read_experiment_archive(run_b["archive"])
        except ValueError as error:
            st.error(f"Could not compare saved runs: {error}")
            return
        comparison = []
        for retriever in sorted(set(frames_a) & set(frames_b)):
            ids_a = set(frames_a[retriever].get("doc_id", pd.Series(dtype=str)))
            ids_b = set(frames_b[retriever].get("doc_id", pd.Series(dtype=str)))
            union = ids_a | ids_b
            comparison.append({
                "retriever": retriever,
                "top result (run A)": (
                    frames_a[retriever]["doc_id"].iloc[0]
                    if not frames_a[retriever].empty and "doc_id" in frames_a[retriever]
                    else ""
                ),
                "top result (run B)": (
                    frames_b[retriever]["doc_id"].iloc[0]
                    if not frames_b[retriever].empty and "doc_id" in frames_b[retriever]
                    else ""
                ),
                "top-k overlap": round(len(ids_a & ids_b) / len(union), 3) if union else None,
            })
        if comparison:
            st.dataframe(pd.DataFrame(comparison), hide_index=True, use_container_width=True)
        else:
            st.info("The selected runs have no retrievers in common.")


def render() -> None:
    engine = ui.get_engine()

    ui.page_header(
        "Playground: predict, then check",
        "Bring your own query. Choose retrievers and filters, then compare quality, "
        "latency and provenance. The goal is to predict the winner before you run it.",
        tag="Playground",
    )

    left, right = ui.demo_panel()
    with left:
        query = st.text_input("Your query", value="noise cancelling headphones for a long flight",
                              key="pg_query")
        controls = st.columns([1.3, 1, 1])
        available_methods = ["sparse", "graph", "hybrid"]
        if engine.embedding_available:
            available_methods.insert(0, "semantic")
        default_methods = ["sparse", "hybrid"]
        if engine.embedding_available:
            default_methods.insert(0, "semantic")
        st.session_state["pg_methods"] = [
            method for method in st.session_state.get("pg_methods", default_methods)
            if method in available_methods
        ]
        methods = controls[0].multiselect(
            "Retrievers", available_methods, key="pg_methods",
            format_func=lambda name: rc.RETRIEVER_LABELS[name])
        k = controls[1].slider("Top-k", 3, 12, 5, key="pg_k")
        category = controls[2].selectbox(
            "Category", ["(all)"] + sorted(engine.products["category"].unique()), key="pg_cat")
        max_price = st.select_slider(
            "Max price", options=[0, 10000, 25000, 50000, 100000, 200000], value=0,
            format_func=lambda value: "no filter" if value == 0 else f"₹{value:,}",
            key="pg_price")
        st.caption("Category and price filters constrain every selected retriever.")
        show_trace = st.toggle(
            "Show retrieval trace and filter exclusions",
            value=False,
            key="pg_show_trace",
        )
        if not engine.embedding_available:
            st.caption("Dense search is disabled; sparse, graph, and hybrid search remain available.")

        if not methods:
            st.warning("Pick at least one retriever.")
            return

        results = {}
        timings = {}
        for method in methods:
            started = time.perf_counter()
            frame = rc.search(engine, method, query, k=k,
                              category="" if category == "(all)" else category,
                              max_price=max_price if max_price else None)
            timings[method] = (time.perf_counter() - started) * 1000
            results[method] = frame

        ui.latency_chips(timings)

        tabs = st.tabs([rc.RETRIEVER_LABELS[method] for method in methods])
        for tab, method in zip(tabs, methods):
            with tab:
                frame = results[method]
                score_column = "score" if "score" in frame.columns else "rrf_score"
                score_max = None if method in ("semantic", "hybrid") else (
                    float(frame[score_column].max()) if len(frame) else 1.0)
                ui.results_table(frame, score_column=score_column, score_max=score_max,
                                 max_rows=k)
                ui.passage(frame)
                _render_feedback(engine.store, query, method, frame)
                if show_trace:
                    with st.expander("Retrieval trace", expanded=True):
                        trace = rt.build_trace(frame, method)
                        st.dataframe(
                            trace, hide_index=True, use_container_width=True
                        )
                        if category != "(all)" or max_price:
                            candidates = _unfiltered_candidates(engine, method, query)
                            excluded = rt.excluded_by_filters(
                                candidates,
                                None if category == "(all)" else category,
                                max_price if max_price else None,
                            )
                            st.markdown("**Highest-ranked candidates excluded by filters**")
                            excluded_trace = rt.build_trace(excluded.head(k), method)
                            if excluded_trace.empty:
                                st.caption("No ranked candidates were excluded.")
                            else:
                                st.dataframe(
                                    excluded_trace,
                                    hide_index=True,
                                    use_container_width=True,
                                )

        settings = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "query": query,
            "retrievers": methods,
            "top_k": k,
            "category": None if category == "(all)" else category,
            "max_price_inr": max_price or None,
            "latency_ms": timings,
        }
        archive = experiment_export.build_experiment_archive(results, settings)
        st.download_button(
            "Download experiment bundle (ZIP)",
            data=archive,
            file_name="rag_lab_experiment.zip",
            mime="application/zip",
            key="pg_download",
        )
        run_name = st.text_input(
            "Name this run",
            value=query.strip()[:60] or "Untitled experiment",
            key="pg_save_run_name",
        )
        if st.button("Save run locally", key="pg_save_run", disabled=not run_name.strip()):
            experiment_id = engine.store.save_experiment(run_name, settings, archive)
            st.success(f"Saved experiment #{experiment_id} locally.")
    with right:
        ui.note_card("playground")

    ui.divider("Prediction card")

    prediction_left, prediction_right = st.columns([1.65, 1], gap="large")
    with prediction_left:
        st.markdown(
            """
            Ask the room to commit to an answer before pressing run:

            | If the query… | predict | because |
            |---|---|---|
            | contains a SKU or model number | **sparse** | exact token, huge IDF, no synonym drift |
            | describes a feeling or use case | **dense** | meaning match with zero shared words |
            | asks "which X works with Y" | **graph** | it is a set-membership question over edges |
            | mixes constraints | **hybrid + filters** | no single retriever covers all constraints |

            Then validate any hunch on the **Evaluation** page before changing production.
            One query is an anecdote; twelve labelled queries are evidence.
            """
        )
        ui.callout(
            "The transferable skill",
            "Retrieval choice is not a matter of taste. Look at the query: is the signal a "
            "token, a meaning, or a relation? Pick the structure that represents that signal.",
            tone="info",
        )
    with prediction_right:
        ui.note_card("compare")

    _render_saved_history(engine.store)
