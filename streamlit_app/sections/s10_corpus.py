from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import streamlit as st

import custom_corpus as cc
import corpus_health as ch
import rag_core as rc
import ui

MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_COLLECTION_BYTES = 25 * 1024 * 1024
MAX_DOCUMENTS = cc.MAX_DOCUMENTS_PER_FILE
MAX_TEXT_CHARACTERS = cc.MAX_DOCUMENT_CHARACTERS


def _chunks_signature(chunks: pd.DataFrame) -> str:
    digest = hashlib.sha256()
    for row in chunks.itertuples(index=False):
        digest.update(str(row.doc_id).encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(row.text).encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


@st.cache_resource(show_spinner="Preparing local BM25 index...")
def _cached_bm25_index(signature: str, _texts: tuple[str, ...]) -> rc.BM25Index:
    if not signature:
        raise ValueError("Collection signature must not be empty.")
    return rc.BM25Index(list(_texts))


@st.cache_resource(show_spinner="Embedding local document chunks...")
def _cached_chunk_embeddings(
    signature: str,
    _texts: tuple[str, ...],
) -> np.ndarray:
    if not signature:
        raise ValueError("Collection signature must not be empty.")
    return rc.embed_texts(_texts)


def _parse_uploads(files) -> tuple[list[dict], list[str]]:
    documents = []
    errors = []
    total_bytes = sum(upload.size for upload in files)
    if total_bytes > MAX_COLLECTION_BYTES:
        return [], ["Selected files exceed the 25 MB collection upload limit."]

    for upload in files:
        if upload.size > MAX_FILE_BYTES:
            errors.append(f"{upload.name}: exceeds the 10 MB per-file limit.")
            continue
        try:
            documents.extend(cc.parse_uploaded_document(upload.name, upload.getvalue()))
        except ValueError as error:
            errors.append(f"{upload.name}: {error}")

    if len(documents) > MAX_DOCUMENTS:
        errors.append(f"Collection exceeds the {MAX_DOCUMENTS:,}-document limit.")
    if sum(len(item["text"]) for item in documents) > MAX_TEXT_CHARACTERS:
        errors.append("Collection text exceeds the 2,000,000-character limit.")
    if len({item["doc_id"] for item in documents}) != len(documents):
        errors.append("The upload contains duplicate documents; remove repeated files.")
    return documents, errors


def _search_collection(
    collection_name: str,
    documents: list[dict],
    embedding_available: bool,
) -> None:
    st.markdown("#### Search this local collection")
    chunk_size = st.slider("Words per chunk", 50, 400, 120, 10, key="custom_chunk_size")
    overlap = st.slider(
        "Word overlap",
        0,
        min(100, chunk_size - 1),
        min(20, chunk_size - 1),
        5,
        key="custom_chunk_overlap",
    )
    chunks = cc.build_document_chunks(documents, chunk_size, overlap)
    if chunks.empty:
        st.info("This collection has no searchable chunks.")
        return

    methods = ["BM25"]
    if embedding_available:
        methods.extend(["Dense", "Hybrid"])
    method = st.selectbox("Retriever", methods, key=f"custom_method_{collection_name}")
    query = st.text_input("Search query", key=f"custom_search_{collection_name}")
    top_k = st.slider("Results", 1, 10, 5, key="custom_top_k")
    st.caption(f"{len(documents):,} documents · {len(chunks):,} chunks · local retrieval.")
    if not embedding_available:
        st.caption("Dense and hybrid search are unavailable; BM25 continues to work offline.")
    if not query.strip():
        return

    signature = _chunks_signature(chunks)
    texts = tuple(chunks["text"].astype(str))
    sparse_index = _cached_bm25_index(signature, texts)
    dense_vectors = None
    if method in {"Dense", "Hybrid"}:
        dense_vectors = _cached_chunk_embeddings(signature, texts)
    results = cc.search_document_chunks(
        chunks,
        query,
        method,
        top_k,
        bm25_index=sparse_index,
        dense_vectors=dense_vectors,
    )
    if results.empty:
        st.info("No matching text found. Try different query terms.")
    else:
        ui.results_table(results, max_rows=top_k)
        ui.passage(results)
        st.download_button(
            "Download search results (CSV)",
            data=results.to_csv(index=False).encode("utf-8"),
            file_name="local_collection_results.csv",
            mime="text/csv",
            key=f"custom_results_download_{collection_name}",
        )


def render() -> None:
    engine = ui.get_engine()
    store = engine.store

    ui.page_header(
        "Your local document collection",
        "Upload TXT, Markdown, CSV, or JSON files, persist them locally, and search "
        "their contents with BM25, dense, or hybrid retrieval.",
        tag="Local corpus",
    )
    st.info(
        "Files and collection data stay in this project’s local SQLite database. "
        "No external API or paid service is used."
    )

    uploaded_files = st.file_uploader(
        "Choose documents",
        type=["txt", "md", "csv", "json"],
        accept_multiple_files=True,
        key="custom_corpus_uploads",
        help="Limit: 10 MB per file, 25 MB per collection upload.",
    )
    if uploaded_files:
        documents, errors = _parse_uploads(uploaded_files)
        for error in errors:
            st.error(error)
        if documents:
            st.dataframe(
                pd.DataFrame([
                    {"title": item["title"], "document_id": item["doc_id"],
                     "characters": len(item["text"])}
                    for item in documents[:100]
                ]),
                hide_index=True,
                use_container_width=True,
            )
            if len(documents) > 100:
                st.caption("Preview limited to the first 100 documents.")
            names = [item["name"] for item in store.list_collections()]
            name_col, replace_col = st.columns([2, 1])
            collection_name = name_col.text_input(
                "Collection name", value="my-documents", key="custom_collection_name"
            ).strip()
            replace = replace_col.checkbox(
                "Replace if it exists", key="custom_collection_replace"
            )
            if st.button("Save collection locally", disabled=bool(errors)):
                if not collection_name:
                    st.error("Enter a collection name.")
                elif collection_name in names and not replace:
                    st.error("That collection already exists. Enable replace to overwrite it.")
                else:
                    store.save_collection(collection_name, documents, replace=replace)
                    st.success(f"Saved {len(documents):,} documents in '{collection_name}'.")
                    st.rerun()

    ui.divider("Saved local collections")
    collections = store.list_collections()
    if not collections:
        st.caption("No collections yet. Upload documents above to create one.")
        return

    collection_summary = pd.DataFrame(collections).rename(columns={
        "name": "collection",
        "created_at": "created",
        "document_count": "documents",
    })
    st.dataframe(collection_summary, hide_index=True, use_container_width=True)
    selected = st.selectbox(
        "Collection to search",
        [item["name"] for item in collections],
        key="custom_collection_selected",
    )
    documents = store.load_documents(selected)
    ui.divider("Corpus health report")
    health, document_health = ch.analyze_documents(documents)
    health_cols = st.columns(4)
    health_cols[0].metric("Documents", f"{health['documents']:,}")
    health_cols[1].metric("Short (<20 words)", f"{health['short_documents']:,}")
    health_cols[2].metric("Repeated content", f"{health['duplicate_documents']:,}")
    health_cols[3].metric("Very long (>2,000 words)", f"{health['long_documents']:,}")
    st.caption(
        f"{health['total_words']:,} total words · {health['average_words']:.1f} average words "
        f"per document · {health['duplicate_titles']:,} duplicate titles."
    )
    issues = document_health[document_health["issues"] != "None"]
    if issues.empty:
        st.success("No short, very long, duplicate-content, or duplicate-title issues found.")
    else:
        st.warning(f"{len(issues):,} documents have one or more review flags.")
        st.dataframe(issues.head(100), hide_index=True, use_container_width=True)
        if len(issues) > 100:
            st.caption("Issue preview limited to the first 100 documents.")
    with st.expander("Health-check definitions"):
        st.markdown(
            "- **Short:** fewer than 20 words.\n"
            "- **Very long:** more than 2,000 words; consider splitting before retrieval.\n"
            "- **Repeated content:** normalized text matches another document exactly.\n"
            "- **Duplicate title:** titles match after trimming and case normalization."
        )
    st.download_button(
        "Download document health report (CSV)",
        data=document_health.to_csv(index=False).encode("utf-8"),
        file_name="local_corpus_health.csv",
        mime="text/csv",
        key=f"corpus_health_download_{selected}",
    )
    ui.divider("Search")
    _search_collection(selected, documents, engine.embedding_available)

    st.markdown("#### Remove a collection")
    confirmed = st.checkbox(
        f"Permanently delete '{selected}' and its stored documents",
        key=f"confirm_delete_collection_{selected}",
    )
    if st.button("Delete collection", disabled=not confirmed,
                 key=f"delete_collection_{selected}"):
        store.delete_collection(selected)
        st.rerun()
