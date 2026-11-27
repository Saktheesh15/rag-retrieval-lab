from __future__ import annotations

import streamlit as st

import ui


def render() -> None:
    engine = ui.get_engine()
    ui.page_header(
        "Local backup and restore",
        "Export or restore this project's local SQLite data without a cloud account or service.",
        tag="Backup",
    )
    st.info(
        "A backup contains your saved collections, custom labels and graph relations, "
        "experiment history, relevance feedback, and regression benchmarks."
    )

    try:
        backup = engine.store.create_backup()
    except ValueError as error:
        st.error(f"Could not create a backup: {error}")
    else:
        st.download_button(
            "Download a local database backup",
            data=backup,
            file_name="rag_retrieval_lab_backup.sqlite3",
            mime="application/vnd.sqlite3",
            help="Keep this file somewhere safe. It can contain private documents and queries.",
            key="local_backup_download",
        )

    ui.divider("Restore from a backup")
    uploaded = st.file_uploader(
        "Choose a RAG Retrieval Lab SQLite backup",
        type=["sqlite3", "db"],
        max_upload_size=50,
        key="local_backup_upload",
        help="Maximum backup size: 50 MB.",
    )
    if uploaded is None:
        return

    st.warning(
        "Restoring replaces the current local database, including every saved collection, "
        "experiment, label, relation, feedback record, and benchmark."
    )
    confirmed = st.checkbox(
        "I understand that restore replaces the current local data",
        key="local_backup_confirm_restore",
    )
    if st.button("Validate and restore backup", disabled=not confirmed,
                 key="local_backup_restore"):
        try:
            engine.store.restore_backup(uploaded.getvalue())
        except ValueError as error:
            st.error(f"Could not restore backup: {error}")
        else:
            ui.get_engine.clear()
            st.cache_data.clear()
            st.session_state["local_backup_restore_notice"] = (
                "Backup restored successfully. The application reloaded from the restored database."
            )
            st.rerun()

    notice = st.session_state.pop("local_backup_restore_notice", None)
    if notice:
        st.success(notice)
