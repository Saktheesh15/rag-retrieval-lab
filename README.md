# RAG Retrieval Lab

**Experimental project.** This repository is purely for educational and experimental purposes.
All product, review, policy and relation data is **synthetic** and does not resemble any real
company, catalogue or industry dataset. Nothing here should be used for production or commercial
decisions.

A hands-on comparison of three retrieval families — semantic (dense), sparse (BM25) and graph —
built on one synthetic e-commerce catalogue, plus the answering layer that keeps the output
grounded.

## What is inside

| Path | What it is |
|---|---|
| `RAG_Retrieval_Comparative_Tutorial.ipynb` | Self-contained tutorial, executed end to end. Explains and implements all three retrievers, evaluates them, and builds a citation-backed answering layer. |
| `streamlit_app/` | Ten-page interactive lab that mirrors the notebook, including local chunking, evaluation, graph editing and custom-corpus workbenches. |
| `Seminar_Script_14Nov2026.docx` | Presenter script: 45-minute walkthrough plus 15-minute Q&A preparation. |
| `data/` | The synthetic catalogue: products, reviews, policies, typed relations and evaluation labels. |
| `run_app.bat` | One-click launcher for the Streamlit app. |
| `requirements.txt` | Pinned versions, validated on Python 3.14 / Windows 11. |

## The dataset

207 products across 12 categories, 716 reviews, 25 policy documents and 1,544 typed relations.
It is generated deterministically from a fixed seed, and it is deliberately hard:

- near-duplicate model names (`WH-1000XM4` / `XM5` / `XM6`)
- exact identifiers (SKUs, part numbers)
- numeric specs (`65W`, `IP68`, `RTX 4060`)
- synonyms and paraphrases that share no words with the catalogue
- relational facts that exist as edges, not sentences
- abstract policy prose (returns, warranty, EMI, installation)

Every failure demo in the notebook and the app comes from one of these rows.

## Quick start

```bat
python -m venv --system-site-packages .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m ipykernel install --user --name rag-seminar --display-name "RAG Seminar (Python 3.14)"
run_app.bat
```

The app opens at <http://localhost:8501>. Select the **RAG Seminar (Python 3.14)** kernel for the
notebook.

First run downloads `all-MiniLM-L6-v2` (~90 MB) once and caches it. Embedding vectors are saved in
`data/chunk_embeddings.npy`; the BM25 and graph indexes are rebuilt in memory. The app currently
uses exact NumPy dot-product search rather than a Chroma collection.

To start without loading or downloading the embedding model, set `RAG_OFFLINE=1` before launching.
In PowerShell:

```powershell
$env:RAG_OFFLINE = "1"
.\run_app.bat
```

In this mode, semantic-only search is disabled; sparse, graph, hybrid, grounded extraction and
local-corpus search remain usable. If model loading fails normally, the app also reports that
dense retrieval is unavailable instead of preventing the rest of the lab from starting.

## What the demos show

| Query | Winner | Why |
|---|---|---|
| `RTX 4060 laptop` | sparse | exact token; embeddings blur 4060 and 4070 |
| "block out engine noise on a flight" | dense | meaning, with zero shared words |
| "accessories compatible with the Dell XPS 15" | graph | set membership over edges |
| "laptop under 70,000" | hybrid + filters | numbers belong in metadata filters |

Measured on 12 labelled queries (`k = 5`):

| Retriever | Hit@5 | nDCG@5 | Mean latency (CPU) |
|---|---|---|---|
| Semantic | 0.750 | 0.463 | ~16 ms |
| Sparse (BM25) | 0.833 | 0.672 | ~2.5 ms |
| Graph | 0.333 | 0.333 | <1 ms |
| Hybrid (RRF) | **1.000** | **0.838** | ~30 ms |

Graph scores low overall by design: the router only runs it on relational queries, where it is
the only method that works.

## Design notes

- **Field-aware chunking.** One product becomes three chunks (description, specifications, review
  digest) so each chunk stays coherent and inside the model's 256-token window.
- **Chunking workbench.** The Dataset page compares field-aware, sentence, paragraph, and
  configurable fixed-window chunks using the same local BM25 retriever, labeled queries, and test
  query. It reports aggregate and per-query metrics without an API.
- **Custom evaluation.** The Evaluation page lets you label queries against products or policies,
  compare available retrievers, and download the labels as CSV. Labels persist in the local
  SQLite database.
- **Batch evaluation.** Upload a labeled-query CSV (`query`, optional `intent`, and
  pipe-separated `relevant_ids`) to score up to 500 queries at once. The page provides a template,
  aggregate and per-query metrics, and a downloadable results CSV; IDs are checked against the
  local product and policy catalogues before evaluation.
- **Routing before fusion.** Digit-bearing queries trust BM25, relational queries enable the graph,
  policy vocabulary enables a policy ranker. Fusion is Reciprocal Rank Fusion on ranks, not scores.
- **Consistent playground filters.** Category and maximum-price filters constrain results from each
  selected retriever, including sparse, graph and hybrid search.
- **Retrieval trace and relevance feedback.** The Playground can show ranked results, hybrid source
  ranks, and candidates removed by category or price filters. Mark results relevant or not relevant;
  the Evaluation page computes metrics against only those explicit judgments.
- **Experiment bundles.** The Playground exports each selected retriever's full result table and a
  JSON manifest containing the query, filters, settings, and measured latency. Runs can also be
  saved to local SQLite history, reopened, downloaded, and compared by retriever and top-k result
  overlap.
- **Local custom corpus.** Upload TXT, Markdown, CSV, or JSON documents and search the saved
  collection using BM25, dense retrieval, or hybrid RRF when the local embedding model is
  available. BM25 remains available offline. Uploads are limited to 10 MB per file, 25 MB per
  collection operation, 5,000 documents and 2,000,000 text characters; data stays in
  `data/rag_lab_local.sqlite3`.
- **Local graph editing.** Add and remove typed relations in the Graph page. Endpoint kinds,
  duplicate edges and successor cycles are validated; edits are persisted locally and do not
  modify the shipped CSV files. The page also reports product and policy coverage gaps and provides
  a bounded one-to-three-hop query builder.
- **Corpus health.** The Local corpus page flags short and very long documents, duplicate content,
  and duplicate titles, with a downloadable per-document report.
- **Regression benchmarks.** Save local evaluation baselines and flag nDCG@5 drops against a
  configurable absolute threshold. Comparisons are blocked if the corpus, labels, graph, retrievers,
  or evaluation cutoff have changed.
- **Local backup and restore.** Export all locally stored lab data to a SQLite backup and restore a
  compatible backup. Restore validates the database and requires explicit confirmation before
  replacing current local data.
- **Grounded answering.** Answers are assembled from verbatim sentences, every numeric claim is
  verified against the cited source, and the system abstains when the evidence is missing.

## Reproducibility

The notebook and the app share the same seed, corpus hash and evaluation labels. The app asserts
that the cached embeddings match a SHA-1 of the chunk text and rebuilds them if they do not, so a
fresh clone produces the same numbers.

## Acknowledgements

Built with `sentence-transformers`, `rank_bm25`, `NetworkX`, `scikit-learn` and `Streamlit`.
The pinned environment also includes ChromaDB, but the current app does not use it to create or
query an index. Model: `sentence-transformers/all-MiniLM-L6-v2`.
