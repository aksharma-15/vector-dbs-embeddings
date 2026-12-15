# Vector Databases & Embeddings — FAISS, ChromaDB & `supportKB`

A hands-on repository exploring dense text embeddings, semantic similarity search, and two widely used vector search tools — **FAISS** and **ChromaDB** — along with a working mini-project (**`supportKB`**) that implements a persistent, metadata-filtered customer support knowledge base.

---

## Why This Repo Exists

Traditional keyword matching (`SQL LIKE '%term%'`, basic string containment) fails when users phrase queries differently from stored documents (e.g., searching `"laptop"` and missing `"MacBook Pro 16"` or `"Dell XPS 15"`).

This repo walks through the core retrieval layer behind modern semantic search and RAG systems:

1. **Keyword vs. Semantic Search** — Why exact lexical matching breaks down and how dense vector representations capture semantic proximity.
2. **Embedding Generation** — Generating 384-dimensional embeddings locally with `sentence-transformers` (`all-MiniLM-L6-v2`), measuring pairwise cosine similarity, and comparing local models against hosted APIs (e.g., OpenAI Embeddings).
3. **FAISS (`IndexFlatL2`)** — Building an exact nearest-neighbor index, handling `float32` tensor requirements, vector normalization, and top-`k` similarity retrieval.
4. **ChromaDB & `supportKB`** — Persisting embeddings on disk with `PersistentClient`, storing structured metadata, and combining vector similarity with exact metadata filtering (`where` clauses).

---

## Repository Structure

```text
vector-dbs-embeddings/
├── vector-db-embeddings.ipynb       # End-to-end walkthrough: embeddings, cosine similarity, FAISS & ChromaDB
├── Semantic_Search_Architecture.pdf # 15-page visual reference on semantic search architecture
├── supportKB/
│   ├── supportKB.py                 # Standalone ChromaDB-backed customer support knowledge base
│   └── support_kb/                  # Persisted ChromaDB store (SQLite + HNSW index files)
├── support_kb/                      # Persisted ChromaDB store created when running the notebook from root
└── LICENSE                          # MIT License
```

---

## FAISS vs. ChromaDB: Practical Trade-offs

Both tools appear in this repo because they solve overlapping but distinct engineering problems:

| Dimension | FAISS (`faiss-cpu` / `faiss-gpu`) | ChromaDB (`chromadb`) |
| :--- | :--- | :--- |
| **Core Role** | Low-level vector similarity search library (Meta AI) | Full-featured embedded/client-server vector database |
| **Embeddings** | Bring your own (`float32` NumPy arrays) | Built-in default embeddings or custom embedding functions |
| **Metadata Filtering** | Not built-in (requires external mapping/post-filtering) | Native `where` metadata & document filtering |
| **Persistence** | Manual (`faiss.write_index` / `faiss.read_index`) | Built-in via `PersistentClient(path=...)` |
| **Best Used For** | High-throughput, billion-scale ANN search & custom retrieval engines | Rapid RAG prototypes, semantic KBs, and apps needing metadata filters |

---

## Tech Stack & Prerequisites

- **Python** 3.9+
- **Embeddings:** `sentence-transformers` (`all-MiniLM-L6-v2`)
- **Vector Search:** `faiss-cpu`, `chromadb`
- **Numerics / Metrics:** `numpy`, `scikit-learn`
- **Notebook Runtime:** `jupyter`, `ipywidgets`

---

## Quickstart

### 1. Clone the repository

```bash
git clone https://github.com/aksharma-15/vector-dbs-embeddings.git
cd vector-dbs-embeddings
```

### 2. Create a virtual environment and install dependencies

```bash
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate

pip install sentence-transformers faiss-cpu chromadb numpy scikit-learn jupyter ipywidgets
```

> **Note on FAISS:** Use `faiss-cpu` for Windows, macOS, and standard CPU-based RAG workloads. `faiss-gpu` is only supported on Linux with compatible CUDA toolkits.

### 3. Explore the walkthrough notebook

```bash
jupyter notebook vector-db-embeddings.ipynb
```

Key sections covered in `vector-db-embeddings.ipynb`:
- **E-commerce keyword failure demo** (`"laptop"` vs. product catalog)
- **Cosine similarity matrix** across semantically related vs. unrelated queries
- **FAISS workflow:** encode documents → cast to `float32` → `faiss.IndexFlatL2(384)` → `index.add()` → `index.search(query_vec, k=3)`
- **ChromaDB workflow:** persistent collection setup and filtered retrieval

---

## Mini-Project: `supportKB`

`supportKB` (`supportKB/supportKB.py`) is a lightweight semantic search engine for customer support articles built on **ChromaDB**. Instead of requiring exact keyword matches, users can ask natural-language questions (like *"I can't access my account"*) and retrieve the most relevant help articles scoped to a specific category.

### How It Works

1. **Persistent Storage:** Initializes `chromadb.PersistentClient(path="./support_kb")` and loads/creates the `articles` collection.
2. **Indexing (`add_article`):**
   - Concatenates `title` and `content` (`"{title}. {content}"`) so both headline intent and body details inform the embedding.
   - Generates a timestamp-based `doc_id` and stores `title`, `category`, comma-joined `tags`, and ISO-8601 `added_date` in Chroma metadata.
3. **Filtered Semantic Search (`search_articles`):**
   - Accepts a natural-language `query`, an optional `category` filter (`where={"category": category}`), and `top_k`.
   - Computes a normalized relevance score (`1 - distance`) and returns structured article dictionaries.

### API Overview

```python
from supportKB import SupportKB

kb = SupportKB()

# Ingest an article
kb.add_article(
    title="How to Reset Password",
    content="To reset your password, click 'Forgot Password' on the login page...",
    category="account",
    tags=["password", "login", "security"],
)

# Run a category-filtered semantic query
results = kb.search_articles(
    query="I can't access my account",
    category="account",
    top_k=3,
)
```

### Running `supportKB`

Run the script from inside the `supportKB/` directory so it uses the local `supportKB/support_kb/` database path:

```bash
cd supportKB
python supportKB.py
```

#### Example Output

```text
Query: I can't access my account

1. Troubleshooting Login Issues
 Category: account
 Relevance: 32.45%
 Tags: login, troubleshooting

2. How to Reset Password
 Category: account
 Relevance: 18.70%
 Tags: password, login, security
```

*(Exact relevance scores depend on ChromaDB's default embedding model and L2 distance metric.)*

---

## Engineering Notes & Suggested Improvements

If you plan to extend `supportKB` toward a production RAG service, a few practical upgrades worth making next:

- **Idempotent document IDs:** `add_article` currently uses `datetime.now().timestamp()` for `doc_id`, so re-running `supportKB.py` appends duplicate articles to the persisted collection. Switch to deterministic IDs (e.g., SHA-256 hash of `title`) with `collection.upsert(...)`.
- **Explicit cosine distance space:** ChromaDB defaults to squared L2 distance (`l2`), where `1 - distance` can go negative if distance exceeds `1.0`. Pass `metadata={"hnsw:space": "cosine"}` when creating the collection so `1 - distance` maps cleanly to cosine similarity in `[0, 1]`.
- **Keep vector stores out of Git:** Add `support_kb/` and `.ipynb_checkpoints/` to `.gitignore` and regenerate local indexes via a seed script.
- **Hybrid retrieval & reranking:** For larger knowledge bases, combine BM25 lexical search with dense retrieval and add a cross-encoder reranker before passing context to an LLM.

---

## Reference Material

- [`Semantic_Search_Architecture.pdf`](./Semantic_Search_Architecture.pdf) — Architecture slides illustrating the end-to-end semantic search and embedding pipeline.

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](./LICENSE) file for details.
