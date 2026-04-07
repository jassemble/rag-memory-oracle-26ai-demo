# rag-memory-oracle-26ai-demo

> **The core problem this demo solves:** LLMs are stateless. Every conversation starts from zero — the agent forgets your name, your context, everything. This demo shows how Oracle AI Database 26ai fixes that by persisting both vector embeddings and conversation history in a single database.

---

## The Problem

Modern LLMs have no memory between sessions. When a user tells an AI agent their name, their role, or shares context like "I'm in Tokyo this week" — that information vanishes the moment the process ends.

Two things are lost on restart:
1. **Knowledge** — the documents and facts you fed the model (vectors)
2. **Conversation history** — what was said in previous sessions

Most solutions store these separately: a vector database for knowledge, a relational database for history. Oracle AI Database 26ai stores both in one place.

---

## What This Demo Shows

Four working examples — in **Python** and **JavaScript** — demonstrating the same session simulation:

**Session 1**: User introduces themselves and shares context ("I'm visiting Tokyo")  
**Session 2**: A fresh process starts

| Without Oracle | With Oracle 26ai |
|---|---|
| Agent forgets everything | Agent remembers everything |
| History lived in RAM — gone on restart | History saved in Oracle — restored on next call |
| Vectors re-computed each run | Vectors persist — no re-embedding needed |

---

## Oracle AI Database 26ai — Key Components

### `VECTOR` Column Type
A native SQL column type that stores high-dimensional float arrays (embeddings). No separate vector database needed.

```sql
CREATE TABLE poc_rag (
  id        NUMBER PRIMARY KEY,
  chunk     VARCHAR2(4000),
  embedding VECTOR(1536, FLOAT32)   -- 1536-dimensional embedding
);
```

### `VECTOR_DISTANCE()` Function
Runs semantic similarity search directly in SQL. Oracle handles the math — cosine distance, dot product, Euclidean — no application-layer search loop.

```sql
SELECT chunk, VECTOR_DISTANCE(embedding, :query_vec, COSINE) AS distance
FROM poc_rag
ORDER BY distance
FETCH FIRST 3 ROWS ONLY;
```

### Conversation History Table
A plain relational table alongside the vectors. One connection, one database, both concerns solved.

```sql
CREATE TABLE poc_chat_history (
  id         NUMBER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  session_id VARCHAR2(64),
  role       VARCHAR2(16),     -- 'human' or 'assistant'
  content    CLOB,
  created_at TIMESTAMP DEFAULT SYSTIMESTAMP
);
```

### Oracle Thin Mode (`oracledb` / `node-oracledb`)
No Oracle Client installation required. Connects directly to Oracle 26ai from Python or Node.js.

---

## RAG vs. No RAG — What Changes

Both notebooks/scripts use the same LLM and the same conversation pattern. The difference is where state lives:

| | Without Oracle (01) | With Oracle 26ai (02) |
|---|---|---|
| Vectors | In-memory (lost on exit) | `VECTOR` column (persistent) |
| Conversation history | Python list / JS array (lost on exit) | `poc_chat_history` table (persistent) |
| Session 2 outcome | Agent knows nothing | Agent recalls full context |
| Re-embedding on restart | Required | Not needed |

---

## Project Structure

```
.
├── python/
│   ├── 01_rag_without_oracle.ipynb   # Pure LLM + in-memory history
│   └── 02_rag_with_oracle_26ai.ipynb # Oracle VECTOR + persistent history
├── javascript/
│   ├── 01_rag_without_oracle.mjs     # Pure LLM + in-memory history
│   └── 02_rag_with_oracle_26ai.mjs   # Oracle VECTOR + persistent history
├── docker-compose.yml                # Oracle AI Database 26ai (free)
└── .env.example
```

---

## Prerequisites

- **OpenRouter API key** (free) — [openrouter.ai](https://openrouter.ai)
- **Docker** — required for Oracle examples (02)
- **Python 3.10+** — for Python examples
- **Node.js 18+** — for JavaScript examples

---

## Quick Start

### 1. Configure environment

```bash
cp .env.example .env
# Add your OPENROUTER_API_KEY
```

### 2. Start Oracle (for examples 02)

```bash
docker compose up -d
# First boot takes ~3 minutes
# Check: docker compose logs -f oracle
```

### 3. Run

**Python**
```bash
cd python
pip install -r requirements.txt

# Without Oracle — session 2 forgets everything
python3 -m jupyter notebook 01_rag_without_oracle.ipynb

# With Oracle — session 2 remembers everything
python3 -m jupyter notebook 02_rag_with_oracle_26ai.ipynb
```

**JavaScript**
```bash
cd javascript
npm install

# Without Oracle — session 2 forgets everything
node 01_rag_without_oracle.mjs

# With Oracle — session 2 remembers everything
node 02_rag_with_oracle_26ai.mjs
```

---

## Stack

| Component | Tool |
|---|---|
| LLM | `qwen/qwen3.6-plus:free` via OpenRouter |
| Embeddings | `openai/text-embedding-3-small` via OpenRouter |
| Vector store (01) | In-memory (JS array / Python list) |
| Vector store (02) | Oracle AI Database 26ai — `VECTOR` column |
| Python ORM | LangChain + `langchain-oracledb` |
| JS DB client | `node-oracledb` (thin mode) |
| Oracle runtime | Docker — `container-registry.oracle.com/database/free:latest` |
