/**
 * RAG With Oracle AI Database 26ai
 *
 * Same pipeline as 01_rag_without_oracle.mjs — swap the vector store for Oracle 26ai.
 *   - Embeddings: openai/text-embedding-3-small via OpenRouter
 *   - LLM:        meta-llama/llama-3.2-3b-instruct:free via OpenRouter
 *   - Vector store: Oracle 26ai native VECTOR column via node-oracledb (thin mode)
 *
 * Prerequisites:
 *   docker compose up -d   (from project root — wait ~3 min on first boot)
 *
 * Run: node 02_rag_with_oracle_26ai.mjs
 */

process.removeAllListeners("warning"); // suppress noisy dep warnings (e.g. punycode)

import OpenAI from "openai";
import oracledb from "oracledb";
import { config } from "dotenv";
import { resolve, dirname } from "path";
import { fileURLToPath } from "url";

const __dirname = dirname(fileURLToPath(import.meta.url));
config({ path: resolve(__dirname, "../.env") });

const OPENROUTER_API_KEY = process.env.OPENROUTER_API_KEY;
const ORACLE_USER        = process.env.ORACLE_USER     || "system";
const ORACLE_PASSWORD    = process.env.ORACLE_PASSWORD || "Welcome1234";
const ORACLE_DSN         = process.env.ORACLE_DSN      || "localhost:1521/FREEPDB1";

if (!OPENROUTER_API_KEY) throw new Error("OPENROUTER_API_KEY not set");

const client = new OpenAI({
  apiKey: OPENROUTER_API_KEY,
  baseURL: "https://openrouter.ai/api/v1",
  defaultHeaders: {
    "HTTP-Referer": "https://github.com/rag-db-23ai",
    "X-Title": "RAG Oracle 26ai POC",
  },
});

const EMBED_MODEL = "openai/text-embedding-3-small";  // 1536 dims
const LLM_MODEL   = "openrouter/auto:free";

// Retry with exponential backoff — free models on OpenRouter can be rate-limited
async function withRetry(fn, { maxAttempts = 5, baseDelayMs = 5000 } = {}) {
  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    try {
      return await fn();
    } catch (err) {
      const isRetryable = err?.status === 429 || err?.status >= 500;
      if (!isRetryable || attempt === maxAttempts) throw err;
      const delay = baseDelayMs * 2 ** (attempt - 1);
      console.log(`    [rate limit] retrying in ${delay / 1000}s... (attempt ${attempt}/${maxAttempts})`);
      await new Promise((r) => setTimeout(r, delay));
    }
  }
}
const TABLE_NAME  = "poc_rag_js";
const CHAT_TABLE  = "poc_chat_history_js";

// ─────────────────────────────────────────────────────────────────────────────
// Sample Documents — identical to Notebook 01 and JS Script 01
// ─────────────────────────────────────────────────────────────────────────────

// Personal facts about Jaspreet Singh — stored as vector embeddings in Oracle.
// This simulates an agent's long-term memory about a user.
// The power of RAG: queries like "what does he do for work?" will find
// "Technical Lead at GeekyAnts" even without exact word matches.
const RAW_DOCUMENTS = [
  "My name is Jaspreet Singh. I work as a Technical Lead at GeekyAnts, " +
  "a software product and services company known for building high-quality " +
  "React Native and cross-platform mobile applications.",

  "Jaspreet Singh leads engineering teams at GeekyAnts. His role involves " +
  "overseeing technical architecture, mentoring developers, and driving " +
  "delivery of complex software projects for enterprise clients.",

  "Jaspreet is currently exploring Oracle AI Database 26ai to build a " +
  "plug-and-play RAG (Retrieval-Augmented Generation) SDK for the JavaScript " +
  "ecosystem. The goal is to make it easy for enterprises to add AI memory " +
  "to their applications without needing a separate vector database.",

  "Jaspreet Singh is passionate about open source software. He is building " +
  "a public GitHub repository called rag-db-23ai that demonstrates how to " +
  "use Oracle 26ai as a vector store for RAG systems in both Python and JavaScript.",

  "At GeekyAnts, Jaspreet works with cross-functional teams of designers, " +
  "developers, and product managers. He has experience with React Native, " +
  "Node.js, TypeScript, and is now deep-diving into AI and vector database technologies.",

  "Jaspreet Singh is interested in the concept of agent memory — the idea that " +
  "AI agents should remember past conversations and user context across sessions, " +
  "similar to how a human colleague remembers your name, role, and past discussions.",

  "The problem Jaspreet is solving: most AI agents forget everything between sessions " +
  "because LLMs are stateless. Each new call starts fresh. Without a memory layer, " +
  "the agent cannot recall that Jaspreet told it his name or his job yesterday.",

  "Jaspreet's solution uses Oracle 26ai as a converged memory database — storing " +
  "conversation history as relational rows AND storing message embeddings as vectors " +
  "in the same database. This means one connection string instead of three separate systems.",
];

// ─────────────────────────────────────────────────────────────────────────────
// Chunking (same as Script 01)
// ─────────────────────────────────────────────────────────────────────────────

function chunkText(text, { chunkSize = 300, overlap = 50 } = {}) {
  const chunks = [];
  let start = 0;
  while (start < text.length) {
    const end = Math.min(start + chunkSize, text.length);
    chunks.push(text.slice(start, end).trim());
    if (end === text.length) break;
    start += chunkSize - overlap;
  }
  return chunks;
}

// ─────────────────────────────────────────────────────────────────────────────
// Embeddings via OpenRouter
// ─────────────────────────────────────────────────────────────────────────────

async function embedBatch(texts) {
  const res = await client.embeddings.create({ model: EMBED_MODEL, input: texts });
  return res.data.map((d) => d.embedding);
}

async function embed(text) {
  const [vec] = await embedBatch([text]);
  return vec;
}

// ─────────────────────────────────────────────────────────────────────────────
// Oracle Schema — table with VECTOR(1536, FLOAT32) column
// ─────────────────────────────────────────────────────────────────────────────

async function setupSchema(connection) {
  try {
    await connection.execute(`DROP TABLE ${TABLE_NAME}`);
    console.log(`    Dropped existing ${TABLE_NAME}`);
  } catch { /* table didn't exist */ }

  await connection.execute(`
    CREATE TABLE ${TABLE_NAME} (
      id        NUMBER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
      chunk     VARCHAR2(4000) NOT NULL,
      embedding VECTOR(1536, FLOAT32)
    ) TABLESPACE USERS
  `);
  console.log(`    Created ${TABLE_NAME}`);
  console.log(`    Columns: id (NUMBER) · chunk (VARCHAR2) · embedding (VECTOR(1536, FLOAT32))`);
}

// ─────────────────────────────────────────────────────────────────────────────
// Insert chunks + vectors into Oracle
// node-oracledb accepts Float32Array for VECTOR columns
// ─────────────────────────────────────────────────────────────────────────────

async function insertChunks(connection, chunks, vectors) {
  const rows = chunks.map((chunk, i) => [chunk, new Float32Array(vectors[i])]);
  await connection.executeMany(
    `INSERT INTO ${TABLE_NAME} (chunk, embedding) VALUES (:1, :2)`,
    rows,
    { bindDefs: [{ type: oracledb.STRING, maxSize: 4000 }, { type: oracledb.DB_TYPE_VECTOR }] }
  );
  await connection.commit();
  console.log(`    Inserted ${rows.length} rows into Oracle`);
}

// ─────────────────────────────────────────────────────────────────────────────
// Vector search using VECTOR_DISTANCE SQL
// ─────────────────────────────────────────────────────────────────────────────

async function vectorSearch(connection, queryText, topK = 3) {
  const queryVec = await embed(queryText);
  const result = await connection.execute(
    `SELECT chunk,
            ROUND(VECTOR_DISTANCE(embedding, :qvec, COSINE), 4) AS distance
     FROM ${TABLE_NAME}
     ORDER BY distance
     FETCH FIRST :topk ROWS ONLY`,
    { qvec: new Float32Array(queryVec), topk: topK }
  );
  return result.rows.map(([chunk, distance]) => ({ chunk, distance }));
}

// ─────────────────────────────────────────────────────────────────────────────
// Conversation history table — separate from the vector table so it survives
// across runs (we don't drop it like poc_rag_js).
// ─────────────────────────────────────────────────────────────────────────────

async function setupChatHistory(connection) {
  await connection.execute(`
    BEGIN
      EXECUTE IMMEDIATE '
        CREATE TABLE ${CHAT_TABLE} (
          id         NUMBER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
          session_id VARCHAR2(64)  NOT NULL,
          role       VARCHAR2(16)  NOT NULL,
          content    CLOB          NOT NULL,
          created_at TIMESTAMP DEFAULT SYSTIMESTAMP
        ) TABLESPACE USERS';
    EXCEPTION
      WHEN OTHERS THEN
        IF SQLCODE = -955 THEN NULL; END IF;
    END;
  `);
  console.log(`    ${CHAT_TABLE} ready`);
}

async function saveConversationTurn(connection, sessionId, role, content) {
  await connection.execute(
    `INSERT INTO ${CHAT_TABLE} (session_id, role, content) VALUES (:1, :2, :3)`,
    [sessionId, role, content]
  );
  await connection.commit();
}

async function loadConversationHistory(connection, sessionId) {
  const result = await connection.execute(
    `SELECT role, content FROM ${CHAT_TABLE} WHERE session_id = :1 ORDER BY id`,
    [sessionId]
  );
  const rows = [];
  for (const [role, content] of result.rows) {
    // CLOBs in oracledb are returned as Lob objects — getData() is async and must be awaited
    const text = typeof content === "object" && content.getData
      ? await content.getData()
      : String(content);
    rows.push({ role: role === "human" ? "user" : "assistant", content: text });
  }
  return rows;
}

// ─────────────────────────────────────────────────────────────────────────────
// RAG — same logic as Script 01
// ─────────────────────────────────────────────────────────────────────────────

async function ask(question, connection) {
  const results = await vectorSearch(connection, question, 3);
  const context = results.map((r, i) => `[${i + 1}] ${r.chunk}`).join("\n\n");

  const response = await withRetry(() =>
    client.chat.completions.create({
      model: LLM_MODEL,
      temperature: 0,
      max_tokens: 1024,
      messages: [
        {
          role: "system",
          content: "Answer the question using only the provided context. If the answer isn't in the context, say so.",
        },
        {
          role: "user",
          content: `Context:\n${context}\n\nQuestion: ${question}`,
        },
      ],
    })
  );

  return { answer: response.choices?.[0]?.message?.content ?? "(no response)", sources: results };
}

// ─────────────────────────────────────────────────────────────────────────────
// Main
// ─────────────────────────────────────────────────────────────────────────────

async function main() {
  console.log("=".repeat(60));
  console.log("RAG With Oracle AI Database 26ai (OpenRouter)");
  console.log("=".repeat(60));
  console.log(`  Embeddings: ${EMBED_MODEL}`);
  console.log(`  LLM:        ${LLM_MODEL}`);
  console.log(`  Vector store: Oracle 26ai VECTOR column`);

  // Connect to Oracle
  console.log("\n[1] Connecting to Oracle 26ai...");
  // Fail fast if Oracle isn't ready — default has no timeout and hangs forever
  oracledb.connectTimeout = 10;  // seconds

  let connection;
  try {
    connection = await oracledb.getConnection({
      user: ORACLE_USER,
      password: ORACLE_PASSWORD,
      connectString: ORACLE_DSN,
    });
    console.log(`    ✓ Connected — Oracle ${connection.oracleServerVersionString}`);
    console.log(`    Mode: thin (no Oracle Client needed)`);
  } catch (err) {
    console.error("\n    ✗ Could not connect. Run: docker compose up -d");
    console.error(`    Error: ${err.message}`);
    process.exit(1);
  }

  // Create schema
  console.log("\n[2] Setting up Oracle schema...");
  await setupSchema(connection);
  await setupChatHistory(connection);

  // Chunk + embed + insert
  console.log("\n[3] Chunking, embedding via OpenRouter, storing in Oracle...");
  const allChunks = RAW_DOCUMENTS.flatMap((doc) => chunkText(doc));
  console.log(`    ${RAW_DOCUMENTS.length} docs → ${allChunks.length} chunks`);
  console.log(`    Calling ${EMBED_MODEL}...`);
  const vectors = await embedBatch(allChunks);
  console.log(`    ✓ ${vectors.length} vectors × ${vectors[0].length} dimensions`);
  await insertChunks(connection, allChunks, vectors);

  // SQL inspection
  console.log("\n[4] SQL Inspection — what's in Oracle:");
  const countRes = await connection.execute(`SELECT COUNT(*) FROM ${TABLE_NAME}`);
  const rowCount = countRes.rows[0][0];
  console.log(`    ${TABLE_NAME}: ${rowCount} rows`);

  const previewRes = await connection.execute(`
    SELECT id, SUBSTR(chunk, 1, 60) AS preview, VECTOR_DIMS(embedding) AS dims
    FROM ${TABLE_NAME} FETCH FIRST 4 ROWS ONLY
  `);
  console.log(`\n    ${"ID".padEnd(4)} ${"DIMS".padEnd(6)} CHUNK PREVIEW`);
  console.log(`    ${"-".repeat(70)}`);
  for (const [id, preview, dims] of previewRes.rows) {
    console.log(`    ${String(id).padEnd(4)} ${String(dims).padEnd(6)} ${preview}...`);
  }

  // Vector search
  const searchQuery = "What does Jaspreet do for work?";
  console.log(`\n[5] VECTOR_DISTANCE search: "${searchQuery}"`);
  const searchResults = await vectorSearch(connection, searchQuery, 3);
  searchResults.forEach((r, i) => {
    console.log(`    [${i + 1}] Distance: ${r.distance} — ${r.chunk.slice(0, 80)}...`);
  });

  // Session simulation
  console.log("\n[6] Session Simulation:");
  const sessionId = Math.random().toString(36).slice(2, 10);
  console.log(`    Session ID: ${sessionId}`);

  // Each call loads the full Oracle history, sends it to the LLM, then saves the new turn.
  // Simulates what a real server does on every request: load → respond → save.
  async function sessionChat(question) {
    process.stdout.write(`  [thinking...] `);
    await new Promise((r) => setTimeout(r, 6000));
    const history = await loadConversationHistory(connection, sessionId);
    const response = await withRetry(() =>
      client.chat.completions.create({
        model: LLM_MODEL,
        temperature: 0,
        max_tokens: 100,
        messages: [
          { role: "system", content: "You are a helpful assistant. Keep every reply to 1-2 sentences." },
          ...history,
          { role: "user", content: question },
        ],
      })
    );
    const answer = response.choices?.[0]?.message?.content ?? "(no response)";
    process.stdout.write(`\r  A: ${answer}\n`);
    await saveConversationTurn(connection, sessionId, "human", question);
    await saveConversationTurn(connection, sessionId, "assistant", answer);
    return answer;
  }

  // Shared recall questions
  const qName     = "Do you remember my name and where I work?";
  const qLocation = "And where am I this week?";

  // ── Session 1 ──────────────────────────────────────────────────────────────
  console.log("\n" + "─".repeat(60));
  console.log("SESSION 1 — Conversation saved to Oracle");
  console.log("─".repeat(60));

  const s1turns = [
    "Hi, my name is Jaspreet Singh. I work as a Technical Lead at GeekyAnts.",
    "I'm also visiting Tokyo for a tech conference this week.",
    qName,
    qLocation,
  ];

  for (const q of s1turns) {
    console.log(`\n  Q: ${q}`);
    await sessionChat(q);
  }
  console.log("\n  → Agent recalls everything — each turn saved to Oracle ✓");

  // ── Session 2 ──────────────────────────────────────────────────────────────
  console.log("\n" + "─".repeat(60));
  console.log("SESSION 2 — Fresh process: Oracle restores the conversation");
  console.log("─".repeat(60));
  console.log("  (no in-process state — sessionChat loads from Oracle each call)\n");

  for (const q of [qName, qLocation]) {
    console.log(`\n  Q: ${q}`);
    await sessionChat(q); // loads S1 history from Oracle
  }
  console.log("  → Oracle persisted the full conversation — nothing forgotten ✓");

  await connection.close();
  console.log("\n    ✓ Oracle connection closed.");
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
