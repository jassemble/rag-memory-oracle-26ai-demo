/**
 * LLM Without Memory — Conversational Session Demo
 *
 * Demonstrates the core problem: LLMs are stateless.
 *   - Session 1: User introduces themselves → agent recalls within the session
 *                (history kept in a plain JS array in RAM)
 *   - Session 2: Process restarts → array is gone → agent has forgotten everything
 *
 * No vector store, no embeddings — just the LLM and an in-process history array.
 *
 * Run: node 01_rag_without_oracle.mjs
 */

process.removeAllListeners("warning"); // suppress noisy dep warnings (e.g. punycode)

import OpenAI from "openai";
import { config } from "dotenv";
import { resolve, dirname } from "path";
import { fileURLToPath } from "url";

const __dirname = dirname(fileURLToPath(import.meta.url));
config({ path: resolve(__dirname, "../.env") });

if (!process.env.OPENROUTER_API_KEY) {
  throw new Error("OPENROUTER_API_KEY not set — copy .env.example to .env");
}

const client = new OpenAI({
  apiKey: process.env.OPENROUTER_API_KEY,
  baseURL: "https://openrouter.ai/api/v1",
  defaultHeaders: {
    "HTTP-Referer": "https://github.com/rag-db-23ai",
    "X-Title": "RAG Oracle 26ai POC",
  },
});

const LLM_MODEL = "qwen/qwen3.6-plus:free";

// Retry with exponential backoff — free models on OpenRouter can be rate-limited
async function withRetry(fn, { maxAttempts = 5, baseDelayMs = 2000 } = {}) {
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

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// Pure conversational LLM call.
// history = [{ role: "user"|"assistant", content: string }, ...]
async function chat(question, history = []) {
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
  return response.choices?.[0]?.message?.content ?? "(no response)";
}

// ─────────────────────────────────────────────────────────────────────────────
// Main
// ─────────────────────────────────────────────────────────────────────────────

async function main() {
  console.log("=".repeat(60));
  console.log("LLM Without Memory — Session Demo (OpenRouter)");
  console.log("=".repeat(60));
  console.log(`  LLM:    ${LLM_MODEL}`);
  console.log(`  Memory: in-process JS array (lost on exit)`);

  const qName     = "Do you remember my name and where I work?";
  const qLocation = "And where am I this week?";

  // ── Session 1 ──────────────────────────────────────────────────────────────
  console.log("\n" + "─".repeat(60));
  console.log("SESSION 1 — Conversation with in-memory history");
  console.log("─".repeat(60));

  const history = [];
  const s1turns = [
    "Hi, my name is Jaspreet Singh. I work as a Technical Lead at GeekyAnts.",
    "I'm also visiting Tokyo for a tech conference this week.",
    qName,
    qLocation,
  ];

  for (const q of s1turns) {
    console.log(`\n  Q: ${q}`);
    process.stdout.write("  [thinking...] ");
    await sleep(3000);
    const a = await chat(q, history);
    history.push({ role: "user", content: q }, { role: "assistant", content: a });
    process.stdout.write(`\r  A: ${a}\n`);
  }
  console.log("\n  → Agent recalls everything — history lives in a JS array in RAM ✓");

  // ── Session 2 ──────────────────────────────────────────────────────────────
  console.log("\n" + "─".repeat(60));
  console.log("SESSION 2 — Process restarted: history array is gone");
  console.log("─".repeat(60));

  for (const q of [qName, qLocation]) {
    console.log(`\n  Q: ${q}`);
    process.stdout.write("  [thinking...] ");
    await sleep(3000);
    const a = await chat(q, []); // empty array — simulates a fresh process
    process.stdout.write(`\r  A: ${a}\n`);
  }
  console.log("\n  → Agent remembers nothing — the JS array only lived in RAM ✗");
  console.log("  → See 02_rag_with_oracle_26ai.mjs to fix this with Oracle.");
}

main().catch(console.error);
