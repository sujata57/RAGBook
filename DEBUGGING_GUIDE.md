# RAGBook v2.3 — Debugging & Logging Guide

## Where your logs live

```
D:\RAGbook\logs\
    ragbook.log        ← EVERYTHING — every event from start to finish
    queries.log        ← only queries — input, output, latency, chunk scores
    errors.log         ← only errors and exceptions
    performance.log    ← timing per pipeline stage
```

Open these files in Notepad++ or VS Code. They are plain text.
You do NOT need to download anything — these are already being written by your code.

---

## How to read queries.log (most useful file)

Every time a user asks a question, two lines are written:

```
QUERY_IN  | session=data_science | 'what is linear regression'
QUERY_OUT | latency=76250ms | hops=1 | chunks=3 | scores=[1.044, 0.912, 0.889] | answer_len=914
```

**What to check:**

| What you see | What it means | How to fix |
|---|---|---|
| scores=[0.3, 0.2, 0.1] | Retrieval found wrong/weak chunks | Query too vague, or topic not in document |
| scores=[1.0, 0.9, 0.8] | Good retrieval | Nothing to fix |
| latency=90000ms | Slow — model swapping to disk | Close other apps, free RAM |
| chunks=0 | Nothing retrieved at all | Session has no ingested docs |
| answer_len=50 | Very short answer | LLM said "not in document" — check if content was ingested |
| REWRITE line appears | Query was rewritten | Check if rewrite changed the meaning badly |

---

## How to read ragbook.log (full detail)

```
2026-03-06 12:14:01 | INFO     | INGEST START | sample.pdf | session=test7 | strategy=recursive
2026-03-06 12:14:05 | INFO     | Embedding 5 chunks | model=nomic-embed-text | workers=3
2026-03-06 12:14:07 | INFO     | Embedding done: 5 chunks in 2s
2026-03-06 12:14:07 | INFO     | [OK] sample.pdf | 5 chunks | ~312 tokens | 0 dupes | 6s
```

**If ingestion fails, look for:**
```
ERROR    | PDF extraction failed: ...       ← corrupted PDF or wrong file
ERROR    | Embedding error: ...             ← Ollama not running
ERROR    | DOCX extraction failed: ...      ← python-docx not installed
WARNING  | No text extracted from file.pdf  ← scanned PDF with no selectable text
```

**Fix steps:**
1. Is Ollama running? Open terminal → `ollama serve`
2. Is the model pulled? → `ollama list` — check nomic-embed-text and llama3.2:3b are there
3. python-docx missing? → `pip install python-docx python-pptx`
4. Scanned PDF? → Text extraction won't work — need OCR (out of scope for now)

---

## How to read errors.log (quick error check)

This file only has errors. If something broke, open this first.

```
ERROR | LLM call failed: Connection refused
```
→ Ollama is not running. Run: `ollama serve` in terminal.

```
ERROR | Embedding error: model not found
```
→ Model not pulled. Run: `ollama pull nomic-embed-text`

```
ERROR | DOCX extraction failed: No module named 'docx'
```
→ Run: `pip install python-docx`

```
ERROR | PDF extraction failed: cannot identify image file
```
→ File is corrupted or not a real PDF.

---

## How to read performance.log

```
STAGE=query_rewrite            | 52ms
STAGE=llm_generate             | 74891ms
```

If llm_generate is above 60,000ms → model is swapping to disk (RAM issue).
If query_rewrite is above 5,000ms → rewriter is slow (normal for small model).

---

## The Debug expander in the UI

After every answer, there is a small "Debug — retrieval details" expander.
Click it to see:
- How long the query took (latency in ms)
- How many chunks were used
- Which source files and pages were retrieved
- The last 8 lines of queries.log right inside the app

This is the fastest way to debug without opening files manually.

---

## Step-by-step: answer is wrong, what to do

**Step 1 — Open queries.log, find the query**
```
QUERY_OUT | scores=[0.3, 0.2, 0.1]
```
If scores are below 0.5, retrieval found the wrong chunks.
The content may not be ingested, or the query wording doesn't match the document.

**Step 2 — Check what was actually ingested**
In the app, DOCUMENTS tab — it shows the total chunk count.
If it says 0, nothing is ingested. Go ingest first.

**Step 3 — Check if the topic exists in the document**
Open the original PDF/DOCX. Search for the keyword manually.
If it's not there, the system is correct to say "not in document."

**Step 4 — Try a more specific query**
Instead of "explain IDE" try "what is an Integrated Development Environment used for in Python"
More specific = better BM25 keyword match = better retrieval.

**Step 5 — If answer has hallucination (LLM making things up)**
Open errors.log — check if there are any LLM errors.
Then check queries.log — if chunk scores are low, retrieval got the wrong content
and the LLM is filling gaps with guesses.
Fix: increase chunk size in ingestion.py (CHUNK_SIZE = 500 is already set in v2.3).

---

## Common problems and fixes

| Problem | Log file to open | What to look for | Fix |
|---|---|---|---|
| App crashes on startup | errors.log | ImportError or ModuleNotFound | pip install the missing package |
| Ingestion hangs forever | ragbook.log | Last line before hang | Usually Ollama not running |
| Answers are wrong | queries.log | Low chunk scores | Better query, or re-ingest with more overlap |
| Answer says "not in document" for something that IS there | queries.log | scores=[...] check values | Chunk size too small — increase CHUNK_SIZE |
| Slow queries | performance.log | llm_generate time | Free RAM, close Chrome/other apps |
| DOCX not working | errors.log | No module named docx | pip install python-docx |
| PPTX not working | errors.log | No module named pptx | pip install python-pptx |
| History disappears | ragbook.log | compress_history | Already fixed in v2.3 — keeps last 8 messages |

---

## Quick daily check routine (before showing mentor)

1. Open `errors.log` — if it is empty, no crashes happened. Good.
2. Open `queries.log` — check last few queries. Scores above 0.7 = good retrieval.
3. Open `performance.log` — check llm_generate time. Under 30,000ms = model loaded in RAM properly.
4. In the app, click the Debug expander on any answer to verify sources are correct.

---

*RAGBook v2.3 — logs written automatically to D:\RAGbook\logs\ — no download needed*
