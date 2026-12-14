# PolicyScout

**Ask questions about your own policy documents and get answers that cite their sources.**

Upload up to five policy documents (Word, PDF or plain text) and ask questions in a chat. PolicyScout finds the relevant sections with semantic search and has a language model answer from those sections only, tagging every fact with the source it came from. Questions the documents do not cover are refused before any model call.

**Live demo:** https://policyscout.streamlit.app/

## Features

- **Upload your own documents:** `.docx`, `.pdf` and `.txt`, up to 5 files of 2 MB each. Files are processed in memory and never stored.
- **Structure-aware chunking:** headings are detected from Word styles, PDF font sizes and weights, or text patterns (`A.`, `2.`, `1.0`, trailing colons), so each chunk knows where it sits, for example `B. Eligibility > Annual Leave`.
- **Grounded answers with citations:** every fact is tagged `[S1]`, `[S2]` and only the cited sources are shown.
- **Off-topic filter:** a calibrated similarity threshold answers "the uploaded documents don't cover this" without calling the model.
- **Follow-up questions:** short follow-ups like "what about part-time staff?" are searched together with the previous question.
- **Streaming answers, friendly errors and usage limits** suitable for a free public demo.

## How it works

```text
 Upload (.docx / .pdf / .txt)
          |
          v
 Extract blocks in reading order      headings, paragraphs and tables
          |
          v
 Clean                                drop contents pages, image captions,
          |                           document-control tables
          v
 Detect headings                      Word styles, PDF font size/weight, text patterns
          |
          v
 Hierarchical chunking                section paths, merge small sections,
          |                           split large ones with line overlap
          v
 Embed "document > section + text"   BAAI/bge-small-en-v1.5
          |
          v
 FAISS index (in memory, per session)

 Question --> embed with BGE query prefix --> top 5 --> score threshold
          --> no match: "not covered" (no model call)
          --> match: prompt with [S#]-tagged sources --> streamed answer --> cited sources
```

### Chunking

Most RAG demos cut text every N characters. Policy documents have clear headings, so PolicyScout builds a section tree instead:

1. **Sections with paths.** Each heading's ancestors form a path such as `C. How to Claim > Online Requests > 2. Travel`.
2. **Merge small sections.** Sibling or child sections under 300 characters are grouped up to about 900 characters, keeping their own sub-headings in the text, so short definitions do not become useless fragments.
3. **Split large sections** by paragraph, then line, then sentence, up to 1,400 characters, repeating the last lines of one piece at the start of the next.
4. **Context headers.** Each chunk is embedded as `document > section path` followed by its text, so even a short chunk carries its topic.

### Vector store

PolicyScout uses FAISS in-memory indexes per session since uploads are never stored. For a persistent multi-tenant deployment, the vector store layer (`src/vector_store.py`) can be swapped for ChromaDB, Qdrant or pgvector.

## Evaluation

Measured on a private set of four internal policy documents (not included in this repository) with 10 questions that have expected answers and key facts, plus 10 off-topic questions:

| Metric | Previous version | Current |
| --- | --- | --- |
| Chunks | 35 (many under 150 characters) | 17 (smallest 210 characters) |
| Answers citing their sources | 0/10 | 10/10 |
| Expected document cited | not measured | 10/10 |
| Off-topic questions refused | not measured | 10/10, with no model call |
| Key facts present (approximate word match) | 42/55 | 39 to 40/55 |

The similarity threshold (`MIN_SCORE = 0.58`) sits in the gap between the lowest relevant question (0.648) and the highest off-topic question (0.502).

## Technology

| Component | Technology |
| --- | --- |
| Language | Python 3.12+ |
| Interface | Streamlit |
| Document parsing | python-docx, pdfplumber |
| Embeddings | BAAI/bge-small-en-v1.5 (sentence-transformers) |
| Vector search | FAISS (`IndexFlatIP` on normalized vectors) |
| Language model | OpenRouter: `nvidia/nemotron-3-ultra-550b-a55b:free`, falling back to `google/gemma-4-31b-it:free` |
| Tests | pytest |

## Project structure

```text
app.py                    Streamlit app
src/
  config.py               all tunable settings
  document_loader.py      .docx / .txt to blocks
  pdf_loader.py           .pdf to blocks
  preprocessing.py        cleaning and noise removal
  headings.py             heading detection and levels
  chunking.py             hierarchical chunking
  embedding_generator.py  embeddings and token limit
  vector_store.py         FAISS build and search
  ingest.py               uploads to an in-memory knowledge base
  retrieval.py            threshold and follow-up search
  llm.py                  prompt, streaming, citations, errors
  session.py              usage limits and optional query log
  rag_pipeline.py         terminal chat over a local folder
evaluation/               evaluation and threshold calibration
tests/                    unit tests
```

## Run locally

```bash
git clone https://github.com/Arock32/PolicyScout.git
cd PolicyScout
python -m venv venv
venv\Scripts\activate          # Windows; use source venv/bin/activate on macOS/Linux
pip install -r requirements.txt
```

On Linux, `requirements.txt` installs the CPU-only PyTorch wheel for Python 3.12 (the deployment target) to avoid several GB of CUDA libraries. On Linux with another Python version, install `torch` yourself first.

Create a `.env` file from `.env.example` with your [OpenRouter](https://openrouter.ai) API key:

```env
OPENROUTER_API_KEY=your_openrouter_api_key
```

Start the app and upload your documents in the sidebar:

```bash
streamlit run app.py
```

Or chat in the terminal with every document in a folder:

```bash
python -m src.rag_pipeline path/to/folder
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

Tests use invented documents only. Tests marked `slow` load the embedding model; skip them with `pytest -m "not slow"`.

## Evaluation scripts

Put your documents in `data/` and your questions in `evaluation/evaluation_questions.json` (a `questions` array with `id`, `question`, `expected_answer`, `expected_sources` and `key_facts`). Neither is included in the repository.

```bash
python evaluation/calibrate_threshold.py                 # find MIN_SCORE for your documents
python evaluation/evaluate.py --model <openrouter-model> --out evaluation/results_x.json
python evaluation/evaluate.py --rescore evaluation/results_x.json   # recompute metrics, no API calls
```

Free OpenRouter models have a daily request limit, so a full run of 10 questions per model adds up quickly.

## Privacy and limits

- Uploaded files stay in memory for the session and are never written to disk.
- Questions are not logged unless `POLICYSCOUT_LOG_QUERIES=1` is set.
- Each session can ask 15 questions, and the app caps model calls per day across all visitors.
- Uploads are capped to protect a small shared server: PDFs up to 150 pages, Word files up to 20 MB once unpacked, and 500 sections in total. Larger sets are rejected with a clear message before any embedding.

## License

No license has been specified yet.
