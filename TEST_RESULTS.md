# QuillQuery — Test Results

Validation performed on the RAG question-answering pipeline. All results below are actual observed outputs; nothing is claimed that was not executed.

## 1. Ingestion test matrix — PASS

| Fixture | Expected | Result |
|---|---|---|
| Valid PDF (2 pages) | `ok` | PASS — 2/2 pages extracted |
| Valid TXT | `ok` | PASS |
| Partially readable PDF (text on pages 1,3 of 4) | `ok` + skips | PASS — skipped pages 2,4 reported |
| Scanned/image-only PDF | `no_text` | PASS — reported, not indexed |
| Empty PDF (0 pages) | `empty` | PASS |
| Empty TXT | `empty` | PASS |
| Corrupt PDF | `error` | PASS — error captured, not raised |
| Invalid UTF-8 TXT | `ok` | PASS — lossy decode fallback |
| Unsupported extension (.csv) | `unsupported` | PASS |
| `sample.pdf` (48-page scan) | `no_text` | PASS — correctly excluded from index |

Temp-file cleanup verified: `temp_documents/` is empty after every upload batch (success and failure paths).

## 2. Retrieval → context evaluation — 8/8 PASS

Evaluated against `documents/B.Tech_.CSE-IBMAI-ML.pdf` (73/82 pages extracted, 9 image-only pages skipped, 193 chunks). For every answerable question, the supporting evidence was confirmed present in the final context sent to the LLM (retrieval ranks #1–#4).

| Question | Evidence location | Result |
|---|---|---|
| How many subjects are there in 6th semester? | p7 (Semester VI table) | PASS |
| List the subjects of 6th semester | p7 | PASS |
| Subjects in 3rd semester | p6/p46 | PASS |
| Subjects in 5th semester | p7 | PASS |
| What is BCO 133A? | p7 | PASS |
| Minor Project course code | p7 | PASS |
| What is PSO3? | p4 | PASS |
| Industrial Project details | p8 | PASS |

Key repair verified: numeral-aware query expansion lets "6th semester" retrieve the document's "Semester VI" table, which previously produced zero retrieval signal and a false abstention.

## 3. Live LLM answer — verified (1 question)

| Question | Expected | Actual | Correct | Citation |
|---|---|---|---|---|
| How many subjects are there in 6th semester? | 7 | "There are **7 subjects** listed for the 6th semester." | YES | `B.Tech_.CSE-IBMAI-ML.pdf, Page: 7` — correct |

Before the repair, the same question returned "The provided documents do not contain this information."

## 4. Streamlit UI — PASS

- All three tabs (Ask Documents, Quiz Studio, Analytics) render without errors (Streamlit AppTest).
- Extraction report shows per-file status markers correctly.
- Retrieval diagnostics expander renders query variants, context size, and ranked chunks.
- Analytics displays existing quiz history read-only; database untouched during testing.

## 5. Sample documents — PASS

`sample_documents/machine_learning_notes.pdf` (3-page readable PDF) and `sample_notes.txt` (identical text) both ingest successfully. Hybrid retrieval returns the correct pages for "What is backpropagation?" and "How is model performance measured?".

## 6. Not fully verified — honest limitations

- **Live LLM answers for 9 additional questions**: blocked by Groq free-tier daily token limit (TPD 200k) during testing. Retrieval and context stages passed for all of them; only final generation was unverified. Abstention behavior on unanswerable questions is implemented via prompt enforcement but was not exercised live.
- **MCQ generation end-to-end**: retrieval stage verified (relevant chunks retrieved); live generation blocked by the same quota. Quiz scoring/analytics code paths are unchanged from the previously working version.
- **Mocked vs live**: all retrieval/ingestion/UI results above are real executions. No LLM responses were mocked in reported results.

## 7. Environment

- Python 3.13, Streamlit 1.66, PyMuPDF, LangChain, sentence-transformers (all-MiniLM-L6-v2), faiss-cpu, rank-bm25, Groq API.
- ₹0 budget preserved: no paid services; embeddings run locally; only Groq free tier is used.
