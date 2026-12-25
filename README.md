
# 📚 QuillQuery
### Every document has an answer.

**Repository:** https://github.com/Sidm23/QuillQuery

QuillQuery is an AI-powered document question-answering application built on Retrieval-Augmented Generation (RAG). Users upload PDF and TXT documents, ask natural-language questions, and receive answers grounded in the uploaded content with source and page citations. The application also includes an MCQ quiz generator and learning analytics built on the same retrieval pipeline.

---

## 🚀 Features

### 1. Document Question Answering (core)
- Upload PDF and TXT documents through the Streamlit sidebar.
- Extract text with PyMuPDF, including table-aware rendering of PDF tables.
- Per-file processing report: fully processed, partially processed (with skipped pages), scanned/image-only, empty, and failed files are clearly distinguished.
- Chunk documents and generate local Sentence-Transformer embeddings.
- Retrieve relevant chunks with hybrid semantic (FAISS) + keyword (BM25) search and reciprocal-rank fusion.
- Numeral-aware query expansion (e.g. "6th semester" also searches "Semester VI").
- Ask questions in natural language and get answers grounded in the documents.
- Answers include source filename and page citations.
- The app abstains when the documents do not contain the answer.
- Optional collapsed "Retrieval diagnostics" panel shows query variants and ranked chunks per answer.

### 2. AI-Powered Quiz Generator
- Generate multiple-choice questions from uploaded documents.
- Choose between 5 and 10 questions.
- Attempt interactive quizzes.
- Get automatic scoring.
- View correct answers and explanations.

### 3. Learning Analytics
- Track quiz attempts using SQLite.
- Calculate average quiz scores.
- Identify topics requiring improvement.
- Visualize performance trends.
- Compare topic-wise performance.
- Export quiz history as CSV.

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Frontend | Streamlit |
| PDF Extraction | PyMuPDF |
| Text Chunking | LangChain |
| Embeddings | Sentence Transformers |
| Embedding Model | all-MiniLM-L6-v2 |
| Vector Database | FAISS |
| Keyword Retrieval | BM25 |
| LLM | Groq API |
| Database | SQLite |
| Data Visualization | Streamlit Charts |

---

## 🏗️ Architecture

```text
             USER
               |
               v
        STREAMLIT UI
               |
       +-------+-------+
       |               |
       v               v
 DOCUMENT UPLOAD    USER QUERY
       |               |
       v               v
  PDF / TXT       QUERY PROCESSING
       |
       v
  TEXT EXTRACTION
       |
       v
  TEXT CHUNKING
       |
       v
 LOCAL EMBEDDINGS
       |
       v
   FAISS + BM25
       |
       +-------+-------+
               |
               v
        HYBRID RETRIEVAL
               |
               v
         GROQ LLM
               |
               v
       GROUNDED ANSWER
               |
               v
       SOURCE REFERENCES


       QUIZ GENERATION
               |
               v
           GROQ LLM
               |
               v
         MCQ QUIZ
               |
               v
       SCORE EVALUATION
               |
               v
        SQLITE DATABASE
               |
               v
     LEARNING ANALYTICS
```

---

## 📂 Project Structure

```text
document-rag/
│
├── documents/              # User documents (gitignored)
├── sample_documents/       # Demo PDF + TXT for trying the app
├── temp_documents/         # Upload staging (auto-cleaned, gitignored)
│
├── app.py                  # RAG backend: retrieval, query expansion, QA, MCQ generation
├── ingestion.py            # Document extraction and chunking
├── streamlit_app.py        # Streamlit application (Ask / Quiz / Analytics tabs)
├── database.py             # SQLite quiz-history operations
│
├── .env                    # API credentials (never commit)
├── .env.example            # Environment variable template
├── run_windows.bat         # One-click Windows launcher
├── .gitignore
├── requirements.txt
├── README.md
├── TEST_RESULTS.md         # Validation results
│
└── quillquery.db           # Local quiz history database (auto-created)
```

---

## ⚙️ Installation and Setup

### Windows (easiest)

Double-click **`run_windows.bat`**. It will:

1. Create a `.venv` virtual environment.
2. Install all dependencies from `requirements.txt`.
3. Create `.env` from `.env.example` and prompt you to paste your Groq API key.
4. Launch the app in your browser.

Requires **Python 3.11 or newer** (the pinned PyTorch build requires it) from https://python.org — tick "Add python.exe to PATH" during install. Python 3.10 is not supported.

### macOS / Linux

Requires **Python 3.11 or newer**.

#### 1. Clone the repository

```bash
git clone https://github.com/Sidm23/QuillQuery.git
cd QuillQuery
```

#### 2. Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

#### 3. Install dependencies

```bash
pip install -r requirements.txt
```

#### 4. Configure the Groq API key

```bash
cp .env.example .env
# edit .env and set GROQ_API_KEY=your_key
```

Obtain a free API key from https://console.groq.com/keys

Never commit your API keys to GitHub (`.env` is gitignored).

#### 5. Run the application

```bash
streamlit run streamlit_app.py
```

Open the local URL displayed in your terminal (default http://localhost:8501).

### Try it with the bundled samples

`sample_documents/` contains a small readable PDF (`machine_learning_notes.pdf`) and a TXT file (`sample_notes.txt`) with identical content — useful for verifying PDF and TXT ingestion side by side.

Example questions that work on the samples:

- "What is backpropagation?"
- "How is model performance measured?"
- "What techniques help prevent overfitting?"

---

## 🧠 How It Works

### Retrieval-Augmented Generation (RAG)

QuillQuery uses a hybrid retrieval approach:

1. Documents are extracted and split into smaller chunks.
2. Sentence Transformers generate local vector embeddings.
3. FAISS retrieves semantically similar chunks.
4. BM25 retrieves keyword-relevant chunks.
5. Retrieved context is passed to the Groq LLM.
6. The LLM generates an answer grounded in the retrieved context.

### Quiz Generation

1. The user enters a topic.
2. Relevant document chunks are retrieved.
3. The LLM generates MCQs using the retrieved content.
4. Users attempt the quiz.
5. Results are evaluated and saved in SQLite.

### Learning Analytics

Quiz attempts are stored locally in SQLite and used to calculate performance metrics, identify weaker topics, and visualize learning progress.

---

## ⚠️ Current Limitations

- Scanned and handwritten PDF OCR is not currently supported (scanned PDFs are reported as such and skipped).
- PDF extraction works with readable digital text; tables are rendered as pipe-delimited rows.
- Embedding generation runs locally (all-MiniLM-L6-v2) and requires an initial one-time model download.
- Question answering requires a valid Groq API key; the free tier has daily token limits.
- Quiz history is stored locally in SQLite and is not synchronized across devices.
- Source references indicate retrieved pages; they do not guarantee that every generated claim has been independently verified.

---

## 🔮 Future Improvements

- OCR support for scanned and handwritten documents.
- Multimodal document extraction.
- More advanced competency-gap analysis.
- Personalized revision recommendations.
- Improved retrieval evaluation and citation verification.
- User accounts and cloud-based quiz history.

---

## 📄 License

This project is licensed under the MIT License.

---

### Built with Python, RAG, and a focus on making documents easier to understand.
