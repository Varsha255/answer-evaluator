# AI-Powered Automated Answer Evaluation System

An NLP/BERT-based system that automatically grades descriptive (long-form)
student answers against a reference answer using **semantic similarity**,
not just keyword matching — reducing manual grading effort while keeping
scoring consistent across students.

## How it works

1. **Preprocessing** — student and reference answers are cleaned, tokenized,
   stripped of stopwords, and lemmatized (NLTK) to extract keyword sets.
2. **Vectorization** — both answers are embedded with a BERT sentence
   transformer (`all-MiniLM-L6-v2`, via `sentence-transformers`).
3. **Scoring** — the system blends two signals:
   - **Semantic similarity** (70%): cosine similarity between BERT embeddings
     — catches paraphrasing and conceptual understanding, not just word overlap.
   - **Keyword coverage** (30%): does the student's answer hit the key terms
     in the reference answer — catches missing required points.
4. **Output** — a final score scaled to the question's max marks, a grade
   label (Excellent / Good / Satisfactory / Needs Improvement / Poor),
   matched/missing keywords, and short feedback notes.
5. **Persistence** — every evaluation (single or batch) is logged to SQLite
   so there's an auditable history.

If the BERT model can't be loaded (e.g. no internet access to download it
on first run), the system automatically falls back to a TF-IDF cosine
similarity engine so it keeps working end-to-end — the active engine is
shown in the UI's nav bar.

## Tech stack

| Layer            | Choice                                              |
|-------------------|------------------------------------------------------|
| Language          | Python 3.10+                                        |
| NLP / Embeddings  | BERT via `sentence-transformers` (`all-MiniLM-L6-v2`) |
| Preprocessing     | NLTK (tokenization, stopwords, lemmatization)        |
| Similarity / ML   | scikit-learn (cosine similarity, TF-IDF fallback)    |
| Backend           | Flask (REST-style routes + server-rendered UI)       |
| Database          | SQLite (evaluation history)                          |
| Frontend          | HTML / CSS / vanilla JS (no framework needed)        |
| Batch processing  | CSV upload/download via Python's `csv` module        |

## Project structure

```
answer-evaluator/
├── app.py                   # Flask app: routes for evaluate / batch / history
├── requirements.txt
├── evaluator/
│   ├── preprocessing.py     # cleaning, tokenizing, keyword extraction
│   ├── embeddings.py        # BERT embeddings + TF-IDF fallback
│   └── scoring.py           # blended scoring + feedback generation
├── database/
│   └── db.py                # SQLite persistence (history)
├── templates/                # Jinja2 HTML (index, batch, history, base)
├── static/
│   ├── css/style.css
│   ├── js/main.js
│   └── sample_batch.csv      # template for batch upload
└── sample_data/sample_batch.csv
```

## Setup & run

```bash
cd answer-evaluator
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt

python3 app.py
```

Then open **http://127.0.0.1:5000** in your browser.

> First run note: the first time the app scores an answer, `sentence-transformers`
> will download the `all-MiniLM-L6-v2` model (~90MB) from Hugging Face, so make
> sure you have internet access for that one-time download. After that it's
> cached locally and works offline. NLTK will similarly download its
> tokenizer/stopword data on first run.

## Using it

- **Evaluate** (`/`) — paste a question, the reference/model answer, and the
  student's answer, set max marks, and get an instant score breakdown.
- **Batch Upload** (`/batch`) — upload a CSV with `question`, `model_answer`,
  `student_answer` (and optional `max_marks`) columns; get back a scored CSV
  for an entire class/question set in one go. A sample template is available
  in-app.
- **History Ledger** (`/history`) — view and clear the audit trail of every
  evaluation that's been run.

## Possible extensions

- Swap in a larger/domain-specific BERT model (e.g. `all-mpnet-base-v2`,
  or a fine-tuned model for a specific subject) for higher accuracy.
- Add authentication so each instructor only sees their own history.
- Add a rubric mode: multiple reference answers per question, take the max
  similarity across them.
- Fine-tune the semantic/keyword weighting per subject (e.g. weight
  keyword coverage higher for fact-heavy subjects, semantic similarity
  higher for conceptual/essay subjects).
