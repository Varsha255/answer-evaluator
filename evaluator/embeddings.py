"""
Semantic embedding layer.

Primary path: BERT sentence embeddings via `sentence-transformers`
(model: all-MiniLM-L6-v2 -- a distilled BERT variant, fast and accurate
for semantic textual similarity).

Fallback path: if the transformer model can't be downloaded/loaded
(e.g. no internet access, first run before the model cache is warm),
we transparently fall back to a TF-IDF + cosine-similarity vectorizer
so the app still runs end-to-end. The API response tells the caller
which engine produced the score.
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

_model = None
_model_load_attempted = False
_model_name = "all-MiniLM-L6-v2"


def _try_load_bert():
    """Lazily load the sentence-transformers BERT model exactly once."""
    global _model, _model_load_attempted
    if _model_load_attempted:
        return _model
    _model_load_attempted = True
    try:
        from sentence_transformers import SentenceTransformer

        _model = SentenceTransformer(_model_name)
    except Exception as exc:  # no internet, model not cached, etc.
        print(f"[embeddings] Falling back to TF-IDF -- BERT model unavailable: {exc}")
        _model = None
    return _model


def engine_in_use() -> str:
    """Report which similarity engine is active, for UI transparency."""
    model = _try_load_bert()
    return "bert" if model is not None else "tfidf"


def bert_similarity(text_a: str, text_b: str):
    """Cosine similarity between BERT sentence embeddings. Returns None
    if the BERT model isn't available."""
    model = _try_load_bert()
    if model is None:
        return None
    embeddings = model.encode([text_a, text_b], convert_to_numpy=True)
    sim = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
    return float(np.clip(sim, -1.0, 1.0))


def tfidf_similarity(text_a: str, text_b: str):
    """Cosine similarity over TF-IDF vectors. Always available -- used
    as the offline fallback, and as a secondary lexical signal even
    when BERT is active."""
    vectorizer = TfidfVectorizer()
    try:
        matrix = vectorizer.fit_transform([text_a, text_b])
    except ValueError:
        # Empty vocabulary (e.g. one of the texts is blank after cleaning)
        return 0.0
    sim = cosine_similarity(matrix[0:1], matrix[1:2])[0][0]
    return float(np.clip(sim, 0.0, 1.0))


def semantic_similarity(text_a: str, text_b: str):
    """Best-available semantic similarity score in [0, 1], plus which
    engine produced it.
    """
    bert_score = bert_similarity(text_a, text_b)
    if bert_score is not None:
        # Cosine similarity from sentence embeddings is typically in
        # [0, 1] for related text but can dip slightly negative for
        # unrelated text -- rescale to a clean 0..1 band.
        normalized = (bert_score + 1) / 2
        return normalized, "bert"
    return tfidf_similarity(text_a, text_b), "tfidf"
