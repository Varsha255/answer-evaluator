"""
Text preprocessing utilities.

Handles cleaning, tokenization, stopword removal and lemmatization.
Used primarily for keyword-overlap scoring (BERT embeddings are computed
on the *raw* text separately, since transformer models perform better
on natural sentences than on heavily stripped tokens).
"""

import re
import string

try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    from nltk.tokenize import word_tokenize

    _NLTK_OK = True
except ImportError:  # pragma: no cover
    _NLTK_OK = False


_REQUIRED_NLTK_DATA = [
    ("tokenizers/punkt", "punkt"),
    ("tokenizers/punkt_tab", "punkt_tab"),
    ("corpora/stopwords", "stopwords"),
    ("corpora/wordnet", "wordnet"),
    ("corpora/omw-1.4", "omw-1.4"),
]


def ensure_nltk_data():
    """Download required NLTK corpora the first time the app runs."""
    if not _NLTK_OK:
        return
    for path, package in _REQUIRED_NLTK_DATA:
        try:
            nltk.data.find(path)
        except LookupError:
            try:
                nltk.download(package, quiet=True)
            except Exception:
                # No internet access in this environment is fine -- the
                # fallback tokenizer/stopword list below will be used.
                pass


# A small built-in stopword list used as a fallback when NLTK's corpus
# isn't downloadable (e.g. no internet access). This keeps the app fully
# functional offline.
_FALLBACK_STOPWORDS = set(
    """
    a about above after again against all am an and any are aren't as at be
    because been before being below between both but by can't cannot could
    couldn't did didn't do does doesn't doing don't down during each few for
    from further had hadn't has hasn't have haven't having he he'd he'll he's
    her here here's hers herself him himself his how how's i i'd i'll i'm i've
    if in into is isn't it it's its itself let's me more most mustn't my
    myself no nor not of off on once only or other ought our ours ourselves
    out over own same shan't she she'd she'll she's should shouldn't so some
    such than that that's the their theirs them themselves then there there's
    these they they'd they'll they're they've this those through to too under
    until up very was wasn't we we'd we'll we're we've were weren't what
    what's when when's where where's which while who who's whom why why's
    with won't would wouldn't you you'd you'll you're you've your yours
    yourself yourselves
    """.split()
)


def clean_text(text: str) -> str:
    """Lowercase, strip extra whitespace and punctuation noise."""
    text = text.strip().lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str):
    cleaned = clean_text(text)
    if not cleaned:
        return []
    if _NLTK_OK:
        try:
            return word_tokenize(cleaned)
        except Exception:
            pass
    return cleaned.split()


def remove_stopwords(tokens):
    if _NLTK_OK:
        try:
            sw = set(stopwords.words("english"))
            return [t for t in tokens if t not in sw and t not in string.punctuation]
        except Exception:
            pass
    return [t for t in tokens if t not in _FALLBACK_STOPWORDS and t not in string.punctuation]


def lemmatize(tokens):
    if _NLTK_OK:
        try:
            lemmatizer = WordNetLemmatizer()
            return [lemmatizer.lemmatize(t) for t in tokens]
        except Exception:
            pass
    return tokens


def preprocess(text: str):
    """Full pipeline: clean -> tokenize -> remove stopwords -> lemmatize.

    Returns the list of meaningful keyword tokens for a piece of text.
    """
    tokens = tokenize(text)
    tokens = remove_stopwords(tokens)
    tokens = lemmatize(tokens)
    # Drop very short leftover tokens (single letters / noise)
    return [t for t in tokens if len(t) > 1]


def extract_keywords(text: str, top_n: int = 12):
    """Frequency-based keyword extraction from the preprocessed tokens.

    Good enough as a lightweight signal for keyword-coverage scoring,
    independent of the heavier semantic (BERT) comparison.
    """
    tokens = preprocess(text)
    if not tokens:
        return []
    freq = {}
    for t in tokens:
        freq[t] = freq.get(t, 0) + 1
    ranked = sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))
    return [w for w, _ in ranked[:top_n]]
