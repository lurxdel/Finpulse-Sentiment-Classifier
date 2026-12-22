from __future__ import annotations

import html
import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

_LOCAL_NLTK_DIR = Path(__file__).resolve().parent / "nltk_data"
if str(_LOCAL_NLTK_DIR) not in nltk.data.path:
    nltk.data.path.insert(0, str(_LOCAL_NLTK_DIR))

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_CASHTAG_RE = re.compile(r"\$[A-Za-z][A-Za-z0-9._]*")
_MENTION_RE = re.compile(r"@[A-Za-z0-9_]+")
_HASHTAG_SYMBOL_RE = re.compile(r"#([A-Za-z0-9_]+)")
_NON_ALPHA_RE = re.compile(r"[^a-z\s]")
_MULTI_SPACE_RE = re.compile(r"\s+")

PRESERVED_SENTIMENT_WORDS: frozenset[str] = frozenset(
    {
        "no",
        "nor",
        "not",
        "up",
        "down",
        "above",
        "below",
        "over",
        "under",
        "more",
        "most",
        "less",
        "few",
        "against",
        "off",
        "out",
        "again",
        "very",
    }
)

CONTRACTIONS_MAP: dict[str, str] = {
    "ain't": "is not",
    "aren't": "are not",
    "can't": "cannot",
    "can't've": "cannot have",
    "could've": "could have",
    "couldn't": "could not",
    "didn't": "did not",
    "doesn't": "does not",
    "don't": "do not",
    "hadn't": "had not",
    "hasn't": "has not",
    "haven't": "have not",
    "he'd": "he would",
    "he'll": "he will",
    "he's": "he is",
    "i'd": "i would",
    "i'll": "i will",
    "i'm": "i am",
    "i've": "i have",
    "isn't": "is not",
    "it'd": "it would",
    "it'll": "it will",
    "it's": "it is",
    "let's": "let us",
    "mayn't": "may not",
    "might've": "might have",
    "mightn't": "might not",
    "must've": "must have",
    "mustn't": "must not",
    "needn't": "need not",
    "shan't": "shall not",
    "she'd": "she would",
    "she'll": "she will",
    "she's": "she is",
    "should've": "should have",
    "shouldn't": "should not",
    "that's": "that is",
    "there's": "there is",
    "they'd": "they would",
    "they'll": "they will",
    "they're": "they are",
    "they've": "they have",
    "wasn't": "was not",
    "we'd": "we would",
    "we'll": "we will",
    "we're": "we are",
    "we've": "we have",
    "weren't": "were not",
    "what's": "what is",
    "where's": "where is",
    "who's": "who is",
    "won't": "will not",
    "would've": "would have",
    "wouldn't": "would not",
    "you'd": "you would",
    "you'll": "you will",
    "you're": "you are",
    "you've": "you have",
}

_CONTRACTIONS_RE = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in sorted(CONTRACTIONS_MAP, key=len, reverse=True)) + r")\b",
    flags=re.IGNORECASE,
)
_NT_FALLBACK_RE = re.compile(r"\b([a-z]+)n't\b", flags=re.IGNORECASE)


def ensure_nltk_resources() -> None:
    resources = [
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
    ]
    for locator, pkg in resources:
        try:
            nltk.data.find(locator)
        except LookupError:
            _LOCAL_NLTK_DIR.mkdir(parents=True, exist_ok=True)
            nltk.download(pkg, download_dir=str(_LOCAL_NLTK_DIR), quiet=True)


@lru_cache(maxsize=1)
def _get_stopwords() -> frozenset[str]:
    ensure_nltk_resources()
    base = set(stopwords.words("english"))
    return frozenset(base - PRESERVED_SENTIMENT_WORDS)


@lru_cache(maxsize=1)
def _get_lemmatizer() -> WordNetLemmatizer:
    ensure_nltk_resources()
    return WordNetLemmatizer()


def expand_contractions(text: str) -> str:
    expanded = _CONTRACTIONS_RE.sub(
        lambda m: CONTRACTIONS_MAP.get(m.group(0).lower(), m.group(0)), text
    )
    expanded = _NT_FALLBACK_RE.sub(r"\1 not", expanded)
    return expanded


def strip_social_artifacts(text: str) -> str:
    text = _URL_RE.sub(" ", text)
    text = _CASHTAG_RE.sub(" ", text)
    text = _MENTION_RE.sub(" ", text)
    text = _HASHTAG_SYMBOL_RE.sub(r"\1", text)
    return text


def tokenize_and_lemmatize(text: str) -> list[str]:
    stop_words = _get_stopwords()
    lemmatizer = _get_lemmatizer()
    tokens: list[str] = []
    for tok in text.split():
        if len(tok) <= 1 or tok in stop_words:
            continue
        lemma = lemmatizer.lemmatize(tok)
        if len(lemma) > 1 and lemma not in stop_words:
            tokens.append(lemma)
    return tokens


def clean_text(text: str | None) -> str:
    if text is None or (isinstance(text, float) and math.isnan(text)):
        return ""
    if not isinstance(text, str):
        text = str(text)

    text = _CONTROL_CHARS_RE.sub("", text)
    if not text.strip():
        return ""

    text = html.unescape(text)
    text = text.replace("\u2019", "'").replace("\u2018", "'").replace("`", "'")
    text = _HTML_TAG_RE.sub(" ", text)
    text = strip_social_artifacts(text)
    text = text.lower()
    text = expand_contractions(text)
    text = _NON_ALPHA_RE.sub(" ", text)
    text = _MULTI_SPACE_RE.sub(" ", text).strip()

    tokens = tokenize_and_lemmatize(text)
    return " ".join(tokens)


def clean_corpus(texts: Iterable[str | None]) -> list[str]:
    return [clean_text(item) for item in texts]
