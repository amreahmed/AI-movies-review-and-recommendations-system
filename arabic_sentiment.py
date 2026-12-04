"""Text normalization shared by Arabic review training and inference."""

import re
import unicodedata

from title_search import has_arabic


_MARKUP = re.compile(r"<[^>]+>|https?://\S+", re.IGNORECASE)
_LETTERS = re.compile(r"[^\W\d_]+")
_ARABIC_VARIANTS = str.maketrans("ٱىیک", "اييك", "ـ")


def clean_arabic_review(text: str) -> str:
    text = unicodedata.normalize("NFKD", _MARKUP.sub(" ", text)).translate(_ARABIC_VARIANTS)
    text = "".join(char for char in text if unicodedata.category(char) not in {"Mn", "Mc", "Me", "Cf"})
    return " ".join(word for word in _LETTERS.findall(text) if has_arabic(word))


def review_language(text: str) -> str:
    arabic_words = len(clean_arabic_review(text).split())
    if not arabic_words:
        return "en"
    english_words = len(re.findall(r"[a-z]+", _MARKUP.sub(" ", text), re.IGNORECASE))
    return "ar" if arabic_words >= english_words else "en"
