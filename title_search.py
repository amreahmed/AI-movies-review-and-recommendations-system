"""Rank normalized titles, spelling variants and Arabic/Latin transliterations."""

from array import array
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Iterator, Set
from dataclasses import dataclass
from itertools import islice, product
import re
import unicodedata


_ARABIC_FOLDS = str.maketrans({"ٱ": "ا", "ى": "ي", "ی": "ي", "ک": "ك", "ة": "ه"})
_UNMARKED_ALEF = re.compile(r"\bا(?!ل)|(?<=\bال)ا")
_HAMZA_FORMS = "أإآ"
_ARABIC_ROMANIZATION = str.maketrans({
    "ا": "a", "ب": "b", "ت": "t", "ث": "th", "ج": "j", "ح": "h", "خ": "kh",
    "د": "d", "ذ": "dh", "ر": "r", "ز": "z", "س": "s", "ش": "sh", "ص": "s",
    "ض": "d", "ط": "t", "ظ": "z", "ع": "a", "غ": "gh", "ف": "f", "ق": "q",
    "ك": "k", "ل": "l", "م": "m", "ن": "n", "ه": "h", "و": "u", "ي": "i",
    "ء": "", "پ": "p", "ڤ": "v", "گ": "g", "چ": "ch", "ژ": "zh", "ڨ": "g",
})
_LATIN_DIGRAPHS = {
    "ssion": "šn", "sion": "šn", "tion": "šn", "tch": "č", "dge": "j",
    "ch": "č", "sh": "š", "ph": "f", "th": "t", "dh": "d", "ck": "k",
    "gh": "j", "kh": "x", "zh": "j", "qu": "k", "wh": "u",
}
_LATIN_DIGRAPH_RE = re.compile(r"c(?=[eiy])|" + "|".join(_LATIN_DIGRAPHS))
_LATIN_PHONES = str.maketrans({
    "c": "k", "e": "i", "g": "j", "o": "u", "p": "b", "q": "k", "v": "f",
    "w": "u", "x": "ks", "y": "i", "z": "s",
})
_REPEATED_LETTER_RE = re.compile(r"([a-zšč])\1+")
_VOWELS_AND_SPACES = str.maketrans("", "", "aiu ")
_SPACES = str.maketrans("", "", " ")
_NUMBERS_RE = re.compile(r"\d+")
_ROMANS = {
    roman: str(number)
    for number, roman in enumerate(
        "i ii iii iv v vi vii viii ix x xi xii xiii xiv xv xvi xvii xviii xix xx".split(), 1
    )
}
_NUMBER_CUES = {"part", "chapter", "episode", "volume", "vol"}
_MAX_QUERY_LENGTH = 100
_MAX_FUZZY_CANDIDATES = 320
_MAX_FUZZY_POSTINGS = 25_000
_MAX_POSTING_SIZE = 9_000


def has_arabic(text: str) -> bool:
    """Recognize Arabic-script letters without counting digits or punctuation."""
    return not text.isascii() and any(
        char != "ـ" and char.isalpha() and "ARABIC" in unicodedata.name(char, "") for char in text
    )


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).casefold().translate(_ARABIC_FOLDS)
    characters = []
    for char in text:
        if char.isascii():
            characters.append(char if char.isalnum() else " ")
        elif char.isdecimal():
            characters.append(str(unicodedata.decimal(char)))
        elif char == "ـ" or unicodedata.category(char) in {"Mn", "Mc", "Me", "Cf"}:
            continue
        else:
            characters.append(char if char.isalnum() else " ")

    words = "".join(characters).split()
    if len(words) > 1 and words[-1] in _ROMANS:
        if words[-1] != "i" or words[-2] in _NUMBER_CUES:
            words[-1] = _ROMANS[words[-1]]
    return " ".join(words)


def _latin_digraph(match: re.Match[str]) -> str:
    return _LATIN_DIGRAPHS.get(match[0], "s")


def _phonetic(text: str, arabic: bool) -> str:
    if arabic:
        text = text.translate(_ARABIC_ROMANIZATION)
    # Keep sh/ch as single symbols so one sound counts as one edit.
    text = _LATIN_DIGRAPH_RE.sub(_latin_digraph, text)
    return _REPEATED_LETTER_RE.sub(r"\1", text.translate(_LATIN_PHONES))


@dataclass(frozen=True, slots=True)
class _Title:
    text: str
    phonetic: str
    arabic: bool

    @classmethod
    def from_normalized(cls, text: str) -> "_Title":
        arabic = has_arabic(text)
        return cls(text, _phonetic(text, arabic), arabic)


def _literal_score(query: str, title: str) -> float:
    if query == title:
        return 1.0

    coverage = len(query) / len(title)
    best = 0.0
    position = title.find(query)
    while position >= 0:
        end = position + len(query)
        starts_word = position == 0 or title[position - 1] == " "
        ends_word = end == len(title) or title[end] == " "
        if starts_word and ends_word:
            return 0.922 + 0.03 * coverage + (0.02 if position == 0 else 0)
        if starts_word and len(query.rsplit(" ", 1)[-1]) >= 2 and not query[-1].isdecimal():
            best = max(best, 0.835 + 0.055 * coverage + (0.01 if position == 0 else 0))
        elif not starts_word and len(query) >= 4 and " " not in query and not query.isdecimal():
            word_start = title.rfind(" ", 0, position) + 1
            word_end = title.find(" ", end)
            word_end = len(title) if word_end == -1 else word_end
            word_coverage = len(query) / (word_end - word_start)
            if word_coverage >= 0.5:
                best = max(best, 0.765 + 0.06 * word_coverage + 0.02 * coverage)
        position = title.find(query, position + 1)
    return best


def _edit_distance(left: str, right: str) -> int:
    """Edit distance with adjacent transpositions for common typing errors."""
    if left == right:
        return 0
    previous = list(range(len(right) + 1))
    before_previous = previous
    for i, left_char in enumerate(left, 1):
        current = [i]
        for j, right_char in enumerate(right, 1):
            cost = min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (left_char != right_char))
            if i > 1 and j > 1 and left_char == right[j - 2] and left[i - 2] == right_char:
                cost = min(cost, before_previous[j - 2] + 1)
            current.append(cost)
        before_previous, previous = previous, current
    return previous[-1]


def _windows(text: str, word_count: int) -> Iterator[tuple[str, float]]:
    words = text.split()
    if len(words) <= word_count:
        yield text, 0.0
        return
    for start in range(len(words) - word_count + 1):
        yield " ".join(words[start:start + word_count]), 0.025 if start == 0 else 0.055


def _spelling_score(query: str, title: str) -> float:
    if len(query) < 4:
        return 0.0
    numbers = _NUMBERS_RE.findall(query)
    best = 0.0
    for window, penalty in _windows(title, query.count(" ") + 1):
        length = max(len(query), len(window))
        max_edits = min(3, max(1, (length + 1) // 6))
        if abs(len(query) - len(window)) > max_edits or numbers != _NUMBERS_RE.findall(window):
            continue
        edits = _edit_distance(query, window)
        if edits <= max_edits:
            # A single transposition changes two positions while preserving
            # each of the letters. Prefer it over one arbitrary replacement.
            transposition = edits == 1 and len(query) == len(window) and sorted(query) == sorted(window)
            bonus = 0.012 if transposition else 0.0
            best = max(best, 0.925 - 0.25 * edits / length - penalty + bonus)
    return best


def _phonetic_score(query: str, title: str) -> float:
    # Keep written vowels as evidence so a short consonant skeleton alone does
    # not rank titles such as Avatar and After equally.
    compact_query = query.translate(_SPACES)
    if len(compact_query) < 3:
        return 0.0
    skeleton = compact_query.translate(_VOWELS_AND_SPACES)
    numbers = _NUMBERS_RE.findall(query)
    word_count = query.count(" ") + 1
    best = 0.0
    for count in range(max(1, word_count - 1), word_count + 2):
        for window, penalty in _windows(title, count):
            if numbers != _NUMBERS_RE.findall(window):
                continue
            compact_title = window.translate(_SPACES)
            if compact_title == compact_query:
                best = max(best, 0.967 - penalty)
                continue
            length = max(len(compact_query), len(compact_title))
            if count == word_count and window.startswith(query):
                best = max(best, 0.895 + 0.045 * len(compact_query) / length - penalty)
                continue

            title_skeleton = compact_title.translate(_VOWELS_AND_SPACES)
            if len(skeleton) < 3 or abs(len(compact_query) - len(compact_title)) > 0.45 * length:
                continue
            if skeleton == title_skeleton:
                ratio = _edit_distance(compact_query, compact_title) / length
                max_ratio = min(0.5, 0.4 + 0.025 * (len(skeleton) - 3))
                if ratio <= max_ratio:
                    best = max(best, 0.947 - 0.20 * ratio - penalty)
            elif len(skeleton) >= 4 and abs(len(skeleton) - len(title_skeleton)) <= 1:
                if _edit_distance(skeleton, title_skeleton) == 1:
                    ratio = _edit_distance(compact_query, compact_title) / length
                    if ratio <= 0.25:
                        best = max(best, 0.903 - 0.20 * ratio - penalty)
    return best


def _approximate_score(query: _Title, title: _Title) -> float:
    if query.arabic != title.arabic:
        return _phonetic_score(query.phonetic, title.phonetic)
    return _spelling_score(query.text, title.text)


def title_score(query: str, aliases: Iterable[str]) -> float:
    """Return the best accepted match among the title and its aliases."""
    normalized = _normalize(query[:_MAX_QUERY_LENGTH])
    if not normalized:
        return 0.0
    query_title = _Title.from_normalized(normalized)
    best = 0.0
    for alias in (aliases,) if isinstance(aliases, str) else aliases:
        normalized_alias = _normalize(alias)
        if not normalized_alias:
            continue
        literal = _literal_score(query_title.text, normalized_alias)
        if literal == 1.0:
            return literal
        alias_title = _Title.from_normalized(normalized_alias)
        best = max(best, literal, _approximate_score(query_title, alias_title))
    return best


def query_variants(query: str, suggested_titles: Iterable[str] = ()) -> tuple[str, ...]:
    """Prepare provider queries, keeping original spelling and trusted suggestions first."""
    original = " ".join(query.split())[:_MAX_QUERY_LENGTH].strip()
    normalized = _normalize(original)
    if not normalized:
        return ()
    seen = set()
    variants = []

    def add(value: str) -> None:
        value = " ".join(value.split())[:_MAX_QUERY_LENGTH].strip()
        key = unicodedata.normalize("NFC", value).casefold()
        if key and key not in seen:
            seen.add(key)
            variants.append(value)

    add(original)
    arabic = has_arabic(normalized)
    word_count = normalized.count(" ") + 1
    for suggestion in islice(suggested_titles, 8):
        words = suggestion.split()
        if arabic and len(words) > word_count and not has_arabic(suggestion):
            prefix = " ".join(words[:word_count]).rstrip(" -–—:,.!")
            if title_score(normalized, (prefix,)) >= 0.85:
                add(prefix)
                if len(variants) == 3:
                    break
        add(suggestion)
        if len(variants) == 3:
            break
    add(normalized)
    if arabic:
        add(normalized.translate(_ARABIC_ROMANIZATION))
    return tuple(variants)


def hamza_query_variants(query: str) -> Iterator[str]:
    """Restore possible hamzas for providers that require the written spelling."""
    original = unicodedata.normalize("NFC", " ".join(query.split())[:_MAX_QUERY_LENGTH].strip())
    positions = [match.start() for match in _UNMARKED_ALEF.finditer(original)]
    if not positions:
        return
    for letter in _HAMZA_FORMS:
        yield _UNMARKED_ALEF.sub(letter, original)
    # Try mixed forms at the first two positions. For longer titles, keep the
    # common above-alef spelling at the remaining positions to bound requests.
    if len(positions) > 1:
        first, second = positions[:2]
        baseline = _UNMARKED_ALEF.sub(_HAMZA_FORMS[0], original)
        for left, right in product(_HAMZA_FORMS, repeat=2):
            if left != right:
                yield baseline[:first] + left + baseline[first + 1:second] + right + baseline[second + 1:]


def _grams(text: str) -> set[str]:
    padded = f" {text} "
    return {
        padded[start:start + size]
        for size in (2, 3)
        for start in range(len(padded) - size + 1)
    }


class TitleIndex:
    """Reusable title index with bounded approximate ranking per search."""

    def __init__(self, entries: Iterable[tuple[int, Iterable[str]]]):
        self._titles: list[tuple[int, _Title]] = []
        self._movie_order: dict[int, int] = {}
        self._literal: dict[str, array] = defaultdict(lambda: array("I"))
        self._phonetic: dict[bool, dict[str, array]] = {
            False: defaultdict(lambda: array("I")),
            True: defaultdict(lambda: array("I")),
        }

        for movie_id, aliases in entries:
            if isinstance(aliases, str):
                aliases = (aliases,)
            normalized = dict.fromkeys(_normalize(alias) for alias in aliases)
            for value in normalized:
                if not value:
                    continue
                index = len(self._titles)
                title = _Title.from_normalized(value)
                self._titles.append((movie_id, title))
                self._movie_order.setdefault(movie_id, index)
                for gram in _grams(value):
                    self._literal[gram].append(index)
                skeleton = title.phonetic.translate(_VOWELS_AND_SPACES)
                for gram in _grams(skeleton):
                    self._phonetic[title.arabic][gram].append(index)

    def _literal_candidates(self, query: str) -> Collection[int]:
        # Every literal match has all its internal grams. Checking the shortest
        # posting keeps exact/prefix coverage independent of the fuzzy budget.
        if len(query) == 1:
            return self._literal.get(f" {query}", ())
        if len(query) == 2:
            return self._literal.get(query, ())
        postings = (self._literal.get(query[start:start + 3], ()) for start in range(len(query) - 2))
        return min(postings, key=len)

    def _shortlist(
        self, text: str, postings: dict[str, array], allowed_ids: Collection[int] | None
    ) -> Iterable[int]:
        hits: Counter[int] = Counter()
        budget = _MAX_FUZZY_POSTINGS
        grams = sorted(_grams(text), key=lambda gram: (len(postings.get(gram, ())), gram))
        for gram in grams:
            candidates = postings.get(gram, ())
            if len(candidates) > min(budget, _MAX_POSTING_SIZE):
                continue
            weight = 4 if len(gram) == 3 else 1
            for index in candidates:
                if allowed_ids is None or self._titles[index][0] in allowed_ids:
                    hits[index] += weight
            budget -= len(candidates)
        return (index for index, _ in hits.most_common(_MAX_FUZZY_CANDIDATES))

    def _short_transpositions(self, query: str, allowed_ids: Collection[int] | None) -> Iterator[int]:
        # A swap in the middle of a four-letter word can destroy all of its
        # internal grams. Probe those few variants using their literal postings.
        if not 4 <= len(query) <= 6 or not query.isalpha():
            return
        budget = _MAX_POSTING_SIZE
        for start in range(len(query) - 1):
            first, second = query[start:start + 2]
            if first == second:
                continue
            swapped = query[:start] + second + first + query[start + 2:]
            posting = self._literal_candidates(swapped)
            if len(posting) > budget:
                continue
            budget -= len(posting)
            for index in posting:
                movie_id, title = self._titles[index]
                if (allowed_ids is None or movie_id in allowed_ids) and swapped in title.text.split():
                    yield index

    def search(
        self, query: str, limit: int = 20, *, allowed_ids: Collection[int] | None = None
    ) -> list[tuple[int, float]]:
        normalized = _normalize(query[:_MAX_QUERY_LENGTH])
        if not normalized or limit <= 0 or (allowed_ids is not None and not allowed_ids):
            return []
        if allowed_ids is not None and not isinstance(allowed_ids, Set):
            allowed_ids = set(allowed_ids)
        query_title = _Title.from_normalized(normalized)
        scores: dict[int, float] = {}
        for index in self._literal_candidates(normalized):
            movie_id, title = self._titles[index]
            if allowed_ids is None or movie_id in allowed_ids:
                score = _literal_score(normalized, title.text)
                if score:
                    scores[movie_id] = max(scores.get(movie_id, 0), score)

        candidates = set()
        if len(normalized) >= 4:
            candidates.update(self._shortlist(normalized, self._literal, allowed_ids))
            if max(scores.values(), default=0) < 0.94:
                candidates.update(islice(self._short_transpositions(normalized, allowed_ids), _MAX_FUZZY_CANDIDATES))
        skeleton = query_title.phonetic.translate(_VOWELS_AND_SPACES)
        if len(skeleton) >= 2:
            candidates.update(self._shortlist(skeleton, self._phonetic[not query_title.arabic], allowed_ids))
        for index in candidates:
            movie_id, title = self._titles[index]
            if scores.get(movie_id, 0) < 0.967:
                score = _approximate_score(query_title, title)
                if score:
                    scores[movie_id] = max(scores.get(movie_id, 0), score)

        best = max(scores.values(), default=0)
        cutoff = best - (0.075 if best >= 0.95 else 0.04)
        ranked = sorted(
            ((movie_id, score) for movie_id, score in scores.items() if score >= cutoff),
            key=lambda item: (-item[1], self._movie_order[item[0]]),
        )
        return ranked[:limit]
