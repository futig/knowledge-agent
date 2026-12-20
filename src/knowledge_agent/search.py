"""Lexical search helpers: normalization, stemming and BM25 scoring.

Only the standard library is used so the search stays deterministic and has no
runtime dependency on morphology models or external indexes.
"""

import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

WORD_RE = re.compile(r"[0-9a-zA-Z\u0400-\u04FF]+")

BM25_K1 = 1.5
BM25_B = 0.75
PATH_BOOST = 1.5
TITLE_BOOST = 3.0
PHRASE_BOOST = 0.8

_RU_ENDINGS = tuple(
    sorted(
        {
            "иями",
            "ями",
            "ами",
            "ого",
            "ему",
            "ому",
            "ими",
            "ыми",
            "ость",
            "ости",
            "остью",
            "ать",
            "ять",
            "ить",
            "еть",
            "ешь",
            "ишь",
            "ете",
            "ите",
            "ует",
            "уют",
            "ая",
            "яя",
            "ое",
            "ее",
            "ые",
            "ие",
            "ый",
            "ий",
            "ой",
            "ых",
            "их",
            "им",
            "ым",
            "ам",
            "ям",
            "ах",
            "ях",
            "ия",
            "ию",
            "ии",
            "ей",
            "ов",
            "ев",
            "ла",
            "ло",
            "ли",
            "а",
            "я",
            "о",
            "е",
            "у",
            "ю",
            "ы",
            "и",
            "ь",
            "й",
        },
        key=len,
        reverse=True,
    )
)
_EN_VOWELS = set("aeiouy")


def normalize_text(value: str) -> str:
    return unicodedata.normalize("NFKC", value).casefold().replace("ё", "е")


def normalize_term(value: str) -> str:
    return normalize_text(value).strip()


def _stem_ru(word: str) -> str:
    if len(word) <= 3:
        return word
    for ending in _RU_ENDINGS:
        if not word.endswith(ending):
            continue
        rest = len(word) - len(ending)
        # Keep roots like "вызов": -ов is stripped only from longer forms.
        if ending in {"ов", "ев"} and rest < 5:
            continue
        if rest >= 3:
            return word[: -len(ending)]
    return word


def _stem_en(word: str) -> str:
    if len(word) <= 3:
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("sses") and len(word) > 4:
        return word[:-2]
    if word.endswith("ing") and len(word) > 5 and any(c in _EN_VOWELS for c in word[:-3]):
        word = word[:-3]
        if len(word) > 2 and word[-1] == word[-2] and word[-1] not in "lsz":
            word = word[:-1]
        return word
    if word.endswith("ed") and len(word) > 4 and any(c in _EN_VOWELS for c in word[:-2]):
        word = word[:-2]
        if len(word) > 2 and word[-1] == word[-2] and word[-1] not in "lsz":
            word = word[:-1]
        return word
    if word.endswith(("xes", "ches", "shes", "zes")) and len(word) > 4:
        return word[:-2]
    if word.endswith("s") and len(word) > 3 and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def stem_token(word: str) -> str:
    if re.search(r"[\u0400-\u04FF]", word):
        return _stem_ru(word)
    return _stem_en(word)


def tokenize(value: str) -> list[str]:
    tokens = []
    for word in WORD_RE.findall(normalize_text(value)):
        if len(word) < 2:
            continue
        tokens.append(stem_token(word))
    return tokens


def contains_phrase(tokens: list[str] | tuple[str, ...], phrase: tuple[str, ...]) -> bool:
    size = len(phrase)
    if size == 0 or size > len(tokens):
        return False
    if size == 1:
        return phrase[0] in tokens
    first = phrase[0]
    for index in range(len(tokens) - size + 1):
        if tokens[index] == first and tuple(tokens[index : index + size]) == phrase:
            return True
    return False


@dataclass(frozen=True)
class QueryTerm:
    raw: str
    tokens: tuple[str, ...]
    unique: tuple[str, ...]

    def matches(
        self,
        present: set[str],
        doc_tokens: list[str],
        path_tokens: list[str],
        title_tokens: list[str],
    ) -> bool:
        if not all(token in present for token in self.unique):
            return False
        if len(self.tokens) < 2:
            return True
        return (
            contains_phrase(doc_tokens, self.tokens)
            or contains_phrase(path_tokens, self.tokens)
            or contains_phrase(title_tokens, self.tokens)
        )


def parse_query_terms(normalized_terms: list[str]) -> list[QueryTerm]:
    terms = []
    seen = set()
    for raw in normalized_terms:
        if raw in seen:
            continue
        seen.add(raw)
        tokens = tuple(tokenize(raw))
        if not tokens:
            continue
        unique = tuple(dict.fromkeys(tokens))
        terms.append(QueryTerm(raw=raw, tokens=tokens, unique=unique))
    return terms


def document_title_tokens(lines: list[str], path: str) -> list[str]:
    for line in lines:
        if line.startswith("# "):
            tokens = tokenize(line[2:])
            if tokens:
                return tokens
    return tokenize(path)


def idf(token: str, doc_count: int, df: Counter) -> float:
    frequency = df.get(token, 0)
    return math.log(1 + (doc_count - frequency + 0.5) / (frequency + 0.5))


def bm25_term_score(
    *,
    token: str,
    doc_tf: Counter,
    path_tf: Counter,
    title_tf: Counter,
    doc_len: int,
    avg_doc_len: float,
    doc_count: int,
    df: Counter,
) -> float:
    weight = idf(token, doc_count, df)
    score = 0.0
    tf = doc_tf.get(token, 0)
    if tf:
        norm = BM25_K1 * (1 - BM25_B + BM25_B * doc_len / max(avg_doc_len, 1.0))
        score += weight * (tf * (BM25_K1 + 1)) / (tf + norm)
    path_count = path_tf.get(token, 0)
    if path_count:
        score += PATH_BOOST * weight * min(path_count, 2)
    title_count = title_tf.get(token, 0)
    if title_count:
        score += TITLE_BOOST * weight * min(title_count, 2)
    return score
