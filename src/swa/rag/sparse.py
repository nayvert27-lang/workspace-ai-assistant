"""BM25 со стеммингом по алфавиту, чтобы английские и русские словоформы совпадали."""

import re

import bm25s
import Stemmer

_STEMMERS = {"ru": Stemmer.Stemmer("russian"), "en": Stemmer.Stemmer("english")}
_STOPWORDS = frozenset(
    "a an and are be can do does for how i if in is it my of on or the to what when who will "
    "и в во на по за с у о а но что как мне мой ли это нужно можно".split()
)


def tokenize(text: str) -> list[str]:
    return [
        _STEMMERS["ru" if re.search("[а-яё]", word) else "en"].stemWord(word)
        for word in re.findall(r"\w+", text.lower())
        if word not in _STOPWORDS
    ]


class BM25Index:
    def __init__(self, texts: list[str]):
        self.size = len(texts)
        self.index = bm25s.BM25()
        self.index.index([tokenize(t) for t in texts], show_progress=False)

    def search(self, query: str, k: int) -> list[int]:
        """Позиции подходящих текстов, лучшие первыми. Нулевая оценка — не совпадение."""
        tokens = [t for t in tokenize(query) if t in self.index.vocab_dict]
        if not tokens:
            return []
        ids, scores = self.index.retrieve([tokens], k=min(k, self.size), show_progress=False)
        return [int(i) for i, s in zip(ids[0], scores[0], strict=True) if s > 0]
