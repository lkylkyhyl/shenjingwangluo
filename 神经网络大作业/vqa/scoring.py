"""VQA v2 scoring, following the VQA Consortium reference evaluator.

The official scorer is an input asset, used here only to read literals for
answer normalization. See https://github.com/GT-Vision-Lab/VQA and its license.
"""

import ast
from collections import Counter, defaultdict
from functools import lru_cache
import re


SCORE_TENTHS = (0, 3, 6, 9, 10, 10, 10, 10, 10, 10, 10)


def strip_answer(answer):
    return answer.replace("\n", " ").replace("\t", " ").strip()


class AnswerNormalizer:
    def __init__(self, reference_source):
        def read_literal(name):
            match = re.search(rf"self\.{name}[ \t]*=[ \t]*(.*?)[ \t]*\r?$", reference_source, re.M | re.S)
            start = match.start(1)
            # Dictionaries and lists in the Python 2 reference can span lines.
            for end in re.finditer(r"[\]}][ \t]*(?:\\)?\r?$", reference_source[start:], re.M):
                try:
                    return ast.literal_eval(reference_source[start:start + end.end()].strip())
                except (ValueError, SyntaxError):
                    continue
            raise ValueError(f"Could not read normalization table {name}")

        self.contractions = read_literal("contractions")
        self.numbers = read_literal("manualMap")
        self.articles = set(read_literal("articles"))
        self.punctuation = read_literal("punct")
        self.comma = re.compile(r"(\d)(\,)(\d)")
        self.period = re.compile(r"(?!<=\d)(\.)(?!\d)")

    @lru_cache(maxsize=100_000)
    def normalize(self, answer):
        original = strip_answer(answer)
        has_number_comma = bool(self.comma.search(original))
        text = original
        for mark in self.punctuation:
            remove = mark + " " in original or " " + mark in original or has_number_comma
            text = text.replace(mark, "" if remove else " ")
        # The third argument in the reference re.sub call is the count.
        words = self.period.sub("", text, count=32).lower().split()
        words = (self.numbers.get(word, word) for word in words)
        return " ".join(self.contractions.get(word, word) for word in words if word not in self.articles)

    def training_counts(self, answers):
        counts = Counter(self.normalize(answer) for answer in answers)
        counts.pop("", None)
        return counts


class OfficialScorer:
    def __init__(self, normalizer, vocabulary):
        self.normalizer = normalizer
        self.raw_indices = {strip_answer(value): i for i, value in enumerate(vocabulary)}
        self.normalized_indices = defaultdict(list)
        for index, value in enumerate(vocabulary):
            self.normalized_indices[normalizer.normalize(value)].append(index)

    def prepare_scores(self, answers):
        votes = Counter(map(strip_answer, answers))
        if len(votes) == 1:
            scores = [[self.raw_indices[value], 10] for value in votes if value in self.raw_indices]
            return scores, 10
        normalized = Counter(self.normalizer.normalize(answer) for answer in answers)
        scores = [
            [idx, SCORE_TENTHS[count]]
            for answer, count in normalized.items()
            for idx in self.normalized_indices[answer]
        ]
        return sorted(scores), SCORE_TENTHS[max(normalized.values())]
