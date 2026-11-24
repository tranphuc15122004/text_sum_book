import json
import re
from collections import Counter

from src.models.schemas import BookCategory


POLITICAL_TERMS = (
    "government", "constitution", "democracy", "parliament", "bourgeois",
    "proletariat", "sovereignty", "legislation", "citizen", "policy",
    "communism", "class struggle", "republic", "state",
)
MATH_TERMS = (
    "theorem", "lemma", "proposition", "proof", "derivative", "matrix",
    "gradient", "equation", "integral", "vector", "corollary",
)
DEFINITION_PATTERN = re.compile(
    r"^\s*(?:Definition|Theorem|Lemma|Proposition|Corollary)\s*[^\n.]{0,100}[.:]?\s*[^\n]{0,200}|"
    r"^.{0,80}\$[^$]{1,50}\$\s+(?:denotes|is defined as|means)\s+[^\n]{0,160}",
    re.I | re.M,
)
PROPER_NOUN_PATTERN = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2}\b")


class HybridCategoryProfiler:
    def compute_domain_signals(self, text: str) -> dict[str, float]:
        words = re.findall(r"(?u)\b\w+\b", text)
        word_count = max(1, len(words))
        math_features = sum(text.count(marker) for marker in ("$", r"\frac", r"\sum", r"\int", r"\partial", r"\begin{"))
        math_features += sum(len(re.findall(rf"\b{re.escape(term)}\b", text, re.I)) for term in MATH_TERMS)
        political_features = sum(len(re.findall(rf"\b{re.escape(term)}\b", text, re.I)) for term in POLITICAL_TERMS)
        dialogue_count = len(re.findall(r"[“\"]", text))
        return {
            "math_density": math_features * 1000 / word_count,
            "political_density": political_features * 1000 / word_count,
            "fiction_dialogue_density": dialogue_count * 1000 / word_count,
        }

    def detect_category(self, text: str, category_hint: BookCategory) -> BookCategory:
        if category_hint is not BookCategory.AUTO:
            return category_hint
        signals = self.compute_domain_signals(text)
        if signals["math_density"] >= 8:
            return BookCategory.MATH_TECHNICAL
        if signals["political_density"] >= 8:
            return BookCategory.POLITICAL
        return BookCategory.GENERAL_FICTION

    def glossary_seed(self, text: str, category: BookCategory, limit: int = 12) -> list[str]:
        seeds: list[str] = []
        for match in DEFINITION_PATTERN.finditer(text):
            definition = " ".join(match.group(0).split())
            if definition and definition not in seeds:
                seeds.append(definition)
            if len(seeds) >= limit:
                return seeds

        if category is BookCategory.GENERAL_FICTION:
            names = Counter(
                name
                for name in PROPER_NOUN_PATTERN.findall(text)
                if name not in {"The", "This", "That", "When", "Where", "Chapter", "Part"}
            )
            seeds.extend(name for name, _ in names.most_common(limit - len(seeds)))
        elif category is BookCategory.POLITICAL:
            lowered = text.casefold()
            seeds.extend(
                term.title()
                for term in POLITICAL_TERMS
                if re.search(rf"\b{re.escape(term)}\b", lowered)
            )
        else:
            seeds.extend(
                term.title()
                for term in MATH_TERMS
                if re.search(rf"\b{re.escape(term)}\b", text, re.I)
            )
        return list(dict.fromkeys(seeds))[:limit]

    @staticmethod
    def parse_model_profile(text: str) -> dict[str, object] | None:
        try:
            start = text.index("{")
            end = text.rindex("}") + 1
            parsed = json.loads(text[start:end])
        except (ValueError, json.JSONDecodeError):
            return None
        if not isinstance(parsed, dict):
            return None
        return parsed

