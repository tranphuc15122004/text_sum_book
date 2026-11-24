"""Shared math-content detection for structure extraction and L0 chunking."""

from __future__ import annotations

import re

MATH_ENVIRONMENT = r"\\begin\{(?P<environment>[A-Za-z]+\*?)\}.*?\\end\{(?P=environment)\}"
DISPLAY_MATH = re.compile(rf"(?:\$\$.*?\$\$|\\\[.*?\\\]|{MATH_ENVIRONMENT})", re.S)
PROTECTED_MATH = re.compile(
    rf"\$\$.*?\$\$|\\\[.*?\\\]|{MATH_ENVIRONMENT}|(?<!\$)\$(?!\$).+?(?<!\$)\$(?!\$)",
    re.S,
)
MATH_EXPRESSION = re.compile(
    r"(?:\\(?:frac|sum|int|partial|nabla|prod|begin)\b|[∑∫∂∇√≤≥≈≠±×÷]|"
    r"\b[A-Za-z](?:_\{?\w+\}?)?\s*(?:=|≈|≤|≥|\\approx)\s*[^.!?]{1,})"
)


def contains_math_content(text: str) -> bool:
    return bool(PROTECTED_MATH.search(text) or MATH_EXPRESSION.search(text))
