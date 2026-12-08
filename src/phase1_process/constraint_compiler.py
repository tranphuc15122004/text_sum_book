import re

from src.models.schemas import (
    AdaptivePyramidPlan,
    BookCategory,
    ChapterNode,
    ProcessInput,
    SectionBudget,
    SummaryMode,
    TaskConstitution,
)


class LengthBudgetError(ValueError):
    """Raised when required output sections cannot fit the requested length cap."""


class ConstraintAndCheckerCompiler:
    LENGTH_PATTERN = re.compile(
        r"(?i)(?:\b(?P<qualifier>around|about|approximately|roughly|near(?:ly)?|under|at most|no more than|less than|at least|"
        r"in|exactly|up to|within|khoảng|xấp xỉ|tối đa|không quá|ít nhất)\s+)?(?P<amount>\d[\d,.]*)\s*"
        r"(?P<unit>words?|tokens?|từ|token)\b"
    )
    REQUIREMENT_SPLIT = re.compile(r"(?:\n+|;|(?<=[.!?])\s+)")

    def compile(
        self,
        request: ProcessInput,
        category: BookCategory,
        chapters: list[ChapterNode],
        total_l0_chunks: int,
        *,
        total_clean_words: int | None = None,
        max_output_words: int = 6000,
        warnings: list[str] | None = None,
        user_requirements: list[dict[str, str]] | None = None,
        tone_profile: str | None = None,
    ) -> TaskConstitution:
        target_min, target_max = self._length_budget(
            request.mode,
            len(chapters),
            total_clean_words if total_clean_words is not None else request.max_input_words,
        )
        warning_list = list(warnings or [])
        target_token_min: int | None = None
        target_token_max: int | None = None
        length_match = self.LENGTH_PATTERN.search(request.user_prompt or "")
        if length_match:
            requested_length = int(length_match.group("amount").replace(",", "").replace(".", ""))
            qualifier = (length_match.group("qualifier") or "").casefold()
            is_upper_bound = qualifier in {"under", "at most", "no more than", "less than", "up to", "tối đa", "không quá"}
            is_exclusive_upper_bound = qualifier in {"under", "less than"}
            is_lower_bound = qualifier in {"at least", "ít nhất"}
            if length_match.group("unit").casefold() in {"token", "tokens"}:
                if 100 <= requested_length <= 6000:
                    if is_upper_bound:
                        target_token_min = 1
                        target_token_max = requested_length - int(is_exclusive_upper_bound)
                    elif is_lower_bound:
                        target_token_min, target_token_max = requested_length, 6000
                    else:
                        target_token_min = int(requested_length * 0.85)
                        target_token_max = int(requested_length * 1.15)
                    warning_list.append("user_prompt_token_length_override")
            elif 100 <= requested_length <= min(6000, max_output_words):
                if is_upper_bound:
                    target_min = 1
                    target_max = requested_length - int(is_exclusive_upper_bound)
                elif is_lower_bound:
                    target_min, target_max = requested_length, min(6000, max_output_words)
                else:
                    target_min = int(requested_length * 0.85)
                    target_max = int(requested_length * 1.15)
                warning_list.append("user_prompt_length_override")

        target_min = min(target_min, max_output_words)
        target_max = min(target_max, max_output_words)
        if target_min > target_max:
            target_min = target_max

        if request.mode is SummaryMode.QUICK_OVERVIEW:
            use_l2 = False
            use_l3 = total_l0_chunks > 6
            route = "L1 -> L3 -> L4" if use_l3 else "L1 -> L4"
        else:
            use_l2 = True
            use_l3 = len(chapters) > 8 and total_l0_chunks > 10
            route = "L1 -> L2 -> L3 -> L4" if use_l3 else "L1 -> L2 -> L4"

        if request.mode is SummaryMode.SYNTHESIZED_STRUCTURE:
            if target_max < 4:
                raise LengthBudgetError(
                    f"The {target_max}-word upper bound cannot provide one word for each of 4 required sections."
                )
            if target_min < 4:
                target_min = 4
                warning_list.append("global_min_adjusted_for_required_sections")
            if target_token_max is not None and target_token_max < 4:
                raise LengthBudgetError(
                    f"The {target_token_max}-token upper bound cannot provide one token for each of 4 required sections."
                )
            if target_token_min is not None and target_token_min < 4:
                target_token_min = 4
                warning_list.append("global_token_min_adjusted_for_required_sections")

        section_specs = self._section_specs(request.mode, chapters)
        section_budgets: list[SectionBudget] = []
        if section_specs:
            section_count = len(section_specs)
            if target_max < section_count:
                raise LengthBudgetError(
                    f"The {target_max}-word upper bound cannot provide one word for each of "
                    f"the {section_count} required sections."
                )
            if target_min < section_count:
                target_min = section_count
                warning_list.append("global_min_adjusted_for_required_sections")
            weights = [item[2] for item in section_specs]
            word_minima = self._allocate_weighted(target_min, weights, [1] * section_count)
            word_maxima = self._allocate_weighted(target_max, weights, word_minima)
            token_minima: list[int | None] = [None] * section_count
            token_maxima: list[int | None] = [None] * section_count
            if target_token_min is not None and target_token_max is not None:
                if target_token_max < section_count:
                    raise LengthBudgetError(
                        f"The {target_token_max}-token upper bound cannot provide one token for "
                        f"each of the {section_count} required sections."
                    )
                if target_token_min < section_count:
                    target_token_min = section_count
                    warning_list.append("global_token_min_adjusted_for_required_sections")
                token_minima = self._allocate_weighted(target_token_min, weights, [1] * section_count)
                token_maxima = self._allocate_weighted(target_token_max, weights, token_minima)
            section_budgets = [
                SectionBudget(
                    section_id=section_id,
                    title=title,
                    weight=weight,
                    word_min=word_minima[index],
                    word_max=word_maxima[index],
                    token_min=token_minima[index],
                    token_max=token_maxima[index],
                )
                for index, (section_id, title, weight) in enumerate(section_specs)
            ]
            section_min = min(word_minima)
            section_max = max(word_maxima)
            if any(
                item.word_min != 70 or item.word_max != 250
                for item in section_budgets
            ):
                warning_list.append("per_section_budget_adjusted_for_global_length")
        else:
            section_min, section_max = self._section_budget(
                target_max,
                5,
                preferred_min=70,
                preferred_max=250,
            )
        default_tone = {
            BookCategory.POLITICAL: "formal_objective",
            BookCategory.GENERAL_FICTION: "narrative_engaging",
            BookCategory.MATH_TECHNICAL: "technical_precise",
        }[category]
        if tone_profile not in {"formal_objective", "narrative_engaging", "technical_precise"}:
            tone_profile = default_tone
        return TaskConstitution(
            mode=request.mode,
            detected_category=category,
            tone_profile=tone_profile,
            target_word_min=target_min,
            target_word_max=target_max,
            target_token_min=target_token_min,
            target_token_max=target_token_max,
            length_unit_priority="tokens" if target_token_min is not None else "words",
            per_section_word_min=section_min,
            per_section_word_max=section_max,
            section_budgets=section_budgets,
            must_preserve_formulas=category is BookCategory.MATH_TECHNICAL or any(
                chapter.has_math for chapter in chapters
            ),
            must_preserve_tables=True,
            user_requirements=user_requirements or self._extract_requirements(request.user_prompt),
            required_chapters=[
                {"id": chapter.chapter_id, "title": chapter.title}
                for chapter in chapters
            ],
            pyramid_plan=AdaptivePyramidPlan(
                use_l2_chapters=use_l2,
                use_l3_clusters=use_l3,
                route_description=route,
            ),
            warnings=warning_list,
        )

    @staticmethod
    def _length_budget(mode: SummaryMode, chapter_count: int, total_clean_words: int) -> tuple[int, int]:
        if mode is SummaryMode.QUICK_OVERVIEW:
            return 200, 450
        if mode is SummaryMode.BOOK_STRUCTURE:
            minimum = min(3500, max(1200, chapter_count * 85))
            maximum = min(5000, max(2000, chapter_count * 180))
            return minimum, maximum
        if total_clean_words <= 30_000:
            return 800, 1600
        return 1200, 2500

    @staticmethod
    def _section_budget(
        total_max: int,
        section_count: int,
        *,
        preferred_min: int = 70,
        preferred_max: int = 250,
    ) -> tuple[int, int]:
        section_count = max(1, section_count)
        section_min = max(1, min(preferred_min, total_max // section_count))
        section_max = max(section_min, min(preferred_max, (total_max + section_count - 1) // section_count))
        return section_min, section_max

    @staticmethod
    def _section_specs(
        mode: SummaryMode,
        chapters: list[ChapterNode],
    ) -> list[tuple[str, str, float]]:
        if mode is SummaryMode.QUICK_OVERVIEW:
            return [
                ("overview", "Tổng quan và mục đích", 1.0),
                ("audience", "Đối tượng độc giả", 1.0),
                ("core_values", "Luận điểm và giá trị cốt lõi", 1.0),
                ("conclusion", "Kết luận", 1.0),
            ]
        if mode is SummaryMode.BOOK_STRUCTURE:
            return [
                (
                    f"chapter_{chapter.chapter_id:02d}",
                    chapter.title,
                    max(1.0, float(chapter.word_count))
                    * (1.15 if chapter.has_math else 1.0)
                    * (1.15 if chapter.has_table else 1.0),
                )
                for chapter in chapters
            ]
        return []

    @staticmethod
    def _allocate_weighted(total: int, weights: list[float], lower_bounds: list[int]) -> list[int]:
        if len(weights) != len(lower_bounds):
            raise ValueError("weights and lower bounds must have the same length")
        if not weights:
            if total:
                raise LengthBudgetError("cannot allocate a non-zero budget without output sections")
            return []
        minimum_total = sum(lower_bounds)
        if total < minimum_total:
            raise LengthBudgetError("global length budget is below the sum of required section minima")
        remainder = total - minimum_total
        safe_weights = [max(0.0, float(weight)) for weight in weights]
        weight_total = sum(safe_weights)
        if weight_total <= 0:
            safe_weights = [1.0] * len(weights)
            weight_total = float(len(weights))
        exact_shares = [remainder * weight / weight_total for weight in safe_weights]
        floors = [int(value) for value in exact_shares]
        left = remainder - sum(floors)
        ranked = sorted(range(len(weights)), key=lambda index: (-(exact_shares[index] - floors[index]), index))
        for index in ranked[:left]:
            floors[index] += 1
        return [lower_bounds[index] + floors[index] for index in range(len(weights))]

    _LENGTH_FILLER = re.compile(
        r"(?iu)\b(?:summarize|summary|write|keep|use|make|provide|give|return|please|"
        r"the|a|an|this|that|response|output|text|book|final|length|limit|budget|"
        r"to|in|for|of|with|be|must|should|only|just|strictly|target|"
        r"viết|tóm|tắt|giữ|bản|độ|dài|trong|cho|của|chỉ|khoảng)\b"
    )

    @classmethod
    def is_length_only_clause(cls, text: str) -> bool:
        stripped = text.strip()
        if not stripped or not cls.LENGTH_PATTERN.search(stripped):
            return False
        remainder = cls.LENGTH_PATTERN.sub(" ", stripped)
        remainder = cls._LENGTH_FILLER.sub(" ", remainder)
        remainder = re.sub(r"[\W_]+", "", remainder, flags=re.UNICODE)
        return not remainder

    def _extract_requirements(self, user_prompt: str | None) -> list[dict[str, str]]:
        if not user_prompt or not user_prompt.strip():
            return []
        raw_parts = [part.strip() for part in self.REQUIREMENT_SPLIT.split(user_prompt) if part.strip()]
        if not raw_parts:
            raw_parts = [user_prompt.strip()]
        requirements = [part for part in raw_parts if not self.is_length_only_clause(part)]
        return [{"id": f"REQ_{index:02d}", "desc": text} for index, text in enumerate(requirements, 1)]

