import os
import json
import tempfile
from pathlib import Path
from typing import Any

import yaml

from src.models.schemas import (
    ChapterManifest,
    ChapterNode,
    L0Chunk,
    L0ChunkMeta,
    ProcessInput,
    PyramidPlan,
    RawDocument,
    TaskConstitution,
)


class StaticMemoryManager:
    CORE_FILES = (
        "00_ACTIVE_LEDGER.md",
        "01_TASK_CONSTITUTION.md",
        "02_DOMAIN_GLOSSARY_AND_ARC.md",
        "03_PROGRESS_AND_STRIKES.md",
    )

    def persist(
        self,
        job_dir: Path,
        *,
        request: ProcessInput,
        raw_document: RawDocument,
        cleaned_content: str,
        word_count: int,
        chapters: list[ChapterNode],
        chunks: list[L0Chunk],
        constitution: TaskConstitution,
        glossary_seed: list[str],
        warnings: list[str],
        fingerprint: str,
        pyramid_plan_version: int = 1,
        chapter_manifest: ChapterManifest | None = None,
        pyramid_plan: PyramidPlan | None = None,
    ) -> None:
        chunk_dir = job_dir / "pyramid/L0_chunks"
        source_dir = job_dir / "pyramid/L0_sources"
        chapter_dir = job_dir / "pyramid/L2_chapters"
        chunk_dir.mkdir(parents=True, exist_ok=True)
        source_dir.mkdir(parents=True, exist_ok=True)
        chapter_dir.mkdir(parents=True, exist_ok=True)

        self._write_markdown(
            job_dir / "pyramid/L0_cleaned.md",
            {"level": "L0", "source_path": str(raw_document.source_path), "word_count": word_count},
            cleaned_content,
        )
        page_sources = [
            f"| {page.page_number} | `{page.source}` | {', '.join(f'`{warning}`' for warning in page.warnings) or 'None'} |"
            for page in raw_document.pages
        ]
        self._write_markdown(
            job_dir / "pyramid/L0_page_sources.md",
            {"page_count": len(raw_document.pages)},
            "# Source Provenance by Page\n\n| Page | Source | Warnings |\n| ---: | --- | --- |\n" + "\n".join(page_sources),
        )

        for chunk in chunks:
            metadata = chunk.metadata.model_dump(mode="json")
            metadata["content_char_count"] = len(chunk.content)
            body = [
                "## Chunk Context Envelope",
                chunk.context_envelope.replace("## Chunk Context Envelope\n", "", 1),
                "## Main Chunk Content",
                chunk.content,
                "## Preserved Source References",
            ]
            body.extend(f"- `{reference}`" for reference in chunk.metadata.protected_source_refs)
            if chunk.metadata.deferred_source_refs:
                body.append("## Deferred Source References")
                body.extend(f"- `{reference}`" for reference in chunk.metadata.deferred_source_refs)
            self._write_markdown(job_dir / chunk.metadata.file_rel_path, metadata, "\n\n".join(body))

        chunk_ids_by_chapter: dict[int, list[str]] = {}
        for chunk in chunks:
            chunk_ids_by_chapter.setdefault(chunk.metadata.chapter_id, []).append(chunk.metadata.node_id)
        for chapter in chapters:
            chapter_id = f"L2_chap_{chapter.chapter_id:02d}"
            children = chunk_ids_by_chapter.get(chapter.chapter_id, [])
            child_lines = "\n".join(f"- `{child}`" for child in children) or "- No L0 chunks."
            metadata = {
                "node_id": chapter_id,
                "chapter_id": chapter.chapter_id,
                "title": chapter.title,
                "level": chapter.level,
                "word_count": chapter.word_count,
                "has_math": chapter.has_math,
                "has_table": chapter.has_table,
                "part_title": chapter.part_title,
                "inferred": chapter.inferred,
                "child_l0_chunks": children,
            }
            body = (
                f"# {chapter.title}\n\n"
                f"## Source Structure\n\n- Inferred section: `{chapter.inferred}`\n"
                f"- Part: `{chapter.part_title or 'None'}`\n\n"
                "## Child L0 Chunks\n\n"
                f"{child_lines}\n\n"
                "## Clean Source Text\n\n"
                f"{chapter.raw_text}"
            )
            self._write_markdown(chapter_dir / f"{chapter_id}.md", metadata, body)

        if pyramid_plan_version == 2:
            if chapter_manifest is None or pyramid_plan is None:
                raise ValueError("pyramid v2 handoff requires both a chapter manifest and a plan")
            if pyramid_plan.source_chunk_ids != chapter_manifest.source_chunk_ids:
                raise ValueError("pyramid plan source chunks do not match its chapter manifest")
            self._write_json(job_dir / "pyramid/chapter_manifest.json", chapter_manifest.model_dump(mode="json"))
            self._write_json(job_dir / "pyramid/pyramid_plan.json", pyramid_plan.model_dump(mode="json"))
        elif pyramid_plan_version != 1:
            raise ValueError(f"unsupported pyramid plan version {pyramid_plan_version}")

        constitution_metadata = constitution.model_dump(mode="json")
        constitution_metadata["pyramid_plan_version"] = pyramid_plan_version
        if pyramid_plan is not None:
            constitution_metadata["context_profile_id"] = pyramid_plan.profile.profile_id
            constitution_metadata["context_profile_fingerprint"] = pyramid_plan.profile_fingerprint
            constitution_metadata["context_profile_status"] = pyramid_plan.profile_status
        constitution_body = self._constitution_body(request, constitution, chapters)
        self._write_markdown(job_dir / "01_TASK_CONSTITUTION.md", constitution_metadata, constitution_body)

        glossary_body = "# DOMAIN GLOSSARY AND ARC\n\n## Initial Glossary Seed\n"
        glossary_body += "\n".join(f"- {item}" for item in glossary_seed) if glossary_seed else "- No terms detected by deterministic profiling."
        self._write_markdown(job_dir / "02_DOMAIN_GLOSSARY_AND_ARC.md", {"job_id": request.job_id}, glossary_body)

        progress_body = "# EXECUTION PROGRESS & 3-STRIKE ERROR LOG\n\n## Phase 1 Process\n\n- Status: `completed`\n"
        progress_body += f"- Input pages: {len(raw_document.pages)}\n- Clean words: {word_count}\n"
        progress_body += f"- Chapters: {len(chapters)}\n- L0 chunks: {len(chunks)}\n"
        if warnings:
            progress_body += "\n## Warnings\n\n" + "\n".join(f"- `{warning}`" for warning in dict.fromkeys(warnings))
        if pyramid_plan is not None:
            progress_body += (
                f"\n\n## Adaptive Pyramid Plan\n\n- Version: `2`"
                f"\n- Profile: `{pyramid_plan.profile.profile_id}` (`{pyramid_plan.profile_status}`)"
                f"\n- Planned nodes: `{len(pyramid_plan.nodes)}`"
                "\n- Plan: `pyramid/pyramid_plan.json`"
            )
        self._write_markdown(
            job_dir / "03_PROGRESS_AND_STRIKES.md",
            {"job_id": request.job_id, "current_phase": "PROCESS", "status": "completed"},
            progress_body,
        )
        ledger_body = self._ledger_body(
            request,
            chapters,
            chunks,
            warnings,
            pyramid_plan_version=pyramid_plan_version,
            pyramid_plan=pyramid_plan,
        )
        ledger_metadata = {
            "job_id": request.job_id,
            "current_phase": "SUMMARY",
            "current_seam": "PROCESS_TO_SUMMARY",
            "status_code": None,
            "run_state": "completed",
            "input_fingerprint": fingerprint,
            "clean_word_count": word_count,
            "chapter_count": len(chapters),
            "chunk_count": len(chunks),
            "pyramid_plan_version": pyramid_plan_version,
        }
        if pyramid_plan is not None:
            ledger_metadata["context_profile_id"] = pyramid_plan.profile.profile_id
            ledger_metadata["context_profile_fingerprint"] = pyramid_plan.profile_fingerprint
            ledger_metadata["context_profile_status"] = pyramid_plan.profile_status
        self._write_markdown(job_dir / "00_ACTIVE_LEDGER.md", ledger_metadata, ledger_body)

    def persist_failure(
        self,
        job_dir: Path,
        *,
        job_id: str,
        fingerprint: str,
        status_code: int,
        error: str,
    ) -> None:
        job_dir.mkdir(parents=True, exist_ok=True)
        ledger = (
            "# ACTIVE WORKSPACE LEDGER (J-SPACE PROTOCOL)\n\n"
            "## 1. Goal\nPrepare a verified Process handoff for Summary.\n\n"
            "## 2. Core\n- Processing stopped before a valid handoff was created.\n\n"
            "## 3. Verified\n- Input request recorded.\n\n"
            "## 4. Open\n- Resolve the processing error listed in `03_PROGRESS_AND_STRIKES.md`.\n\n"
            "## 5. Next\nRetry Process after correcting the input or backend.\n"
        )
        self._write_markdown(
            job_dir / "00_ACTIVE_LEDGER.md",
            {
                "job_id": job_id,
                "current_phase": "PROCESS",
                "status_code": status_code,
                "run_state": "failed",
                "input_fingerprint": fingerprint,
            },
            ledger,
        )
        self._write_markdown(
            job_dir / "03_PROGRESS_AND_STRIKES.md",
            {"job_id": job_id, "current_phase": "PROCESS", "status": "failed"},
            f"# EXECUTION PROGRESS & 3-STRIKE ERROR LOG\n\n## Phase 1 Process\n\n- Status code: `{status_code}`\n- Error: {error}\n",
        )

    @classmethod
    def read_l0_chunk(cls, path: Path) -> L0Chunk:
        frontmatter, body = cls._read_markdown(path)
        metadata = L0ChunkMeta.model_validate(frontmatter)
        context_heading = "## Chunk Context Envelope"
        body = body.lstrip("\n")
        context_prefix = f"{context_heading}\n\n"
        if not body.startswith(context_prefix):
            raise ValueError("L0 chunk has no context section")
        context, content_heading, source = body[len(context_prefix) :].partition(
            "\n\n## Main Chunk Content\n\n"
        )
        if not content_heading or not context.strip():
            raise ValueError("L0 chunk has an empty context or missing main-content section")

        footer = "\n\n## Preserved Source References\n"
        if metadata.content_char_count is None:
            content, marker, _ = source.rpartition(footer)
            if not marker:
                raise ValueError("L0 chunk has no source-reference footer")
        else:
            end = metadata.content_char_count
            if not source.startswith(footer, end):
                raise ValueError("L0 chunk content length does not match its serialized artifact")
            content = source[:end]
        if not content.strip():
            raise ValueError("L0 chunk has an empty main-content section")
        return L0Chunk(
            metadata=metadata,
            content=content,
            context_envelope=f"{context_heading}\n{context.strip()}",
        )

    @classmethod
    def read_frontmatter(cls, path: Path) -> dict[str, Any]:
        frontmatter, _ = cls._read_markdown(path)
        return frontmatter

    @staticmethod
    def _read_markdown(path: Path) -> tuple[dict[str, Any], str]:
        lines = path.read_text(encoding="utf-8").split("\n")
        if lines[0].strip() != "---":
            return {}, ""
        try:
            closing_line = next(index for index, line in enumerate(lines[1:], 1) if line.strip() == "---")
        except StopIteration:
            return {}, ""
        try:
            value = yaml.safe_load("\n".join(lines[1:closing_line]))
        except yaml.YAMLError as error:
            raise ValueError(f"Invalid YAML front matter in {path}.") from error
        return (value if isinstance(value, dict) else {}), "\n".join(lines[closing_line + 1 :])

    @staticmethod
    def _write_markdown(path: Path, metadata: dict[str, Any], body: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        yaml_text = yaml.safe_dump(metadata, allow_unicode=True, sort_keys=False).rstrip()
        content = f"---\n{yaml_text}\n---\n\n{body.rstrip()}\n"
        descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary_name, path)
        finally:
            if os.path.exists(temporary_name):
                os.unlink(temporary_name)

    @staticmethod
    def _write_json(path: Path, payload: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                json.dump(payload, stream, ensure_ascii=False, indent=2)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary_name, path)
        finally:
            if os.path.exists(temporary_name):
                os.unlink(temporary_name)

    @staticmethod
    def _constitution_body(
        request: ProcessInput,
        constitution: TaskConstitution,
        chapters: list[ChapterNode],
    ) -> str:
        chapter_lines = "\n".join(f"- `sec_chap_{chapter.chapter_id:02d}`: {chapter.title}" for chapter in chapters)
        requirement_lines = "\n".join(
            f"- `{requirement['id']}`: {requirement['desc']}" for requirement in constitution.user_requirements
        ) or "- None."
        token_range = (
            f"{constitution.target_token_min}–{constitution.target_token_max} tokens"
            if constitution.target_token_min is not None and constitution.target_token_max is not None
            else "Not specified."
        )
        length_precedence = (
            "User-requested token length overrides the mode's default word ranges."
            if constitution.length_unit_priority == "tokens"
            else "Use the word ranges shown above."
        )
        section_budget_lines = ["| Section | Word min | Word max | Token min | Token max |", "| --- | ---: | ---: | ---: | ---: |"]
        for section in constitution.section_budgets:
            section_budget_lines.append(
                f"| {section.title} | {section.word_min} | {section.word_max} | "
                f"{section.token_min if section.token_min is not None else '—'} | "
                f"{section.token_max if section.token_max is not None else '—'} |"
            )
        section_budget_body = (
            "\n## 1b. Weighted Per-Section Budgets\n\n" + "\n".join(section_budget_lines) + "\n"
            if constitution.section_budgets
            else ""
        )
        return (
            "# TASK CONSTITUTION & CHECKER RUBRIC\n\n"
            "## 1. Quantified Length & Structure Constraints\n"
            f"- Mode: `{constitution.mode.name}`\n"
            f"- Category: `{constitution.detected_category.value}`\n"
            f"- Tone profile: `{constitution.tone_profile}`\n"
            f"- Final length: `{constitution.target_word_min}–{constitution.target_word_max}` words\n"
            f"- User-requested token length: `{token_range}`\n"
            f"- Length precedence: {length_precedence}\n"
            f"- Required sections\n{chapter_lines}\n\n"
            f"{section_budget_body}\n"
            "## 2. User Prompt Must-Cover Checklist\n"
            f"{requirement_lines}\n\n"
            "## 3. Format & Fidelity Rules\n"
            f"- Preserve formulas: `{constitution.must_preserve_formulas}`\n"
            f"- Preserve tables: `{constitution.must_preserve_tables}`\n"
            "- Only report details supported by the source text.\n"
            f"- Original user prompt: {request.user_prompt or 'None.'}\n"
        )

    @staticmethod
    def _ledger_body(
        request: ProcessInput,
        chapters: list[ChapterNode],
        chunks: list[L0Chunk],
        warnings: list[str],
        *,
        pyramid_plan_version: int = 1,
        pyramid_plan: PyramidPlan | None = None,
    ) -> str:
        chunk_ids_by_chapter: dict[int, list[str]] = {}
        for chunk in chunks:
            chunk_ids_by_chapter.setdefault(chunk.metadata.chapter_id, []).append(chunk.metadata.node_id)
        index_rows = ["| Chapter | L2 node | L0 chunks | Status |", "| --- | --- | --- | --- |"]
        for chapter in chapters:
            ids = chunk_ids_by_chapter.get(chapter.chapter_id, [])
            index_rows.append(
                f"| `{chapter.chapter_id}` {chapter.title} | "
                f"[`L2_chap_{chapter.chapter_id:02d}`](pyramid/L2_chapters/L2_chap_{chapter.chapter_id:02d}.md) | "
                f"{', '.join(f'`{chunk_id}`' for chunk_id in ids)} | `✓ READY` |"
            )
        body = (
            "# ACTIVE WORKSPACE LEDGER (J-SPACE PROTOCOL)\n\n"
            "## 1. Goal\n"
            f"Summarize `{request.file_path}` using `{request.mode.name}`.\n\n"
            "## 2. Core\n"
            "- Preserve source order, formulas, tables, and user requirements through the Summary handoff.\n\n"
            "## 3. Verified\n"
            f"- `✓01`: Process produced {len(chapters)} ordered sections and {len(chunks)} L0 chunks.\n\n"
            "## 4. Open\n"
            "- No unresolved Process issues.\n\n"
            "## 5. Next\n"
            "Read the immutable task constitution, then begin the Summary phase.\n\n"
            "## 6. Bidirectional Pyramid Index\n\n"
            + "\n".join(index_rows)
        )
        if pyramid_plan_version == 2 and pyramid_plan is not None:
            body += (
                "\n## 5. Adaptive Pyramid Handoff\n\n"
                "- Plan version: `2`\n"
                f"- Context profile: `{pyramid_plan.profile.profile_id}` (`{pyramid_plan.profile_status}`)\n"
                "- Chapter manifest: [`pyramid/chapter_manifest.json`](pyramid/chapter_manifest.json)\n"
                "- Pyramid plan: [`pyramid/pyramid_plan.json`](pyramid/pyramid_plan.json)\n"
            )
        if warnings:
            body += "\n\n## Process Warnings\n\n" + "\n".join(f"- `{warning}`" for warning in dict.fromkeys(warnings))
        return body

