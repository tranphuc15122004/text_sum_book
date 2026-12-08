"""Public results and persisted audit records for Phase 3 Finish."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
import re
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from src.models.schemas import StatusCode


class FinishSectionCheck(BaseModel):
    section_id: str = Field(min_length=1)
    status: Literal["unchanged", "polished", "fallback", "rejected"]
    calls: int = Field(default=0, ge=0)
    prompt_tokens: int = Field(default=0, ge=0)
    attempted_prompt_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    elapsed_ms: float = Field(default=0, ge=0)
    findings: list[str] = Field(default_factory=list)


class FinishCheckReport(BaseModel):
    schema_version: Literal[1] = 1
    finish_version: str = Field(min_length=1)
    state: Literal["completed", "completed_with_warning", "failed"]
    status_code: int
    input_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    input_components: dict[str, str] = Field(default_factory=dict)
    configuration: dict[str, object] = Field(default_factory=dict)
    final_summary_path: str | None = None
    final_summary_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    length: dict[str, int | str | bool] | None = None
    sections: list[FinishSectionCheck] = Field(default_factory=list)
    source_payload_sha256: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    error_message: str | None = None
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())

    @model_validator(mode="after")
    def validate_publication_fields(self) -> "FinishCheckReport":
        if self.status_code not in {int(value) for value in StatusCode}:
            raise ValueError("Finish status_code is outside the product status range")
        if self.state in {"completed", "completed_with_warning"}:
            if self.input_sha256 is None or not self.input_components:
                raise ValueError("a completed Finish report requires an input fingerprint")
            if any(not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value) for value in self.input_components.values()):
                raise ValueError("a completed Finish report requires SHA-256 input components")
            if self.final_summary_path != "pyramid/FINAL_SUMMARY.md" or self.final_summary_sha256 is None:
                raise ValueError("a completed Finish report requires the final path and SHA-256")
            if not isinstance(self.length, dict):
                raise ValueError("a completed Finish report requires a final length check")
            length = self.length
            if (
                length.get("unit") not in {"words", "tokens"}
                or type(length.get("minimum")) is not int
                or type(length.get("maximum")) is not int
                or type(length.get("actual")) is not int
                or type(length.get("passed")) is not bool
                or length["minimum"] < 0
                or length["maximum"] < length["minimum"]
                or length["actual"] < 0
                or length["passed"] != (
                    length["minimum"] <= length["actual"] <= length["maximum"]
                )
                or not length["passed"]
            ):
                raise ValueError("a completed Finish report has an invalid or failed length check")
            section_ids = [section.section_id for section in self.sections]
            if len(section_ids) != len(set(section_ids)):
                raise ValueError("a completed Finish report cannot repeat section checks")
            expected_status = (
                int(StatusCode.SUCCESS_WITH_WARNING)
                if self.state == "completed_with_warning"
                else int(StatusCode.SUCCESS)
            )
            if self.status_code != expected_status:
                raise ValueError("Finish status_code does not match its completion state")
            if self.state == "completed" and self.warnings:
                raise ValueError("a warning-free Finish report cannot contain warnings")
            if self.state == "completed_with_warning" and not self.warnings:
                raise ValueError("a warning Finish report must contain at least one warning")
        if self.state == "failed" and self.status_code not in {
            int(StatusCode.LENGTH_ERROR),
            int(StatusCode.SYSTEM_OR_MODEL_ERROR),
        }:
            raise ValueError("failed Finish must use a length or system/model status code")
        return self


@dataclass(slots=True)
class FinishResult:
    job_id: str
    status_code: StatusCode | None
    final_path: Path | None = None
    markdown: str | None = None
    warnings: list[str] = field(default_factory=list)
    error_message: str | None = None
    finish_state: str | None = None

