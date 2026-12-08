"""Fail-closed quality gates for Phase 3 candidates."""

from __future__ import annotations

from typing import Any


def validate_summary_report(
    report: Any,
    *,
    required_requirement_ids: list[str] | None = None,
) -> list[str]:
    """Check that a Summary report is eligible to enter Finish."""
    issues: list[str] = []
    if getattr(report, "verdict", None) not in {"passed", "passed_with_warning"}:
        issues.append("Summary report is not approved for Finish")
    if getattr(report, "structure_passed", False) is not True:
        issues.append("Summary structure check did not pass")
    requirements = getattr(report, "requirements", [])
    if not isinstance(requirements, list):
        issues.append("Summary requirements are malformed")
        requirements = []
    observed_ids = [
        getattr(requirement, "requirement_id", None)
        for requirement in requirements
    ]
    if any(not isinstance(item, str) or not item for item in observed_ids):
        issues.append("Summary requirements contain an invalid ID")
    elif len(observed_ids) != len(set(observed_ids)):
        issues.append("Summary requirements contain repeated IDs")
    if required_requirement_ids is not None and (
        len(observed_ids) != len(required_requirement_ids)
        or set(observed_ids) != set(required_requirement_ids)
    ):
        issues.append("Summary requirements are missing or repeated relative to the constitution")
    for requirement in requirements:
        if getattr(requirement, "status", None) != "verified":
            issues.append(f"Summary requirement is not verified: {getattr(requirement, 'requirement_id', '')}")
        if getattr(requirement, "status", None) == "verified" and not getattr(requirement, "source_refs", None):
            issues.append(f"Verified Summary requirement has no source references: {getattr(requirement, 'requirement_id', '')}")
    for claim in getattr(report, "claims", []):
        if getattr(claim, "status", None) != "supported" or not getattr(claim, "evidence", None):
            issues.append(f"Summary contains an unsupported or unevidenced claim: {getattr(claim, 'section_id', '')}")
    for finding in getattr(report, "findings", []):
        if getattr(finding, "severity", None) == "blocking":
            issues.append(getattr(finding, "message", "Summary has a blocking quality finding"))
    return list(dict.fromkeys(issues))


def validate_quality_assessment(
    assessment: Any,
    *,
    ignore_finding_codes: set[str] | None = None,
    required_requirement_ids: list[str] | None = None,
) -> list[str]:
    """Reject Finish edits that fail any inherited Phase 2 quality gate."""
    issues: list[str] = []
    if getattr(assessment, "structure_passed", False) is not True:
        issues.append("edited Summary structure check did not pass")
    requirements = getattr(assessment, "requirements", [])
    observed_ids = [getattr(item, "requirement_id", None) for item in requirements]
    if any(not isinstance(item, str) or not item for item in observed_ids):
        issues.append("edited Summary requirements contain an invalid ID")
    elif len(observed_ids) != len(set(observed_ids)):
        issues.append("edited Summary requirements contain repeated IDs")
    if required_requirement_ids is not None and (
        len(observed_ids) != len(required_requirement_ids)
        or set(observed_ids) != set(required_requirement_ids)
    ):
        issues.append("edited Summary requirements are missing or repeated relative to the constitution")
    for requirement in requirements:
        if getattr(requirement, "status", None) != "verified":
            issues.append(f"edited Summary omitted or weakened requirement {getattr(requirement, 'requirement_id', '')}")
    for claim in getattr(assessment, "claims", []):
        if getattr(claim, "status", None) != "supported" or not getattr(claim, "evidence", None):
            issues.append(f"edited Summary has an unsupported or unevidenced claim in {getattr(claim, 'section_id', '')}")
    for finding in getattr(assessment, "findings", []):
        if (
            getattr(finding, "severity", None) == "blocking"
            and getattr(finding, "code", None) not in (ignore_finding_codes or set())
        ):
            issues.append(getattr(finding, "message", "edited Summary has a blocking quality finding"))
    return list(dict.fromkeys(issues))
