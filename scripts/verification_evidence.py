"""Shared fail-closed validation for synthetic engineering evidence.

These helpers validate provenance of a software report only. They do not
authenticate CI, prove that data are synthetic, or establish clinical safety.
"""

import re


CI_JOBS = ("regression", "ios-simulator", "dependency-audit", "engineering-watch")
SHA = re.compile(r"[0-9a-f]{40}\Z")


def exact_source_identity(report, expected_sha):
    """Require clean matching observations at both ends of a run."""
    if not isinstance(expected_sha, str) or not SHA.fullmatch(expected_sha):
        return False
    identity = report.get("source_identity") if isinstance(report, dict) else None
    if not isinstance(identity, dict):
        return False
    return all(
        isinstance(identity.get(boundary), dict)
        and identity[boundary].get("commit") == expected_sha
        and identity[boundary].get("clean") is True
        for boundary in ("start", "end")
    )


def local_report_valid(report, required_checks, expected_sha=None):
    """Validate report shape, required outcomes, and exact source evidence."""
    if not isinstance(report, dict):
        return False
    if type(report.get("schema_version")) is not int or report["schema_version"] != 1:
        return False
    if report.get("status") != "passed":
        return False
    if report.get("production_data_used") is not False or report.get("clinical_validation") is not False:
        return False
    if expected_sha is not None and not exact_source_identity(report, expected_sha):
        return False
    checks = report.get("checks")
    if not isinstance(checks, list):
        return False
    by_name = {}
    for check in checks:
        if not isinstance(check, dict) or not isinstance(check.get("name"), str):
            return False
        name = check["name"]
        if name in by_name or check.get("status") not in ("passed", "skipped"):
            return False
        if check.get("status") != "passed" and name in required_checks:
            return False
        if "exit_code" in check and check["exit_code"] != 0:
            return False
        if "timeout" in check and check["timeout"] is not False:
            return False
        by_name[name] = check
    return all(by_name.get(name, {}).get("status") == "passed" for name in required_checks)


def ci_evidence_valid(evidence, expected_sha):
    """Require each CI job to report the exact checkout it tested."""
    if not isinstance(evidence, dict) or not SHA.fullmatch(expected_sha or ""):
        return False
    jobs = evidence.get("jobs")
    tested = evidence.get("tested_shas")
    return (
        evidence.get("source") == "github_actions_api"
        and evidence.get("head_sha") == expected_sha
        and isinstance(jobs, dict) and set(jobs) == set(CI_JOBS)
        and isinstance(tested, dict) and set(tested) == set(CI_JOBS)
        and all(jobs[job] == "success" and tested[job] == expected_sha for job in CI_JOBS)
    )
