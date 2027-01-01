"""Exact stored procedure template/snapshot consistency (not clinical review)."""
import hashlib
import json
import re

MAX_TEMPLATE_CHARS = 1_000_000
MAX_SNAPSHOT_CHARS = 1_100_000
TEMPLATE_FIELDS = ("slug", "title", "specialty", "source_id", "source_version_sha256")
SNAPSHOT_FIELDS = ("id", "slug", "version", "title", "specialty", "source_id",
                   "source_version_sha256", "source_url", "source_title", "license_declaration",
                   "content", "content_sha256", "reviewed_by", "reviewed_at")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def decode_object(raw, maximum):
    if not isinstance(raw, str) or len(raw) > maximum:
        raise ValueError("Invalid stored JSON size.")
    value = json.loads(raw)
    if not isinstance(value, dict) or canonical(value) != raw:
        raise ValueError("Invalid canonical object.")
    return value


def verified_template(row):
    raw = row["content"]
    body = decode_object(raw, MAX_TEMPLATE_CHARS)
    if (set(body) != {*TEMPLATE_FIELDS, "sections", "steps"}
            or hashlib.sha256(raw.encode()).hexdigest() != row["content_sha256"]
            or any(body[key] != row[key] for key in TEMPLATE_FIELDS)
            or type(body["source_id"]) is not int or body["source_id"] <= 0
            or not isinstance(body["source_version_sha256"], str)
            or not re.fullmatch(r"[0-9a-f]{64}", body["source_version_sha256"])):
        raise ValueError("Template binding mismatch.")
    return body


def bound_snapshot(template):
    return {key: template[key] for key in SNAPSHOT_FIELDS}


def verified_run(row, template):
    """Check snapshot against the reviewed version; not full event-log replay."""
    snapshot = decode_object(row["snapshot"], MAX_SNAPSHOT_CHARS)
    expected = bound_snapshot(template)
    if (set(snapshot) != set(expected) or row["template_id"] != expected["id"]
            or any(snapshot[k] != expected[k] for k in expected if k not in ("reviewed_by", "reviewed_at"))
            or type(snapshot["reviewed_by"]) is not int or snapshot["reviewed_by"] <= 0
            or not isinstance(snapshot["reviewed_at"], str) or not snapshot["reviewed_at"]
            or (template["status"] == "approved" and
                any(snapshot[k] != expected[k] for k in ("reviewed_by", "reviewed_at")))):
        raise ValueError("Run snapshot binding mismatch.")
    steps = decode_object(row["steps"], MAX_SNAPSHOT_CHARS)
    if set(steps) != {step["key"] for step in expected["content"]["steps"]}:
        raise ValueError("Run step binding mismatch.")
    for step in steps.values():
        if (not isinstance(step, dict) or set(step) != {"status", "note", "actor_id", "updated_at"}
                or step["status"] not in ("pending", "acknowledged", "not_applicable")
                or not isinstance(step["note"], str) or len(step["note"]) > 2000
                or (step["actor_id"] is not None and
                    (type(step["actor_id"]) is not int or step["actor_id"] <= 0))
                or (step["updated_at"] is not None and not isinstance(step["updated_at"], str))):
            raise ValueError("Invalid run step state.")
    return snapshot, steps
