"""Deterministic local vocabulary lineage; not an ontology or clinical validation."""
import hashlib
import json
import re

KINDS = {"condition", "symptom", "procedure", "test", "medication", "other"}


def normalized(value):
    return " ".join(re.findall(r"\b\w+\b", value.casefold(), flags=re.UNICODE))


def term_digest(values):
    return hashlib.sha256(json.dumps(values, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def verified_mapping(row):
    """Recover the exact intake serialization, rejecting malformed stored rows."""
    if (type(row["source_id"]) is not int or row["source_id"] <= 0
            or not re.fullmatch(r"[a-f0-9]{64}", row["source_version_sha256"])):
        raise ValueError("Invalid source binding.")
    canonical, specialty = row["canonical"], row["specialty"]
    for value, limit in ((canonical, 120), (specialty, 80)):
        if (not isinstance(value, str) or not 2 <= len(value) <= limit or not normalized(value)
                or any(ord(ch) < 32 for ch in value) or value != value.strip()):
            raise ValueError("Invalid mapping phrase.")
    raw = row["aliases"]
    if not isinstance(raw, str) or len(raw) > 65536:
        raise ValueError("Invalid aliases.")
    aliases = json.loads(raw)
    if (not isinstance(aliases, list) or not 1 <= len(aliases) <= 12
            or any(not isinstance(v, str) or not 1 <= len(v) <= 360 or v != normalized(v) for v in aliases)
            or aliases != sorted(set(aliases)) or row["kind"] not in KINDS):
        raise ValueError("Invalid aliases or kind.")
    values = {key: row[key] for key in ("source_id", "source_version_sha256", "canonical", "specialty", "kind")}
    values["aliases"] = aliases
    if term_digest(values) != row["content_sha256"]:
        raise ValueError("Invalid stored mapping hash.")
    return aliases


def canonical_in_source(canonical, source_text):
    """Require exact normalized phrase membership, never infer clinical meaning."""
    return " " + normalized(canonical) + " " in source_text
