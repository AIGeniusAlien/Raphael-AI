"""Local immutable excerpt lineage checks; not external source verification."""
import hashlib
import json
import re


def chunks(content, size=1200, overlap=150):
    normalized = re.sub(r"\s+", " ", content).strip()
    result = []
    for start in range(0, len(normalized), size - overlap):
        result.append(normalized[start:start + size])
        if start + size >= len(normalized):
            break
    return result


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def version_digest(values, snapshot_digest=None):
    payload = dict(values)
    if snapshot_digest is not None:
        payload["discovery_snapshot_sha256"] = snapshot_digest
    # Preserve the original intake serialization, including ASCII escaping.
    return digest(json.dumps(payload, sort_keys=True, separators=(",", ":")))


def chunk_id(tenant, url, version, ordinal, body):
    return digest(f"{tenant}|{url}|{version}|{ordinal}|{body}")


def verified_chunks(source):
    """Reconstruct the immutable intake payload before verifying chunk lineage."""
    content = source["body"]
    if not isinstance(content, str) or not 10 <= len(content) <= 200000:
        raise ValueError("Invalid stored excerpt length.")
    if source["permission_attested"] != 1 or digest(content) != source["content_sha256"]:
        raise ValueError("Invalid stored excerpt hash or permission.")
    values = {key: source[key] for key in (
        "title", "url", "license_declaration", "tier", "source_type", "org",
        "jurisdiction", "source_date", "evidence_strength",
    )}
    values.update(content=content, permission_attested=True)
    snapshot, snapshot_hash = source["snapshot_json"], source["snapshot_sha256"]
    if (snapshot is None) != (snapshot_hash is None) or (
            snapshot is not None and digest(snapshot) != snapshot_hash):
        raise ValueError("Invalid stored snapshot hash.")
    if version_digest(values, snapshot_hash) != source["version_sha256"]:
        raise ValueError("Invalid stored version hash.")
    expected = chunks(content)
    if not expected:
        raise ValueError("Missing excerpt chunks.")
    return expected


def verify_chunk(source, expected, ordinal, body, identifier):
    if (type(ordinal) is not int or not 0 <= ordinal < len(expected)
            or expected[ordinal] != body
            or chunk_id(source["tenant"], source["url"], source["version_sha256"], ordinal, body) != identifier):
        raise ValueError("Invalid excerpt chunk lineage.")
