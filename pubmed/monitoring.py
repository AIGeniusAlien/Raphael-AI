"""Deterministic comparison of normalized registry metadata, not clinical truth."""
from datetime import datetime, timezone
import re

from pubmed.provenance import candidate_url, canonical_json, sha256

RECHECK_DAYS = 90  # development review cadence, not a medical freshness standard


def timestamp(value):
    if not isinstance(value, str) or len(value) > 40:
        raise ValueError("Invalid metadata observation timestamp.")
    result = datetime.fromisoformat(value)
    if result.utcoffset() is None:
        raise ValueError("Observation timestamp requires a timezone.")
    return result.astimezone(timezone.utc)


def validated_metadata(snapshot):
    if (not isinstance(snapshot, dict) or snapshot.get("schema") != "raphael-discovery-provenance-v1"
            or snapshot.get("verification") != "server_observed_metadata_only"):
        raise ValueError("Unsupported discovery snapshot.")
    provider, record = snapshot.get("provider"), snapshot.get("record")
    if provider not in {"pubmed", "clinvar", "clinicaltrials"} or not isinstance(record, dict):
        raise ValueError("Unsupported metadata identity.")
    identity = (provider, record.get("id"), record.get("url"))
    if candidate_url(provider, record.get("id")) != record.get("url"):
        raise ValueError("Metadata identity mismatch.")
    if "vcv_accession_version_reported" in record:
        from pubmed.clinvar_version import expected_accession
        version = record["vcv_accession_version_reported"]
        if (provider != "clinvar" or not isinstance(version, str)
                or not re.fullmatch(re.escape(expected_accession(record["id"])) + r"\.[1-9][0-9]{0,8}", version)
                or (record.get("accession_reported") and "." in record["accession_reported"]
                    and version != record["accession_reported"])):
            raise ValueError("Invalid VCV version provenance.")
    fingerprint = record.get("metadata_sha256")
    if fingerprint != sha256(canonical_json({k: v for k, v in record.items() if k != "metadata_sha256"})):
        raise ValueError("Metadata fingerprint mismatch.")
    observed_at = timestamp(snapshot.get("retrieved_at"))
    # Enriched candidates issued after the origin-binding increment retain the
    # exact initial discovery snapshot. Earlier historical snapshots without
    # this optional field remain valid; their missing origin is not invented.
    if "discovery_origin" in snapshot:
        from pubmed.query_identity import exact_query
        origin = snapshot["discovery_origin"]
        if (provider != "clinvar" or not record.get("vcv_accession_version_reported")
                or snapshot.get("query") != exact_query("clinvar", record["id"], version=True)
                or not isinstance(origin, dict) or set(origin) != {"snapshot", "snapshot_sha256"}):
            raise ValueError("Invalid ClinVar discovery origin.")
        initial = origin["snapshot"]
        if (not isinstance(initial, dict) or set(initial) != {"schema", "provider", "topic",
                "query", "retrieved_at", "record", "verification"}
                or origin["snapshot_sha256"] != sha256(canonical_json(initial))
                or not isinstance(initial["query"], str) or not 0 < len(initial["query"]) <= 4000):
            raise ValueError("Invalid discovery origin snapshot.")
        initial_identity, _, initial_at = validated_metadata(initial)
        if initial_identity != identity or initial["topic"] != snapshot.get("topic") or initial_at > observed_at:
            raise ValueError("Discovery origin identity, topic or time mismatch.")
    return identity, fingerprint, observed_at


def compare_observation(original, candidate, last_observed_at=None):
    """A newer observation must be for the exact same source identity.

    Topic/query may differ. A fresh timestamp does not itself imply changed
    metadata, and matching metadata does not establish original content currency.
    """
    prior_identity, prior_hash, prior_at = validated_metadata(original)
    identity, digest, observed_at = validated_metadata(candidate)
    if prior_identity != identity:
        raise ValueError("Observation is for another source.")
    if (prior_identity[0] == "clinvar" and original["record"].get("vcv_accession_version_reported")
            and not candidate["record"].get("vcv_accession_version_reported")):
        raise ValueError("Version-enriched ClinVar observations require EFetch version metadata.")
    if last_observed_at is not None:
        prior_at = max(prior_at, timestamp(last_observed_at))
    if observed_at <= prior_at:
        raise ValueError("Observation must be newer than the recorded snapshot.")
    return ("metadata_unchanged" if digest == prior_hash else "metadata_changed_quarantined",
            observed_at.isoformat())


def monitor_summary(original, last_observed_at=None, outcome=None, *, now=None):
    """Operational age reminder; never a claim of guideline currency."""
    _, _, at = validated_metadata(original)
    if last_observed_at is not None:
        at = timestamp(last_observed_at)
    now = now if now is not None else datetime.now(timezone.utc)
    if now.utcoffset() is None:
        raise ValueError("Current timestamp must be timezone aware.")
    days = (now - at).days
    return {
        "last_metadata_observed_at": at.isoformat(),
        "age_days": days if days >= 0 else None,
        "recheck_due": days < 0 or days >= RECHECK_DAYS,
        "recheck_after_days": RECHECK_DAYS,
        "last_outcome": outcome or "initial_snapshot_only",
        "clinical_currency_verified": False,
    }
