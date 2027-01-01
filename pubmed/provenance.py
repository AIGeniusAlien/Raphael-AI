"""Short-lived, session-bound discovery receipts; no network or database writes.

Only server-returned metadata can become a provenance snapshot. A receipt does
not attest source content, permission, a registry classification or efficacy.
"""
from collections import OrderedDict
from datetime import datetime
import hashlib
import json
import re
import secrets
import threading
import time


def canonical_json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def sha256(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def candidate_url(provider, identifier):
    if not isinstance(identifier, str):
        raise ValueError("Invalid registry identifier.")
    if provider in {"pubmed", "clinvar"} and re.fullmatch(r"[1-9][0-9]{0,11}", identifier):
        if provider == "pubmed":
            return f"https://pubmed.ncbi.nlm.nih.gov/{identifier}/"
        return f"https://www.ncbi.nlm.nih.gov/clinvar/variation/{identifier}/"
    if provider == "clinicaltrials" and re.fullmatch(r"NCT[0-9]{8}", identifier):
        return f"https://clinicaltrials.gov/study/{identifier}"
    raise ValueError("Invalid registry identifier.")


# NLM renamed "Retraction of Publication" to "Retraction Notice"; preserve
# both terms, distinguish a notice from a retracted publication, and do not
# infer publication status from title keywords or an absent summary.
PUBMED_CONCERN_TYPES = {
    "retractedpublication", "retractionofpublication", "retractionnotice",
    "noticeofretraction", "retractionstatement", "statementofretraction",
    "expressionofconcern",
}


def publication_type_concerns(values):
    if not isinstance(values, list):
        return []
    return [value for value in values if isinstance(value, str)
            and "".join(c for c in value.casefold() if c.isalnum()) in PUBMED_CONCERN_TYPES]


def publication_safety_concern(record):
    """Positive source-reported concern is not cleared by absent later metadata."""
    return isinstance(record, dict) and bool(
        publication_type_concerns(record.get("publication_types_reported"))
        or record.get("publication_type_concerns_reported")
        or record.get("status") == "excluded_publication_type_concern"
        or record.get("linked_publication_notices_reported")
    )


class DiscoveryReceipts:
    """Bounded, process-local cache of normalized server discovery snapshots."""
    def __init__(self, *, capacity=128, ttl=900, clock=time.monotonic):
        self.capacity = capacity
        self.ttl = ttl
        self.clock = clock
        self.entries = OrderedDict()
        self.lock = threading.Lock()

    def issue(self, result, provider, topic, scope, limit, *, expected_query,
              observation_binding=None, origin_snapshot=None):
        # A direct source check is observation-only and additionally tied to
        # the exact stored evidence version, never usable for excerpt intake.
        if observation_binding is not None and (
                not isinstance(observation_binding, tuple) or len(observation_binding) != 2
                or type(observation_binding[0]) is not int or observation_binding[0] < 1
                or not isinstance(observation_binding[1], str)
                or not re.fullmatch(r"[a-f0-9]{64}", observation_binding[1])):
            raise ValueError("Invalid observation version binding.")
        if (not isinstance(result, dict) or result.get("provider") != provider
                or result.get("specialty") != topic or result.get("indexed") is not False
                or result.get("clinical_evidence") is not False
                or not isinstance(result.get("records"), list) or len(result["records"]) > limit):
            raise ValueError("Unexpected discovery response.")
        query, retrieved = result.get("query"), result.get("retrieved_at")
        # A provider adapter cannot relabel results from a different query or
        # exact lookup mode as the requested fixed topic.
        if not isinstance(expected_query, str) or query != expected_query:
            raise ValueError("Discovery query does not match the requested lookup.")
        if set(result) & {"observation_only", "receipt_ttl_seconds", "discovery_origin"}:
            raise ValueError("Unexpected server-owned discovery fields.")
        if origin_snapshot is not None and (provider != "clinvar" or observation_binding is not None
                or len(result["records"]) != 1 or limit != 1):
            raise ValueError("Invalid candidate enrichment origin.")
        if not isinstance(query, str) or not 0 < len(query) <= 4000 or not isinstance(retrieved, str) or len(retrieved) > 40:
            raise ValueError("Missing discovery provenance.")
        if datetime.fromisoformat(retrieved).utcoffset() is None:
            raise ValueError("Discovery timestamp must include a time zone.")
        prepared = []
        seen = set()
        for record in result["records"]:
            if not isinstance(record, dict):
                raise ValueError("Invalid metadata candidate.")
            metadata = dict(record)
            if "discovery_receipt" in record:
                raise ValueError("Unexpected preexisting receipt.")
            digest = metadata.pop("metadata_sha256", None)
            identifier = metadata.get("id")
            if (metadata.get("url") != candidate_url(provider, identifier) or identifier in seen
                    or not isinstance(metadata.get("title"), str) or not metadata["title"].strip()
                    or len(metadata["title"]) > 2000
                    or digest != sha256(canonical_json(metadata))):
                raise ValueError("Invalid metadata identity or fingerprint.")
            if provider == "pubmed" and observation_binding is None and (
                    publication_safety_concern(metadata)):
                raise ValueError("Concern metadata requires an observation-only receipt.")
            seen.add(identifier)
            payload = {"schema": "raphael-discovery-provenance-v1",
                "provider": provider, "topic": topic, "query": query, "retrieved_at": retrieved,
                "record": record, "verification": "server_observed_metadata_only"}
            if origin_snapshot is not None:
                from pubmed.monitoring import validated_metadata
                previous_identity, _, prior_at = validated_metadata(origin_snapshot)
                if (previous_identity != (provider, identifier, record["url"])
                        or origin_snapshot.get("topic") != topic
                        or datetime.fromisoformat(retrieved) < prior_at
                        or not record.get("vcv_accession_version_reported")):
                    raise ValueError("Enrichment does not match its discovery origin.")
                # Keep the initial fixed discovery snapshot, not a recursive
                # chain of re-enrichments or any bearer receipt.
                origin = origin_snapshot.get("discovery_origin")
                if origin is None:
                    from pubmed.research_registries import CLINVAR_TOPICS
                    if topic not in CLINVAR_TOPICS or origin_snapshot.get("query") != CLINVAR_TOPICS[topic][1]:
                        raise ValueError("Enrichment requires the initial fixed discovery query.")
                    origin = {"snapshot": origin_snapshot,
                              "snapshot_sha256": sha256(canonical_json(origin_snapshot))}
                payload["discovery_origin"] = origin
                validated_metadata(payload)
            snapshot = canonical_json(payload)
            if len(snapshot.encode("utf-8")) > 32768:
                raise ValueError("Metadata snapshot too large.")
            prepared.append((record, snapshot))
        issued = []
        with self.lock:
            now = self.clock()
            self._expire(now)
            for record, snapshot in prepared:
                receipt = secrets.token_urlsafe(32)
                self.entries[receipt] = (now + self.ttl, scope, snapshot, observation_binding)
                while len(self.entries) > self.capacity:
                    self.entries.popitem(last=False)
                issued.append({**record, "discovery_receipt": receipt})
        return {**result, "records": issued, "receipt_ttl_seconds": self.ttl,
                **({"observation_only": True} if observation_binding is not None else {})}

    def _expire(self, now):
        while self.entries and next(iter(self.entries.values()))[0] <= now:
            self.entries.popitem(last=False)

    def _resolve(self, receipt, scope, *, observation_binding=None):
        with self.lock:
            self._expire(self.clock())
            entry = self.entries.get(receipt)
            if (entry is None or entry[1] != scope
                    or (entry[3] is not None and entry[3] != observation_binding)):
                raise ValueError("Discovery receipt unavailable.")
            snapshot = entry[2]
        return snapshot

    def resolve_candidate(self, receipt, scope, provider):
        """Only intake-capable receipts may initiate candidate enrichment."""
        snapshot = json.loads(self._resolve(receipt, scope))
        if snapshot["provider"] != provider:
            raise ValueError("Wrong registry receipt.")
        return snapshot

    def resolve(self, receipt, scope, url, *, observation_binding=None):
        snapshot = self._resolve(receipt, scope, observation_binding=observation_binding)
        if json.loads(snapshot)["record"]["url"] != url:
            raise ValueError("Source URL does not match discovery receipt.")
        return snapshot
