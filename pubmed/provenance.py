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


class DiscoveryReceipts:
    """Bounded, process-local cache of normalized server discovery snapshots."""
    def __init__(self, *, capacity=128, ttl=900, clock=time.monotonic):
        self.capacity = capacity
        self.ttl = ttl
        self.clock = clock
        self.entries = OrderedDict()
        self.lock = threading.Lock()

    def issue(self, result, provider, topic, scope, limit):
        if (not isinstance(result, dict) or result.get("provider") != provider
                or result.get("specialty") != topic or result.get("indexed") is not False
                or result.get("clinical_evidence") is not False
                or not isinstance(result.get("records"), list) or len(result["records"]) > limit):
            raise ValueError("Unexpected discovery response.")
        query, retrieved = result.get("query"), result.get("retrieved_at")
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
            seen.add(identifier)
            snapshot = canonical_json({"schema": "raphael-discovery-provenance-v1",
                "provider": provider, "topic": topic, "query": query, "retrieved_at": retrieved,
                "record": record, "verification": "server_observed_metadata_only"})
            if len(snapshot.encode("utf-8")) > 32768:
                raise ValueError("Metadata snapshot too large.")
            prepared.append((record, snapshot))
        issued = []
        with self.lock:
            now = self.clock()
            self._expire(now)
            for record, snapshot in prepared:
                receipt = secrets.token_urlsafe(32)
                self.entries[receipt] = (now + self.ttl, scope, snapshot)
                while len(self.entries) > self.capacity:
                    self.entries.popitem(last=False)
                issued.append({**record, "discovery_receipt": receipt})
        return {**result, "records": issued, "receipt_ttl_seconds": self.ttl}

    def _expire(self, now):
        while self.entries and next(iter(self.entries.values()))[0] <= now:
            self.entries.popitem(last=False)

    def resolve(self, receipt, scope, url):
        with self.lock:
            self._expire(self.clock())
            entry = self.entries.get(receipt)
            if entry is None or entry[1] != scope:
                raise ValueError("Discovery receipt unavailable.")
            snapshot = entry[2]
        if json.loads(snapshot)["record"]["url"] != url:
            raise ValueError("Source URL does not match discovery receipt.")
        return snapshot
