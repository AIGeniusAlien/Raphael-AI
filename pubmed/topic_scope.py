"""Fixed discovery provenance scopes, not inferred clinical specialties."""
from pubmed.monitoring import validated_metadata
from pubmed.specialty_catalog import SPECIALTIES
from pubmed.research_registries import CLINVAR_TOPICS, TRIAL_TOPICS

CATALOGS = {"pubmed": ("PubMed", SPECIALTIES),
            "clinvar": ("ClinVar", CLINVAR_TOPICS),
            "clinicaltrials": ("ClinicalTrials.gov", TRIAL_TOPICS)}
STATUSES = ("pending", "approved", "revoked", "superseded")
# Development inventory deliberately refuses to report truncated totals.
MAX_LINKED_VERSIONS = 20000
# SQL candidates only; the caller still checks snapshot digest and identity.
# Guard malformed JSON before extraction; a missing/invalid snapshot never
# creates a scoped match. The discovery join is aliased d.
_SAFE_JSON = "CASE WHEN json_valid(d.snapshot_json) THEN d.snapshot_json ELSE '{}' END"
SQL_SCOPE_FILTER = (f" AND json_extract({_SAFE_JSON}, '$.provider')=:p"
                    f" AND json_extract({_SAFE_JSON}, '$.topic')=:topic")


def require_scope(provider, topic):
    if (not isinstance(provider, str) or not isinstance(topic, str)
            or provider not in CATALOGS or topic not in CATALOGS[provider][1]):
        raise ValueError("Select a fixed discovery provider and topic.")
    return provider, topic


def snapshot_scope(snapshot, source_url):
    """Validate exact provenance metadata and canonical source identity."""
    identity, _, _ = validated_metadata(snapshot)
    provider, topic = require_scope(snapshot.get("provider"), snapshot.get("topic"))
    if identity[0] != provider or identity[2] != source_url:
        raise ValueError("Stored discovery scope identity mismatch.")
    return provider, topic


def empty_counts():
    return dict.fromkeys(STATUSES, 0)


def inventory_template():
    """Every fixed topic is present even when the tenant has no linked excerpts."""
    return [{"id": provider, "label": label, "topics": [
        {"id": topic, "label": name, "source_versions_by_status": empty_counts(),
         "approved_efetch_version_sources": 0}
        for topic, (name, _) in catalog.items()]}
        for provider, (label, catalog) in CATALOGS.items()]
