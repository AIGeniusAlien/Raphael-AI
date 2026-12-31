"""Bounded PubMed bibliographic discovery, explicitly separate from clinical evidence.

Catalog-only terms prevent patient queries leaving the synthetic workspace.
Results are review candidates, never evidence chunks, clinical recommendations,
or proof of license or specialty competence.
"""
from pubmed.client import esearch_pubmed, esummary_pubmed, efetch_pubmed_xml
from pubmed.linked_notices import linked_notices
from pubmed.specialty_catalog import SPECIALTIES
from pubmed.research_registries import fingerprint, envelope
from pubmed.provenance import candidate_url, publication_type_concerns

NOTICE = ("PubMed bibliographic metadata only; no full text, source reuse permission, clinical "
          "claim verification or clinical recommendation. Review original publications before "
          "adding an independently authorized excerpt to the evidence workflow.")
EXACT_NOTICE = ("Exact PubMed publication-type metadata check only. Reported concern labels require review; "
                "absence of a label is not proof of no retraction, no linked notice or clinical currency. "
                "Observation only; cannot be used for excerpt intake or indexing.")
GENOMICS_RESOURCES = [
    {"name": "ClinVar", "url": "https://www.ncbi.nlm.nih.gov/clinvar/",
     "notice": "Submitted variant classifications and review status; conflicts may exist. Not patient-specific interpretation."},
    {"name": "ClinicalTrials.gov", "url": "https://clinicaltrials.gov/",
     "notice": "Study registry; registration does not establish safety, efficacy, approval or eligibility."},
]


def catalog():
    return [{"id": key, "label": label, "coverage": "discovery_target_not_clinically_validated"}
            for key, (label, _) in SPECIALTIES.items()]


async def discover(specialty, limit=10):
    if specialty not in SPECIALTIES or type(limit) is not int or not 1 <= limit <= 20:
        raise ValueError("Select an approved specialty and a limit of 1–20.")
    label, terms = SPECIALTIES[specialty]
    # Each term is fixed by source control; no free-form or patient text.
    query = "(" + " OR ".join(f'"{term}"[Title/Abstract]' for term in terms.split(" OR ")) + ")"
    query += " AND (systematic review[Publication Type] OR guideline[Publication Type] OR clinical trial[Publication Type] OR review[Publication Type])"
    ids = await esearch_pubmed(query, retmax=limit)
    response = await esummary_pubmed(ids)
    result = response.get("result", {})
    if response.get("error") or not isinstance(result, dict) or (ids and "result" not in response):
        raise ValueError("Malformed PubMed summary.")
    records, excluded = [], []
    for identifier in ids:
        try:
            record = publication_record(identifier, result.get(identifier))
        except ValueError as exc:
            excluded.append({"pmid": identifier, "reason": str(exc)})
            continue
        if record["status"] == "excluded_publication_type_concern":
            excluded.append({"pmid": identifier, "reason": "retraction_or_expression_of_concern"})
            continue
        records.append(record)
    return envelope("pubmed", specialty, label, query, records, excluded, NOTICE)


def publication_record(identifier, item):
    """Normalize one ESummary record consistently across discovery and recheck."""
    url = candidate_url("pubmed", identifier)
    if not isinstance(item, dict) or item.get("uid") != identifier or item.get("error"):
        raise ValueError("summary_unavailable")
    title, date, classifications = item.get("title"), item.get("pubdate", ""), item.get("pubtype", [])
    if (not isinstance(title, str) or not title.strip() or len(title) > 2000
            or not isinstance(date, str) or len(date) > 100
            or not isinstance(classifications, list) or not classifications or len(classifications) > 30
            or any(not isinstance(value, str) or not value.strip() or len(value) > 150 for value in classifications)):
        raise ValueError("malformed_summary")
    concerns = publication_type_concerns(classifications)
    record = {"id": identifier, "pmid": identifier, "title": title, "publication_date_reported": date,
              "publication_types_reported": classifications, "url": url,
              "status": "excluded_publication_type_concern" if concerns else "unreviewed_bibliographic_candidate"}
    if concerns:
        record["publication_type_concerns_reported"] = concerns
    return fingerprint(record)


async def recheck_pubmed(identifier, specialty):
    """One stored PMID, no text search, no notices inferred from absence."""
    candidate_url("pubmed", identifier)
    if specialty not in SPECIALTIES:
        raise ValueError("Unknown stored PubMed topic.")
    response = await esummary_pubmed([identifier])
    result = response.get("result")
    # If the provider supplies its UID list it must correspond exactly.
    if (response.get("error") or not isinstance(result, dict)
            or set(result) - {identifier, "uids"}
            or ("uids" in result and result["uids"] != [identifier])):
        raise ValueError("summary_unavailable")
    record = publication_record(identifier, result.get(identifier))
    return envelope("pubmed", specialty, SPECIALTIES[specialty][0],
                    "PubMed ESummary exact PMID " + identifier, [record], [], EXACT_NOTICE)


async def recheck_pubmed_notices(identifier, specialty):
    """Explicit relation-aware observation, distinct from summary-only checking."""
    result = await recheck_pubmed(identifier, specialty)
    links = linked_notices(await efetch_pubmed_xml(identifier), identifier)
    record = result["records"][0]
    if links:
        # Keep the prior fingerprint for an otherwise unchanged record when
        # no positive links are reported. Never interpret absence as clearance.
        record = fingerprint({**{k:v for k,v in record.items() if k != "metadata_sha256"},
                              "linked_publication_notices_reported": links})
    return envelope("pubmed", specialty, SPECIALTIES[specialty][0],
                    "PubMed exact PMID ESummary and EFetch citation relations " + identifier,
                    [record], [], "Source-reported citation relationships only; inspect linked originals. "
                    "No reported relation does not establish absence of a notice, clearance or clinical currency. "
                    "Observation only; no article/abstract content retained or indexed.")
