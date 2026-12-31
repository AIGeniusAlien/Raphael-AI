"""Bounded PubMed bibliographic discovery, explicitly separate from clinical evidence.

Catalog-only terms prevent patient queries leaving the synthetic workspace.
Results are review candidates, never evidence chunks, clinical recommendations,
or proof of license or specialty competence.
"""
from pubmed.client import esearch_pubmed, esummary_pubmed
from pubmed.specialty_catalog import SPECIALTIES
from pubmed.research_registries import fingerprint, envelope

NOTICE = ("PubMed bibliographic metadata only; no full text, source reuse permission, clinical "
          "claim verification or clinical recommendation. Review original publications before "
          "adding an independently authorized excerpt to the evidence workflow.")
EXCLUDED = {"retractedpublication", "retractionofpublication", "expressionofconcern"}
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
    if not isinstance(result, dict) or (ids and "result" not in response):
        raise ValueError("Malformed PubMed summary.")
    records, excluded = [], []
    for identifier in ids:
        item = result.get(identifier)
        if not isinstance(item, dict) or item.get("uid") != identifier:
            excluded.append({"pmid": identifier, "reason": "summary_unavailable"})
            continue
        title, date, classifications = item.get("title"), item.get("pubdate", ""), item.get("pubtype", [])
        if (not isinstance(title, str) or not title.strip() or len(title) > 2000
                or not isinstance(date, str) or len(date) > 100
                or not isinstance(classifications, list) or not classifications or len(classifications) > 30
                or any(not isinstance(value, str) or not value.strip() or len(value) > 150 for value in classifications)):
            excluded.append({"pmid": identifier, "reason": "malformed_summary"})
            continue
        if any("".join(c for c in value.casefold() if c.isalnum()) in EXCLUDED for value in classifications):
            excluded.append({"pmid": identifier, "reason": "retraction_or_expression_of_concern"})
            continue
        records.append(fingerprint({"id": identifier, "pmid": identifier, "title": title, "publication_date_reported": date,
                        "publication_types_reported": classifications,
                        "url": f"https://pubmed.ncbi.nlm.nih.gov/{identifier}/",
                        "status": "unreviewed_bibliographic_candidate"}))
    return envelope("pubmed", specialty, label, query, records, excluded, NOTICE)
