"""Pure query identities shared by transport and receipt issuance.

Catalog values are owned by source control. These strings describe metadata
lookup operations, not clinical relevance or independent source verification.
"""


def pubmed_query(terms):
    return ("(" + " OR ".join(f'"{term}"[Title/Abstract]' for term in terms.split(" OR ")) + ")"
            " AND (systematic review[Publication Type] OR guideline[Publication Type] OR clinical trial[Publication Type] OR review[Publication Type])")


def exact_query(provider, identifier, *, version=False, notices=False):
    if provider == "clinvar" and version and not notices:
        return "ClinVar ESummary + latest VCV EFetch exact variation " + identifier
    if provider == "pubmed" and notices and not version:
        return "PubMed exact PMID ESummary and EFetch citation relations " + identifier
    if not version and not notices:
        prefixes = {"pubmed":"PubMed ESummary exact PMID ",
                    "clinvar":"ClinVar ESummary exact variation ",
                    "clinicaltrials":"ClinicalTrials.gov exact NCT "}
        if provider in prefixes:
            return prefixes[provider] + identifier
    raise ValueError("Unsupported exact metadata lookup operation.")
