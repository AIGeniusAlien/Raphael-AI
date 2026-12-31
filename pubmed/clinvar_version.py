"""Extract only the source-reported VCV version from one bounded NCBI XML response."""
import re
from xml.parsers import expat

from pubmed.provenance import candidate_url


def expected_accession(identifier):
    candidate_url("clinvar", identifier)
    if len(identifier) > 9:
        raise ValueError("ClinVar VCV accession out of range.")
    return "VCV" + identifier.zfill(9)


def version_reported(xml, identifier):
    accession = expected_accession(identifier)
    if not isinstance(xml, bytes) or not 0 < len(xml) <= 2_000_000:
        raise ValueError("Invalid bounded ClinVar XML.")
    parser = expat.ParserCreate()
    parser.SetParamEntityParsing(expat.XML_PARAM_ENTITY_PARSING_NEVER)
    depth = nodes = 0
    versions = []

    def reject(*args):
        raise ValueError("Unsupported ClinVar XML structure.")

    def doctype(name, system_id, public_id, has_internal_subset):
        if name != "ClinVarResult-Set" or has_internal_subset:
            reject()

    def start(tag, attrs):
        nonlocal depth, nodes
        depth += 1
        nodes += 1
        if depth > 64 or nodes > 100000:
            reject()
        if depth == 1 and tag != "ClinVarResult-Set":
            reject()
        if depth == 2:
            if tag != "VariationArchive" or versions:
                reject()
            version = attrs.get("Version", "")
            if (attrs.get("Accession") != accession or attrs.get("VariationID") != identifier
                    or not re.fullmatch(r"[1-9][0-9]{0,8}", version)):
                reject()
            versions.append(accession + "." + version)
        elif tag == "VariationArchive":
            reject()

    def end(tag):
        nonlocal depth
        depth -= 1

    parser.StartElementHandler = start
    parser.EndElementHandler = end
    parser.StartDoctypeDeclHandler = doctype
    parser.EntityDeclHandler = reject
    parser.ExternalEntityRefHandler = reject
    parser.SkippedEntityHandler = reject
    try:
        parser.Parse(xml, True)
    except expat.ExpatError:
        raise ValueError("Malformed ClinVar XML.") from None
    if len(versions) != 1:
        raise ValueError("Exact ClinVar version unavailable.")
    return versions[0]
