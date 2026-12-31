"""Extract bounded NLM citation relationships, never abstract or article text."""
from xml.parsers import expat

from pubmed.provenance import candidate_url

MAX_XML_BYTES = 2_000_000
MAX_RELATIONS = 30
RELATION_TYPES = frozenset({
    "RetractionIn", "RetractionOf", "ExpressionOfConcernIn", "ExpressionOfConcernFor",
    "ErratumIn", "ErratumFor", "CorrectedandRepublishedIn", "CorrectedandRepublishedFrom",
    "RetractedandRepublishedIn", "RetractedandRepublishedFrom", "RepublishedIn",
    "RepublishedFrom", "UpdateIn", "UpdateOf",
})
ARTICLE = ("PubmedArticleSet", "PubmedArticle")
CITATION = ARTICLE + ("MedlineCitation",)
RELATIONS = CITATION + ("CommentsCorrectionsList",)
RELATION = RELATIONS + ("CommentsCorrections",)


def linked_notices(xml, identifier):
    """Accept exactly one matching journal citation and only direct typed links.

    NLM permits a relation with a citation reference but no related PMID.
    Preserve that missing identifier as null; never persist the reference text.
    The parser ignores every abstract, title, author and submission field.
    """
    candidate_url("pubmed", identifier)
    if not isinstance(xml, bytes) or not 0 < len(xml) <= MAX_XML_BYTES:
        raise ValueError("Invalid bounded citation XML.")
    parser = expat.ParserCreate()
    parser.SetParamEntityParsing(expat.XML_PARAM_ENTITY_PARSING_NEVER)
    path = []
    articles = citations = lists = nodes = 0
    source_ids, notices = [], []
    relation = None
    capture = None
    chunks = []

    def reject(*args):
        raise ValueError("Unsupported citation XML entity or structure.")

    def doctype(name, system_id, public_id, has_internal_subset):
        # NLM XML may declare an external DTD; it is never loaded.
        if name != "PubmedArticleSet" or has_internal_subset:
            reject()

    def start(tag, attrs):
        nonlocal articles, citations, lists, nodes, relation, capture, chunks
        if capture is not None:
            reject()  # Identifier elements must be plain text.
        path.append(tag)
        nodes += 1
        if len(path) > 64 or nodes > 100000:
            reject()
        p = tuple(path)
        if len(path) == 1 and p != ("PubmedArticleSet",):
            reject()
        if len(path) == 2:
            if p != ARTICLE or articles:
                reject()
            articles += 1
        if p == CITATION:
            citations += 1
            if citations != 1:
                reject()
        if p == RELATIONS:
            lists += 1
            if lists != 1:
                reject()
        if tuple(path[:-1]) == RELATIONS and p != RELATION:
            reject()
        if p == RELATION:
            kind = attrs.get("RefType")
            if not isinstance(kind, str) or not kind.strip():
                reject()
            relation = {"type":kind,"ids":[]} if kind in RELATION_TYPES else None
        if p == CITATION + ("PMID",) or (p == RELATION + ("PMID",) and relation is not None):
            capture = p
            chunks = []

    def characters(value):
        if capture is not None:
            chunks.append(value)
            if sum(map(len,chunks)) > 32:
                reject()

    def end(tag):
        nonlocal relation, capture, chunks
        p = tuple(path)
        if capture == p:
            value = "".join(chunks).strip()
            candidate_url("pubmed",value)
            if p == CITATION + ("PMID",):
                source_ids.append(value)
                if len(source_ids) != 1:
                    reject()
            else:
                if relation["ids"] or value == identifier:
                    reject()
                relation["ids"].append(value)
            capture = None
            chunks = []
        if p == RELATION and relation is not None:
            notices.append((relation["type"], relation["ids"][0] if relation["ids"] else None))
            if len(notices) > MAX_RELATIONS:
                reject()
            relation = None
        path.pop()

    parser.StartElementHandler = start
    parser.EndElementHandler = end
    parser.CharacterDataHandler = characters
    parser.StartDoctypeDeclHandler = doctype
    parser.EntityDeclHandler = reject
    parser.ExternalEntityRefHandler = reject
    parser.SkippedEntityHandler = reject
    try:
        parser.Parse(xml, True)
    except expat.ExpatError:
        raise ValueError("Malformed citation XML.") from None
    if articles != 1 or citations != 1 or source_ids != [identifier]:
        raise ValueError("Exact citation identity unavailable.")
    return [{"relation":kind,"pmid":pmid,"url":candidate_url("pubmed",pmid) if pmid else None}
            for kind,pmid in sorted(set(notices),key=lambda item:(item[0],item[1] or ""))]
