"""All-or-nothing local inventory reconciliation, not clinical validation."""


INDEX_MEMBERSHIP_SQL = (
    "SELECT f.chunk_id,s.id AS source_id,(f.title=s.title AND f.body=ch.body) AS matches "
    "FROM dev_evidence_fts f JOIN dev_evidence_chunks ch ON ch.chunk_id=f.chunk_id "
    "JOIN dev_evidence_sources s ON s.id=ch.source_id WHERE s.tenant=:t LIMIT :limit"
)


def reconcile_index(expected, rows):
    """Require one matching FTS row per approved chunk, and no others.

    The caller supplies only rows joined to stored chunks in the authorized
    tenant. Unknown/orphan FTS IDs cannot be assigned to a tenant here.
    """
    remaining = dict(expected)
    for row in rows:
        identifier = row["chunk_id"]
        if (identifier not in remaining
                or remaining[identifier] != row["source_id"]
                or row["matches"] != 1):
            raise ValueError("Unexpected, duplicate or altered index row.")
        del remaining[identifier]
    if remaining:
        raise ValueError("Missing approved index rows.")
