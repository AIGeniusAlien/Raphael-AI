"""Pure trial metadata lineage policy; registry data is not clinical evidence."""
from pubmed.monitoring import compare_observation, validated_metadata
from pubmed.source_identity import clinicaltrial_record_identity


def confirmed_trial_change(original, candidate, canonical, observed_at):
    """Validate exact canonical identity, changed fingerprint and observed time."""
    identity, digest, at = validated_metadata(candidate)
    if (canonical is None or clinicaltrial_record_identity(canonical) != canonical
            or identity[0] != "clinicaltrials" or identity[2] != canonical
            or compare_observation(original, candidate) != ("metadata_changed_quarantined", observed_at)):
        raise ValueError("Invalid trial change lineage.")
    return at, digest


def trial_replacement_matches(url, provenance, canonical, floor, hashes):
    """Only exact receipt-bound canonical metadata can satisfy a recorded floor."""
    if url != canonical or provenance is None:
        return False
    try:
        identity, digest, at = validated_metadata(provenance)
        return (identity[0] == "clinicaltrials" and identity[2] == canonical
                and (at > floor or (at == floor and hashes == {digest})))
    except (ValueError, TypeError, KeyError):
        return False
