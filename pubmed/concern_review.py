"""Local review policy for a recorded positive PubMed metadata observation.

A separate account attestation documents follow-up only. It cannot clear the
hold, establish clinical independence, or make evidence available for retrieval.
"""
from pubmed.monitoring import compare_observation, validated_metadata
from pubmed.provenance import publication_safety_concern

DISPOSITIONS = (
    "hold_supported",
    "insufficient_information_keep_hold",
    "further_authorized_review_needed",
)
MAX_REVIEWS_PER_CONCERN = 10


def positive_quarantine(original, observation, version_sha256, url):
    """Validate lineage before treating a stored observation as a concern."""
    snapshot = observation["snapshot"]
    identity, _, _ = validated_metadata(snapshot)
    outcome, observed_at = compare_observation(original, snapshot)
    if (identity[0] != "pubmed" or identity[2] != url
            or observation["version_sha256"] != version_sha256
            or observation["outcome"] != outcome or outcome != "metadata_changed_quarantined"
            or observation["observed_at"] != observed_at):
        raise ValueError("Inconsistent PubMed quarantine lineage.")
    return publication_safety_concern(snapshot["record"])


def independent_account(actor_id, recorder_id, source_creator_id, source_reviewer_id, prior_approvers=()):
    """A distinct account from everyone responsible for the recorded source."""
    participants = (recorder_id, source_creator_id, source_reviewer_id, *prior_approvers)
    return (type(actor_id) is int and actor_id > 0
            and all(type(value) is int and value > 0 for value in participants)
            and actor_id not in participants)


def exact_review_binding(observation, version_sha256, snapshot_sha256):
    """No disposition may be applied to a different version or observation."""
    return (observation["version_sha256"] == version_sha256
            and observation["snapshot_sha256"] == snapshot_sha256)
