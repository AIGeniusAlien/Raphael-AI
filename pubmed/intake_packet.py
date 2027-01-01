"""Bounded offline source packets; only pending intake, never source verification."""
import json

from pubmed.source_identity import pubmed_record_identity, clinvar_record_identity, clinicaltrial_record_identity

MAX_PACKET_ITEMS = 12
MAX_PACKET_BYTES = 600_000
MAX_PACKET_WIRE_BYTES = 1_200_000


def packet_key(url):
    """Use only existing conservative direct-record identity recognition."""
    return (pubmed_record_identity(url) or clinvar_record_identity(url)
            or clinicaltrial_record_identity(url) or url)


def validate_packet(sources):
    """Check aggregate limits and one version per recognized identity per packet.

    Receipts, field validation, storage, and role/session authorization belong
    to the server intake transaction. No request or source content is fetched.
    """
    if not isinstance(sources, list) or not 1 <= len(sources) <= MAX_PACKET_ITEMS:
        raise ValueError("Supply one to twelve source versions.")
    seen = set()
    for item in sources:
        key = packet_key(item["url"])
        if key in seen:
            raise ValueError("Only one version per exact URL or recognized registry record is allowed in a packet.")
        seen.add(key)
    try:
        size = len(json.dumps(sources, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8"))
    except (ValueError, TypeError, UnicodeError):
        raise ValueError("Invalid packet encoding.") from None
    if size > MAX_PACKET_BYTES:
        raise ValueError("Packet exceeds the combined 600,000-byte limit.")
