"""Conservative, offline identity matching for direct PubMed citation URLs.

This is a hold policy, not URL rewriting, redirect resolution or a claim that
arbitrary publisher, DOI, PMC or search links identify the same publication.
"""
import re
from urllib.parse import urlsplit

from pubmed.provenance import candidate_url

_DIRECT_HOST = "pubmed.ncbi.nlm.nih.gov"
_LEGACY_HOSTS = {"www.ncbi.nlm.nih.gov", "ncbi.nlm.nih.gov"}
_UNRESERVED = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~")


def _decode_unreserved(path):
    # Decode one layer of URI unreserved octets only. Keep encoded
    # separators, escapes, non-ASCII characters and nested URLs opaque.
    def substitute(match):
        value = chr(int(match.group(1), 16))
        return value if value in _UNRESERVED else match.group(0)
    return re.sub(r"%([0-9A-Fa-f]{2})", substitute, path)


def _normalized_path(path):
    # Resolve dot segments as an HTTPS browser does and conservatively group
    # redundant literal slashes; no encoded '/' or nested decoding.
    parts = []
    for part in _decode_unreserved(path).split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            if parts:
                parts.pop()
        else:
            parts.append(part)
    return "/" + "/".join(parts)


def pubmed_record_identity(url):
    """Return canonical numeric-record URL, or None if identity is not known.

    Direct one-record paths on the explicit NCBI allowlist establish the
    identity. Query and fragment do not select the direct record. A bounded
    leading-zero representation of the same positive integer is conservative
    for quarantine; no external lookup is made. Original URL is never changed.
    """
    if (not isinstance(url, str) or not 0 < len(url) <= 2048
            or any(ord(char) <= 32 or ord(char) == 127 for char in url)):
        return None
    try:
        parsed = urlsplit(url)
        host = (parsed.hostname or "").lower().rstrip(".")
        if (parsed.scheme != "https" or parsed.username is not None
                or parsed.password is not None or parsed.port not in (None, 443)):
            return None
        # Require the actual authority, not a confusing hostname spelling,
        # credential payload, custom port, or escaped redirect.
        if not re.fullmatch(r"[A-Za-z0-9.-]+(?::443)?", parsed.netloc):
            return None
    except ValueError:
        return None
    path = _normalized_path(parsed.path)
    if host == _DIRECT_HOST:
        match = re.fullmatch(r"/([0-9]{1,12})", path)
    elif host in _LEGACY_HOSTS:
        match = re.fullmatch(r"/pubmed/([0-9]{1,12})", path)
    else:
        return None
    if match is None:
        return None
    identifier = match.group(1).lstrip("0")
    if not identifier:
        return None
    return candidate_url("pubmed", identifier)
