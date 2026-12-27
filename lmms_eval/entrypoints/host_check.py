"""Host name checks shared by the HTTP eval server and the Web UI server."""

import ipaddress
from typing import Optional
from urllib.parse import urlsplit


def parse_hostname(netloc: str) -> Optional[str]:
    """Return the lower-case host name of ``host[:port]``, or None if it is malformed."""
    if any(character in "/\\?#@" or character.isspace() for character in netloc):
        return None
    try:
        parsed = urlsplit(f"//{netloc}")
        parsed.port  # Raises ValueError for an invalid port.
        return parsed.hostname
    except ValueError:
        return None


def is_loopback(hostname: str) -> bool:
    """Return True for localhost and for loopback IP addresses."""
    if hostname == "localhost":
        return True
    try:
        return ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        return False
