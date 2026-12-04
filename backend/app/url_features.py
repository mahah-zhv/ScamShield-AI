
from urllib.parse import urlsplit
import ipaddress
import re


def extract_url_features(url: str) -> dict:
    """
    Extract lexical features from a URL.

    Important:
    - Does not open or visit the URL.
    - Extracts features directly from the URL string.
    - Normalizes homepage URLs ("/" and empty path).
    - IP addresses are not counted as subdomains.
    """

    # Remove leading and trailing whitespace
    original_url = url.strip()

    # Add a default scheme only for parsing
    parse_url = original_url

    if not re.match(
        r"^[a-zA-Z][a-zA-Z0-9+.-]*://",
        parse_url
    ):
        parse_url = "http://" + parse_url

    # Parse URL
    parsed = urlsplit(parse_url)

    hostname = parsed.hostname or ""
    path = parsed.path or ""
    query = parsed.query or ""

    # Normalize homepage URLs
    # Treat "/" and an empty path as the same homepage
    if path == "/":
        path = ""

    # Check whether hostname is an IP address
    is_ip_address = 0

    try:
        ipaddress.ip_address(hostname)
        is_ip_address = 1
    except ValueError:
        pass

    # Count subdomain labels
    # Do not count IP address segments as subdomains
    if hostname and not is_ip_address:
        subdomain_label_count = max(
            len(hostname.split(".")) - 2,
            0
        )
    else:
        subdomain_label_count = 0

    # Extract URL features
    features = {

        # Basic URL features
        "url_length": len(original_url),
        "domain_length": len(hostname),

        # Protocol and IP information
        "is_https": int(parsed.scheme.lower() == "https"),
        "is_ip_address": is_ip_address,

        # Character-based features
        "digit_count": sum(
            char.isdigit() for char in original_url
        ),

        "letter_count": sum(
            char.isalpha() for char in original_url
        ),

        "dot_count": original_url.count("."),
        "hyphen_count": original_url.count("-"),
        "at_count": original_url.count("@"),
        "question_mark_count": original_url.count("?"),
        "ampersand_count": original_url.count("&"),
        "equal_count": original_url.count("="),
        "percent_count": original_url.count("%"),

        # Count slashes only in the normalized path
        "slash_count": path.count("/"),

        # Domain structure
        "subdomain_label_count": subdomain_label_count,

        # Path features
        "path_length": len(path),

        # Query features
        "query_length": len(query),

        "query_parameter_count": (
            len([
                item
                for item in query.split("&")
                if item
            ])
            if query else 0
        )
    }

    return features
