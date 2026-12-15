"""External web HTTP safety: isolated client factory and SSRF/redirect IP guard.

Never share internal backend API httpx clients or credentials with public web readers.
Every initial URL and every HTTP redirect hop must resolve exclusively to public global IPs.
"""

from __future__ import annotations

import asyncio
import ipaddress
import socket
from dataclasses import dataclass
from urllib.parse import urljoin, urlsplit

import httpx

DEFAULT_WEB_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9,vi;q=0.8",
}

_BLOCKED_HOST_SUFFIXES = (
    ".localhost",
    ".local",
    ".internal",
    ".home.arpa",
)
_BLOCKED_EXACT_HOSTS = frozenset(
    {
        "localhost",
        "metadata.google.internal",
        "metadata",
        "instance-data",
    }
)
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
MAX_WEB_REDIRECTS = 5
MAX_WEB_RESPONSE_BYTES = 8 * 1024 * 1024


class UnsafeWebUrlError(ValueError):
    """Raised when a URL or redirect target points to a non-public/internal address."""


def _is_public_ip(raw_ip: str) -> bool:
    try:
        addr = ipaddress.ip_address(raw_ip)
    except ValueError:
        return False
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    return bool(
        addr.is_global
        and not addr.is_private
        and not addr.is_loopback
        and not addr.is_link_local
        and not addr.is_multicast
        and not addr.is_reserved
        and not addr.is_unspecified
    )


def _resolve_host_ips(hostname: str, port: int) -> list[str]:
    infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    ips: list[str] = []
    for info in infos:
        sockaddr = info[4]
        if sockaddr:
            ips.append(str(sockaddr[0]))
    return ips


async def validate_public_http_url(url: str) -> str:
    """Validate scheme, hostname, and all DNS-resolved IP addresses are public global IPs."""
    parsed = urlsplit(url.strip())
    if parsed.scheme not in {"http", "https"}:
        raise UnsafeWebUrlError(f"Unsupported URL scheme: {parsed.scheme!r}")
    hostname = (parsed.hostname or "").strip().rstrip(".").casefold()
    if not hostname:
        raise UnsafeWebUrlError("URL hostname is empty")
    if hostname in _BLOCKED_EXACT_HOSTS or any(
        hostname.endswith(suffix) for suffix in _BLOCKED_HOST_SUFFIXES
    ):
        raise UnsafeWebUrlError(f"Blocked internal hostname: {hostname}")

    # Direct IP literal check first (no DNS needed)
    try:
        ipaddress.ip_address(hostname)
    except ValueError:
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        try:
            ips = await asyncio.to_thread(_resolve_host_ips, hostname, port)
        except OSError as exc:
            raise UnsafeWebUrlError(f"Failed to resolve hostname {hostname}: {exc}") from exc
        if not ips:
            raise UnsafeWebUrlError(f"No IP addresses resolved for {hostname}")
        if not all(_is_public_ip(ip) for ip in ips):
            raise UnsafeWebUrlError(f"Hostname {hostname} resolved to non-public address")
    else:
        if not _is_public_ip(hostname):
            raise UnsafeWebUrlError(f"Blocked non-public IP literal: {hostname}")
    return url.strip()


def create_external_web_client(
    timeout_seconds: float = 15.0,
    *,
    max_connections: int = 16,
    max_keepalive_connections: int = 8,
) -> httpx.AsyncClient:
    """Create an isolated httpx.AsyncClient strictly for public external web fetching."""
    return httpx.AsyncClient(
        timeout=httpx.Timeout(timeout_seconds),
        follow_redirects=False,
        limits=httpx.Limits(
            max_connections=max_connections,
            max_keepalive_connections=max_keepalive_connections,
        ),
        headers=dict(DEFAULT_WEB_HEADERS),
    )


@dataclass(frozen=True)
class SafeFetchResult:
    final_url: str
    status_code: int
    media_type: str
    text: str


async def safe_fetch_html(
    client: httpx.AsyncClient,
    url: str,
    *,
    allowed_media_types: frozenset[str],
    validate_public_urls: bool = True,
    max_redirects: int = MAX_WEB_REDIRECTS,
    max_bytes: int = MAX_WEB_RESPONSE_BYTES,
) -> SafeFetchResult:
    """Fetch a public web page validating every redirect hop before following it."""
    current_url = url.strip()
    for _ in range(max_redirects + 1):
        if validate_public_urls:
            current_url = await validate_public_http_url(current_url)
        async with client.stream(
            "GET",
            current_url,
            follow_redirects=False,
            headers=DEFAULT_WEB_HEADERS,
        ) as res:
            if res.status_code in _REDIRECT_STATUSES:
                location = res.headers.get("location")
                if not location:
                    return SafeFetchResult(
                        final_url=str(res.url),
                        status_code=res.status_code,
                        media_type="",
                        text="",
                    )
                current_url = urljoin(str(res.url), location.strip())
                continue
            final_url = str(res.url)
            media_type = (
                res.headers.get("content-type", "")
                .split(";", 1)[0]
                .strip()
                .lower()
            )
            if not res.is_success or media_type not in allowed_media_types:
                return SafeFetchResult(
                    final_url=final_url,
                    status_code=res.status_code,
                    media_type=media_type,
                    text="",
                )
            chunks: list[bytes] = []
            total = 0
            async for chunk in res.aiter_bytes():
                total += len(chunk)
                if total > max_bytes:
                    chunks.append(chunk[: max(0, max_bytes - (total - len(chunk)))])
                    break
                chunks.append(chunk)
            encoding = res.encoding or "utf-8"
            decoded = b"".join(chunks).decode(encoding, errors="replace")
            return SafeFetchResult(
                final_url=final_url,
                status_code=res.status_code,
                media_type=media_type,
                text=decoded,
            )
    raise UnsafeWebUrlError(f"Too many redirects (> {max_redirects}) for {url}")
