"""External web HTTP safety: DNS-pinned client factory, proxy isolation, and SSRF/redirect IP guard.

Security invariants:
- Never share internal backend API httpx clients, cookies, or credentials with public web readers.
- Never honor ambient proxy environment variables (HTTP_PROXY/HTTPS_PROXY/ALL_PROXY): trust_env=False.
- Eliminate DNS rebinding TOCTOU by validating and pinning DNS resolution inside the network
  backend (`SafeAsyncNetworkBackend.connect_tcp`): TCP connects directly to the verified public IP
  literal while httpcore still upgrades TLS using the original hostname for SNI and certificate
  hostname verification.
- Every initial URL and every HTTP redirect hop must use http/https and resolve exclusively to
  public global IPs.
"""

from __future__ import annotations

import asyncio
import ipaddress
import socket
import time
import typing
from dataclasses import dataclass
from urllib.parse import urljoin, urlsplit

import httpcore
import httpx

_REAL_ASYNC_CLIENT = httpx.AsyncClient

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
    """Raised when a URL, DNS answer, or redirect target points to a non-public address."""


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
    seen: set[str] = set()
    for info in infos:
        sockaddr = info[4]
        if sockaddr:
            ip = str(sockaddr[0])
            if ip not in seen:
                seen.add(ip)
                ips.append(ip)
    return ips


def _validate_hostname_syntax(hostname: str) -> str:
    clean = hostname.strip().rstrip(".").casefold()
    if not clean:
        raise UnsafeWebUrlError("URL hostname is empty")
    if clean in _BLOCKED_EXACT_HOSTS or any(
        clean.endswith(suffix) for suffix in _BLOCKED_HOST_SUFFIXES
    ):
        raise UnsafeWebUrlError(f"Blocked internal hostname: {clean}")
    return clean


async def resolve_verified_public_ips(hostname: str, port: int) -> list[str]:
    """Resolve `hostname` ONCE and verify every returned address is a public global IP."""
    clean = _validate_hostname_syntax(hostname)
    try:
        ipaddress.ip_address(clean)
    except ValueError:
        try:
            ips = await asyncio.to_thread(_resolve_host_ips, clean, port)
        except OSError as exc:
            raise UnsafeWebUrlError(
                f"Failed to resolve hostname {clean}: {exc}"
            ) from exc
        if not ips:
            raise UnsafeWebUrlError(f"No IP addresses resolved for {clean}")
        if not all(_is_public_ip(ip) for ip in ips):
            raise UnsafeWebUrlError(
                f"Hostname {clean} resolved to non-public address"
            )
        return ips
    if not _is_public_ip(clean):
        raise UnsafeWebUrlError(f"Blocked non-public IP literal: {clean}")
    return [clean]


async def validate_public_http_url(
    url: str, *, resolve_dns: bool = True
) -> str:
    """Validate scheme, hostname, and (optionally) DNS resolution to public global IPs."""
    parsed = urlsplit(url.strip())
    if parsed.scheme not in {"http", "https"}:
        raise UnsafeWebUrlError(f"Unsupported URL scheme: {parsed.scheme!r}")
    hostname = _validate_hostname_syntax(parsed.hostname or "")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    if resolve_dns:
        await resolve_verified_public_ips(hostname, port)
    else:
        try:
            ipaddress.ip_address(hostname)
        except ValueError:
            pass
        else:
            if not _is_public_ip(hostname):
                raise UnsafeWebUrlError(f"Blocked non-public IP literal: {hostname}")
    return url.strip()


class SafeAsyncNetworkBackend(httpcore.AnyIOBackend):
    """DNS-pinning network backend that eliminates DNS-rebinding TOCTOU.

    Resolves `host` once inside `connect_tcp`, verifies EVERY resolved IP is a
    public global IP, and connects TCP sequentially across those verified IPs
    within the total connection timeout while preserving the original `host`
    for httpcore's TLS SNI & certificate check.
    """

    def __init__(self) -> None:
        super().__init__()
        self.connect_successes: int = 0
        self.connect_failures: int = 0
        self.ipv6_to_ipv4_fallbacks: int = 0

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: typing.Iterable[typing.Any] | None = None,
    ) -> httpcore.AsyncNetworkStream:
        deadline = time.monotonic() + timeout if timeout is not None else None
        verified_ips = await resolve_verified_public_ips(host, port)
        last_exc: Exception | None = None
        saw_ipv6_failure = False
        for idx, ip in enumerate(verified_ips):
            attempt_timeout = timeout
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    last_exc = httpcore.ConnectTimeout(
                        f"Timed out connecting to verified public IPs for {host}"
                    )
                    break
                # Bound each sequential attempt to a fair share of the remaining
                # total connection timeout so an unreachable/blackholed first IP
                # (e.g., IPv6 on an IPv4-only host) cannot starve subsequent IPs.
                remaining_ips = len(verified_ips) - idx
                attempt_timeout = remaining / remaining_ips
            try:
                stream = await super().connect_tcp(
                    ip,
                    port,
                    timeout=attempt_timeout,
                    local_address=local_address,
                    socket_options=socket_options,
                )
            except (OSError, httpcore.ConnectError, httpcore.ConnectTimeout) as exc:
                last_exc = exc
                if ipaddress.ip_address(ip).version == 6:
                    saw_ipv6_failure = True
                continue
            self.connect_successes += 1
            if saw_ipv6_failure and ipaddress.ip_address(ip).version == 4:
                self.ipv6_to_ipv4_fallbacks += 1
            return stream
        self.connect_failures += 1
        if last_exc is not None:
            raise last_exc
        raise UnsafeWebUrlError(f"Failed to connect to verified public IPs for {host}")


class SafeAsyncHTTPTransport(httpx.AsyncHTTPTransport):
    """External-only HTTPX transport with DNS-pinned SSRF guard, strict TLS, and no env proxies."""

    def __init__(
        self,
        *,
        limits: httpx.Limits | None = None,
        http1: bool = True,
        http2: bool = False,
        retries: int = 0,
        network_backend: httpcore.AsyncNetworkBackend | None = None,
    ) -> None:
        effective_limits = limits or httpx.Limits(
            max_connections=16, max_keepalive_connections=8
        )
        super().__init__(
            verify=True,
            trust_env=False,
            http1=http1,
            http2=http2,
            limits=effective_limits,
            proxy=None,
            retries=retries,
        )
        self.network_backend: httpcore.AsyncNetworkBackend = (
            network_backend or SafeAsyncNetworkBackend()
        )
        ssl_context = httpx.create_ssl_context(verify=True, trust_env=False)
        self._pool = httpcore.AsyncConnectionPool(
            ssl_context=ssl_context,
            max_connections=effective_limits.max_connections,
            max_keepalive_connections=effective_limits.max_keepalive_connections,
            keepalive_expiry=effective_limits.keepalive_expiry,
            http1=http1,
            http2=http2,
            retries=retries,
            network_backend=self.network_backend,
        )


def create_external_web_client(
    timeout_seconds: float = 15.0,
    *,
    max_connections: int = 16,
    max_keepalive_connections: int = 8,
    transport: httpx.AsyncBaseTransport | None = None,
) -> httpx.AsyncClient:
    """Create an isolated httpx.AsyncClient strictly for public external web fetching.

    - `trust_env=False`: ignores HTTP_PROXY / HTTPS_PROXY / ALL_PROXY / .netrc
    - `follow_redirects=False`: redirects are validated hop-by-hop in `safe_fetch_html`
    - `SafeAsyncHTTPTransport`: verifies TLS certs + pins DNS at TCP connect (no TOCTOU)
    """
    limits = httpx.Limits(
        max_connections=max_connections,
        max_keepalive_connections=max_keepalive_connections,
    )
    kwargs: dict[str, typing.Any] = {
        "timeout": httpx.Timeout(timeout_seconds),
        "follow_redirects": False,
        "trust_env": False,
        "headers": dict(DEFAULT_WEB_HEADERS),
    }
    if transport is not None:
        kwargs["transport"] = transport
    elif httpx.AsyncClient is _REAL_ASYNC_CLIENT:
        kwargs["transport"] = SafeAsyncHTTPTransport(limits=limits)
    return httpx.AsyncClient(**kwargs)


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
    uses_pinned_transport = isinstance(
        getattr(client, "_transport", None), SafeAsyncHTTPTransport
    )
    for _ in range(max_redirects + 1):
        if validate_public_urls:
            # When backed by SafeAsyncHTTPTransport, DNS resolution + IP pinning happens
            # ONCE inside connect_tcp (zero TOCTOU). Otherwise (e.g., injected mock client),
            # still validate scheme/host/DNS before issuing the hop.
            current_url = await validate_public_http_url(
                current_url, resolve_dns=not uses_pinned_transport
            )
        else:
            parsed = urlsplit(current_url)
            if parsed.scheme not in {"http", "https"}:
                raise UnsafeWebUrlError(f"Unsupported URL scheme: {parsed.scheme!r}")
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
                current_url = urljoin(current_url, location.strip())
                continue
            media_type = (
                res.headers.get("content-type", "")
                .split(";", 1)[0]
                .strip()
                .casefold()
            )
            if not (200 <= res.status_code < 300) or media_type not in allowed_media_types:
                return SafeFetchResult(
                    final_url=str(res.url),
                    status_code=res.status_code,
                    media_type=media_type,
                    text="",
                )
            chunks: list[bytes] = []
            total = 0
            async for chunk in res.aiter_bytes():
                if not chunk:
                    continue
                total += len(chunk)
                if total > max_bytes:
                    chunks.append(chunk[: max_bytes - (total - len(chunk))])
                    break
                chunks.append(chunk)
            raw = b"".join(chunks)
            encoding = res.encoding or "utf-8"
            return SafeFetchResult(
                final_url=str(res.url),
                status_code=res.status_code,
                media_type=media_type,
                text=raw.decode(encoding, errors="replace"),
            )
    raise UnsafeWebUrlError(f"Too many redirects (> {max_redirects}) for {url}")
