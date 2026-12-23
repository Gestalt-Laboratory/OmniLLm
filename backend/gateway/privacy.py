"""What may count as a ``privado`` backend: decided from its URL, never from a label.

A backend is private only if its ``base_url`` host is

* a loopback address (``127.0.0.0/8``, ``::1``) or ``localhost``;
* a private or link-local address (RFC 1918, ``169.254.0.0/16``, ``fc00::/7``, ``fe80::/10``);
* listed in ``OMNILLM_PRIVATE_HOSTS`` (comma separated host names, IPs or CIDR ranges),
  for servers of the company reached by name.

Nothing is resolved over DNS: a host name that is not literally an IP is private
only if it is ``localhost`` or allowlisted (``127.evil.example`` is not loopback).

Ollama can also run models in its cloud (``gpt-oss:120b-cloud``, ``…:cloud``):
the server is local but the prompt leaves the machine, so those model names are
never private either.
"""
from __future__ import annotations

import ipaddress
import os
from typing import Iterable, Optional
from urllib.parse import urlsplit

import httpx

PRIVATE_HOSTS_ENV = "OMNILLM_PRIVATE_HOSTS"

_PRIVATE_NETWORKS = tuple(
    ipaddress.ip_network(n)
    for n in (
        "127.0.0.0/8",
        "10.0.0.0/8",
        "172.16.0.0/12",
        "192.168.0.0/16",
        "169.254.0.0/16",
        "::1/128",
        "fc00::/7",
        "fe80::/10",
    )
)

NOT_PRIVATE_HOST_MESSAGE = (
    "Un backend solo puede marcarse «privado» si su URL apunta a este equipo, a una dirección de red privada "
    "(10.x, 172.16–31.x, 192.168.x, fc00::/7, fe80::/10) o a un host incluido en OMNILLM_PRIVATE_HOSTS. "
    "«{host}» no lo es."
)


def _allowlist(extra: Optional[Iterable[str]] = None) -> list[str]:
    raw = os.environ.get(PRIVATE_HOSTS_ENV, "")
    items = [h for h in raw.split(",")]
    if extra:
        items.extend(extra)
    return [h.strip().lower().rstrip(".").strip("[]") for h in items if h and h.strip()]


def _parse_ip(host: str) -> Optional[ipaddress.IPv4Address | ipaddress.IPv6Address]:
    try:
        ip = ipaddress.ip_address(host.split("%", 1)[0])  # drop an IPv6 zone id (fe80::1%eth0)
    except ValueError:
        return None
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return ip.ipv4_mapped
    return ip


def is_private_host(host: str, *, extra_allowed: Optional[Iterable[str]] = None) -> bool:
    """True if ``host`` (a bare host name or IP literal) is under our control, as defined above."""
    clean = (host or "").strip().lower().rstrip(".").strip("[]")
    if not clean:
        return False
    allowed = _allowlist(extra_allowed)
    if clean in allowed:
        return True
    ip = _parse_ip(clean)
    if ip is None:
        return clean == "localhost"
    if any(ip in net for net in _PRIVATE_NETWORKS if net.version == ip.version):
        return True
    for entry in allowed:
        try:
            net = ipaddress.ip_network(entry, strict=False)
        except ValueError:
            continue
        if net.version == ip.version and ip in net:
            return True
    return False


def url_host(url: str) -> str:
    try:
        return urlsplit((url or "").strip()).hostname or ""
    except ValueError:
        return ""


def is_private_url(url: str, *, extra_allowed: Optional[Iterable[str]] = None) -> bool:
    """True if ``url`` is http(s) and its host is private (see :func:`is_private_host`)."""
    try:
        parts = urlsplit((url or "").strip())
        _ = parts.port  # a malformed port raises here
    except ValueError:
        return False
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return False
    return is_private_host(parts.hostname, extra_allowed=extra_allowed)


def is_cloud_model(model: str) -> bool:
    """Ollama's cloud models: the local server forwards them to ollama.com."""
    name = (model or "").strip().lower()
    return name.endswith("-cloud") or ":cloud" in name


def direct_transport(url: str) -> Optional[httpx.AsyncHTTPTransport]:
    """How to reach ``url``: directly when it is private, never through a proxy of the environment (HTTP_PROXY…) or
    of the system (Windows, macOS), which httpx also uses for 127.0.0.1 and whose exceptions it reads only in part.
    ``None`` for a public one: httpx's own choice, so a company proxy still works. An explicit transport keeps
    ``SSL_CERT_FILE``; ``trust_env=False`` would drop the company's CA along with the proxies."""
    return httpx.AsyncHTTPTransport() if is_private_url(url) else None
