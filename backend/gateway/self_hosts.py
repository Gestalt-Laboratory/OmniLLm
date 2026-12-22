"""IP addresses of this machine, which LAN clients use to call the router.

The router refuses any ``Host`` header it does not know (DNS rebinding). When it listens beyond loopback, a client on
another machine calls it by one of this machine's IPs, so those are accepted on their own: nobody has to type them
into ``GatewayConfig.allowed_hosts``, which is left for names (the host name, a DNS alias). Only IP literals are
accepted this way: a rebinding page is served from a name the attacker controls, never from this machine's IP, while
names such as ``<host>.local`` can be spoofed on the LAN (mDNS, LLMNR) and stay an explicit choice.
"""

from __future__ import annotations

import ipaddress
import socket
import threading
import time
from typing import NamedTuple

import psutil

from micro_harness.local_only import is_loopback_host

_TTL = 30.0  # seconds: DHCP may change the IP while OmniLLm runs
# Interfaces other machines of the LAN can't reach the router through: listed last in what the user sees.
_VIRTUAL_PREFIXES = ("docker", "br-", "veth", "virbr", "vmnet", "vboxnet", "lxc", "lxd", "podman", "cni", "flannel",
                     "tun", "tap", "wg", "tailscale", "zt", "utun", "ppp")


class OwnAddress(NamedTuple):
    ip: str
    version: int
    virtual: bool


_lock = threading.Lock()
_cache: tuple[float, tuple[OwnAddress, ...]] = (0.0, ())


def _collect() -> tuple[OwnAddress, ...]:
    found: dict[str, OwnAddress] = {}
    try:
        interfaces = psutil.net_if_addrs()
    except Exception:  # noqa: BLE001 - no interfaces readable: only the configured names are accepted
        return ()
    for iface, addrs in interfaces.items():
        virtual = iface.lower().startswith(_VIRTUAL_PREFIXES)
        for addr in addrs:
            if addr.family not in (socket.AF_INET, socket.AF_INET6):
                continue
            try:
                ip = ipaddress.ip_address((addr.address or "").split("%", 1)[0])
            except ValueError:
                continue
            if ip.is_loopback or ip.is_unspecified or ip.is_link_local or ip.is_multicast:
                continue
            key = str(ip)
            if key not in found or (found[key].virtual and not virtual):
                found[key] = OwnAddress(key, ip.version, virtual)
    return tuple(found.values())


def _own_addresses() -> tuple[OwnAddress, ...]:
    global _cache
    now = time.monotonic()
    with _lock:
        stamp, addrs = _cache
        if addrs and now - stamp < _TTL:
            return addrs
    addrs = _collect()
    with _lock:
        _cache = (now, addrs)
    return addrs


def _rank(addr: OwnAddress) -> tuple[int, int]:
    """LAN interfaces first (192.168, 172.16/12, 10/8, other IPv4, IPv6), virtual ones (Docker, VPN) after."""
    ip = ipaddress.ip_address(addr.ip)
    if ip.version == 6:
        order = 4
    elif ip in ipaddress.ip_network("192.168.0.0/16"):
        order = 0
    elif ip in ipaddress.ip_network("172.16.0.0/12"):
        order = 1
    elif ip in ipaddress.ip_network("10.0.0.0/8"):
        order = 2
    else:
        order = 3
    return (1 if addr.virtual else 0, order)


def own_ips(listen_host: str) -> list[str]:
    """The IPs other machines can call the router by when it listens on *listen_host*, most likely first.

    Loopback: none (no other machine reaches it). ``0.0.0.0``: this machine's IPv4 addresses. ``::``: all of them.
    A specific IP: that one only."""
    host = (listen_host or "").strip().strip("[]").lower()
    if is_loopback_host(host):
        return []
    if host not in ("0.0.0.0", "::"):
        return [host]
    addrs = [a for a in _own_addresses() if host == "::" or a.version == 4]
    return [a.ip for a in sorted(addrs, key=_rank)]
