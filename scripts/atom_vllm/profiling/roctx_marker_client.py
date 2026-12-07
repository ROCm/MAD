"""Client helper to send roctx point markers to the marker daemon from any process.

Works from outside `rtl trace` — the daemon (which IS under rtl trace) calls roctxMarkA.
Uses a connectionless Unix datagram socket — no handshake overhead per marker.

    from roctx_marker_client import roctx_mark
    roctx_mark("WARMUP_END")
"""
import os
import socket
import sys

SOCKET_PATH = os.environ.get("ROCTX_MARKER_SOCKET", "/tmp/roctx_marker.sock")


def roctx_mark(label: str):
    """Send a point marker to the roctx daemon. No-op if the daemon is not running."""
    if not os.path.exists(SOCKET_PATH):
        return
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as s:
            s.sendto(f"mark:{label}".encode(), SOCKET_PATH)
    except OSError as e:
        print(f"[roctx_marker_client] failed to send marker {label!r}: {e}",
              file=sys.stderr, flush=True)
