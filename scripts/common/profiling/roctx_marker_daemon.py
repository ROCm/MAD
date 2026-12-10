"""Daemon that listens on a Unix datagram socket and emits roctx point markers into the RTL trace.

Must run as a child of the `rtl trace` process tree so it inherits LD_PRELOAD and the
roctx symbols resolve from the global symbol table.

The benchmark client (which runs outside `rtl trace`) sends a datagram:

    mark:<label>   — roctxMarkA(label)

Example from a benchmark script:

    from roctx_marker_client import roctx_mark
    roctx_mark("WARMUP_END")

The daemon is started/stopped automatically by the run script when profiling is active.
"""
import ctypes
import os
import signal
import socket
import sys

SOCKET_PATH = os.environ.get("ROCTX_MARKER_SOCKET", "/tmp/roctx_marker.sock")
READY_PATH = SOCKET_PATH + ".ready"


def _load_roctx_mark():
    lib = ctypes.CDLL(None)
    if not hasattr(lib, "roctxMarkA"):
        return None
    mark = lib.roctxMarkA
    mark.argtypes = [ctypes.c_char_p]
    mark.restype = None
    return mark


def _cleanup(sock):
    sock.close()
    for path in (SOCKET_PATH, READY_PATH):
        try:
            os.unlink(path)
        except OSError:
            pass


def main():
    mark = _load_roctx_mark()
    if mark is None:
        print("[roctx_marker_daemon] roctxMarkA not visible (not under rtl trace?); exiting",
              file=sys.stderr, flush=True)
        sys.exit(1)

    # Initialize a HIP context so the roctx shim can write markers to the trace DB.
    # Using ctypes instead of torch avoids allocating GPU memory in the daemon.
    libhip = ctypes.CDLL("libamdhip64.so")
    libhip.hipInit(0)
    ptr = ctypes.c_void_p()
    libhip.hipMalloc(ctypes.byref(ptr), 0)
    libhip.hipFree(ptr)

    if os.path.exists(SOCKET_PATH):
        os.unlink(SOCKET_PATH)

    sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    sock.bind(SOCKET_PATH)

    with open(READY_PATH, "w"):
        pass
    print(f"[roctx_marker_daemon] listening on {SOCKET_PATH}", file=sys.stderr, flush=True)

    def _on_signal(signum, _frame):
        _cleanup(sock)
        sys.exit(0)

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    try:
        while True:
            data = sock.recv(4096)
            if not data:
                continue
            cmd = data.decode("utf-8", errors="replace").strip()
            if cmd.startswith("mark:"):
                label = cmd[5:]
                if not label:
                    print("[roctx_marker_daemon] empty label, skipping",
                          file=sys.stderr, flush=True)
                    continue
                mark(label.encode())
                print(f"[roctx_marker_daemon] mark: {label}",
                      file=sys.stderr, flush=True)
            else:
                print(f"[roctx_marker_daemon] unknown command: {cmd!r}",
                      file=sys.stderr, flush=True)
    except Exception as e:
        print(f"[roctx_marker_daemon] error: {e}", file=sys.stderr, flush=True)
    finally:
        _cleanup(sock)


if __name__ == "__main__":
    main()
