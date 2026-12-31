#!/usr/bin/env python3
"""Where did these bytes come from? Search each page of a corrupted region in files (stdlib only).

    python3 scripts/page_search.py --host-address <addr> bad.bin /opt/rocm/lib <site-packages> <data dir> ...
    python3 scripts/page_search.py --page-size 2097152 bad.bin <dir>    # a huge-page source
    python3 scripts/page_search.py --unaligned bad.bin <dir>            # also at any file offset (slow)

Splits bad.bin into host pages (default 4096 bytes; all-zero pages are skipped) and looks for each whole page
in every regular file under the given files/directories (symlinks below a given path are not followed).
--host-address is the host address of bad.bin's first byte (the host buffer's data_ptr() plus the offset of
the dump, decimal or 0x...): the pages are cut at host page boundaries, and the head and tail bytes outside
whole pages are reported, not searched. Without it, bad.bin must start on a host page boundary.

By default each file is read once, in page-size blocks at page-aligned file offsets, and each block is looked
up among the bad pages: one streaming pass that finds copies of file pages (page cache, a mapped library).
--unaligned also finds a page at any file offset (e.g. a code object copied into a heap buffer): one scan
of each file per bad page, much slower.

A page found in a file means the corrupted data is a copy of that file's content (a library, code object, page
cache). No match does not mean "not foreign": another process's heap and compressed or unsearched files will
not match -- read the bytes (strings, a disassembler) and stamp your own buffers with tags instead.

Prints `PAGE <i> in <file> @ <offset>` per match (page i starts at byte head + i * page size of bad.bin) and
`SKIP <path>: <reason>` per file or directory it could not read. A missing path is an error (exit 2); no
file searched: exit 1. Last line:
PAGES_FOUND=<found>/<searched> files=<searched> skipped=<n> head=<bytes> tail=<bytes>.
"""
import argparse
import os

BLOCK = 256                 # pages per read in the aligned search
UNALIGNED_BLOCK = 64 << 20  # bytes per read in the unaligned search


def pages_of(blob, size, address=0):
    """-> ({i: page} for the non-zero whole host pages, head bytes, tail bytes)."""
    head = min(-address % size, len(blob))
    n = (len(blob) - head) // size
    pages = {}
    for i in range(n):
        pg = blob[head + i * size:head + (i + 1) * size]
        if pg.strip(b'\0'):
            pages[i] = pg
    return pages, head, len(blob) - head - n * size


def files_under(paths, skip):
    for root in paths:
        if os.path.isfile(root):            # a path given by name is read, also through a symlink
            yield root
        elif os.path.isdir(root):
            for d, _, fs in os.walk(root, onerror=lambda e: skip(e.filename, e.strerror)):
                for f in fs:
                    p = os.path.join(d, f)
                    if os.path.isfile(p) and not os.path.islink(p):
                        yield p
        else:
            skip(root, 'not a regular file or directory')


def search_aligned(path, index, size, report):
    off = 0
    with open(path, 'rb') as f:
        while True:
            buf = f.read(size * BLOCK)
            if not buf:
                return
            for o in range(0, len(buf) - size + 1, size):
                for i in index.get(buf[o:o + size], ()):
                    report(i, off + o)
            off += len(buf)


def search_unaligned(path, pages, size, report):
    left, prev, off = dict(pages), b'', 0     # off: file offset of data[0]
    with open(path, 'rb') as f:
        while left:
            buf = f.read(UNALIGNED_BLOCK)
            if not buf:
                return
            data = prev + buf
            for i, pg in list(left.items()):
                k = data.find(pg)
                if k >= 0:
                    report(i, off + k)
                    del left[i]
            prev = data[len(data) - (size - 1):] if size > 1 else b''
            off += len(data) - len(prev)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('region', help='the corrupted bytes, raw')
    ap.add_argument('paths', nargs='+', help='files or directories to search')
    ap.add_argument('--page-size', type=int, default=4096)
    ap.add_argument('--host-address', type=lambda s: int(s, 0), default=0,
                    help="host address of the region's first byte (default: it starts on a page boundary)")
    ap.add_argument('--unaligned', action='store_true', help='also find pages at any file offset (slow)')
    a = ap.parse_args(argv)
    if a.page_size <= 0:
        ap.error('--page-size must be > 0')
    missing = [p for p in a.paths if not os.path.lexists(p)]
    if missing:
        ap.error('no such file or directory: %s' % ', '.join(missing))
    with open(a.region, 'rb') as f:
        pages, head, tail = pages_of(f.read(), a.page_size, a.host_address)
    index = {}
    for i, pg in pages.items():
        index.setdefault(pg, []).append(i)
    found, skipped, files = set(), [0], 0

    def skip(path, why):
        skipped[0] += 1
        print('SKIP %s: %s' % (path, why), flush=True)

    for p in files_under(a.paths, skip) if pages else ():
        seen = set()

        def report(i, k):
            found.add(i)
            if i not in seen:
                seen.add(i)
                print('PAGE %d in %s @ %#x' % (i, p, k), flush=True)
        try:
            if a.unaligned:
                search_unaligned(p, pages, a.page_size, report)
            else:
                search_aligned(p, index, a.page_size, report)
        except OSError as e:
            skip(p, e.strerror or str(e))
            continue
        files += 1
    print('PAGES_FOUND=%d/%d files=%d skipped=%d head=%d tail=%d' % (
        len(found), len(pages), files, skipped[0], head, tail))
    return 1 if pages and not files else 0


if __name__ == '__main__':
    raise SystemExit(main())
