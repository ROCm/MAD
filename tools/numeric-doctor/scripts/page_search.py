#!/usr/bin/env python3
"""Where did these bytes come from? Search each page of a corrupted region in files (stdlib only).

    python3 scripts/page_search.py bad.bin /opt/rocm/lib <site-packages> <data dir> ...
    python3 scripts/page_search.py --page-size 2097152 bad.bin <dir>    # a huge-page source

Splits bad.bin into pages (default 4096 bytes; all-zero pages are skipped) and looks for each whole page
in every regular file under the given files/directories (symlinks are not followed). A page found in a
file means the corrupted data is a copy of that file's content (a library, code object, page cache).
No match does not mean "not foreign": another process's heap and compressed or unsearched files will not
match -- read the bytes (strings, a disassembler) and stamp your own buffers with tags instead.

Prints `PAGE <i> in <file> @ <offset>` per match; last line: PAGES_FOUND=<found>/<searched>.
"""
import argparse
import os


def pages_of(blob, size):
    return {i: blob[o:o + size] for i, o in enumerate(range(0, len(blob) - size + 1, size))
            if blob[o:o + size].strip(b'\0')}


def files_under(paths):
    for root in paths:
        if os.path.isfile(root) and not os.path.islink(root):
            yield root
        for d, _, fs in os.walk(root):
            for f in fs:
                p = os.path.join(d, f)
                if os.path.isfile(p) and not os.path.islink(p):
                    yield p


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('region', help='the corrupted bytes, raw')
    ap.add_argument('paths', nargs='+', help='files or directories to search')
    ap.add_argument('--page-size', type=int, default=4096)
    a = ap.parse_args(argv)
    pages = pages_of(open(a.region, 'rb').read(), a.page_size)
    found = set()
    for p in files_under(a.paths):
        try:
            buf = open(p, 'rb').read()
        except OSError:
            continue
        for i, pg in pages.items():
            k = buf.find(pg)
            if k >= 0:
                found.add(i)
                print('PAGE %d in %s @ %#x' % (i, p, k), flush=True)
    print('PAGES_FOUND=%d/%d' % (len(found), len(pages)))


if __name__ == '__main__':
    main()
