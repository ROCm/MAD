#!/usr/bin/env python3
"""
Parse vLLM benchmark log file and save results to CSV.
Extracts: Concurrency, Input tokens, Output tokens, Total Token throughput (tok/s)
For each configuration, takes the MAX Total Token throughput across all iterations.
With PERF_LATENCY_METRICS=1, perf.csv also gets that iteration's latency and
per-node/per-user throughput, and the KV-bounded max batch per shape (--kv-logs).

Log format (from benchmark_xPyD.sh):
  [RUNNING] prompts <N> isl <ISL> osl <OSL> con <CON> (timeout <T>s)
  ============ Serving Benchmark Result ============
  Total token throughput (tok/s):          <VALUE>
"""

import os
import re
import sys
import csv
from pathlib import Path
from typing import Dict, Tuple
from collections import defaultdict


def parse_benchmark_log(log_file: str) -> Dict[Tuple[int, int, int], Dict]:
    """Parse benchmark log file and extract results, keeping max throughput per configuration.

    The log is read cell by cell. Each cell starts with a [RUNNING] line from
    benchmark_xPyD.sh or benchmark_long_context.sh and owns the text up to the next one, so a cell's result is the
    "Serving Benchmark Result" block inside its own text. A cell that printed none (it hit the
    harness timeout and logged [STALL], or `vllm bench serve` itself failed, e.g. its warmup
    got an error from a dead server) is recorded as a failed cell instead of disappearing, and
    a result is never filed under another cell's concurrency. Reading the header before each
    result block did both of those wrong, and dropped the first cell of every sweep.
    """
    results = defaultdict(lambda: {'concurrency': None, 'input_tokens': None,
                                    'output_tokens': None, 'max_throughput': 0.0,
                                    'failed': 0, 'stalled': False, 'no_result': False,
                                    'latency': {}})

    with open(log_file, 'r') as f:
        content = f.read()

    # Find the start of the first iteration (ignore warmup)
    first_iter_match = re.search(r'Running the benchserving script for iter: 1', content)
    if not first_iter_match:
        print("Warning: No iteration 1 found. Processing entire file.")
        start_pos = 0
    else:
        start_pos = first_iter_match.start()

    # Process only from first iteration onwards
    content = content[start_pos:]

    # Two header forms, one per harness:
    #   benchmark_xPyD.sh:          [RUNNING] prompts <N> isl <ISL> osl <OSL> con <CON> (timeout <T>s)
    #   benchmark_long_context.sh:  [RUNNING] isl=<ISL> osl=<OSL> con=<CON> warmups=<W> prompts=<N> ...
    headers = sorted(
        [(m.start(), m.end(), m.group(1), m.group(2), m.group(3)) for m in re.finditer(
            r'\[RUNNING\]\s+prompts\s+\d+\s+isl\s+(\d+)\s+osl\s+(\d+)\s+con\s+(\d+)', content)]
        + [(m.start(), m.end(), m.group(1), m.group(2), m.group(3)) for m in re.finditer(
            r'\[RUNNING\]\s+isl=(\d+)\s+osl=(\d+)\s+con=(\d+)', content)])

    for n, (_, header_end, isl, osl, con) in enumerate(headers):
        end = headers[n + 1][0] if n + 1 < len(headers) else len(content)
        cell = content[header_end:end]
        isl, osl, con = int(isl), int(osl), int(con)

        config_key = (isl, osl, con)
        data = results[config_key]
        data['concurrency'] = con
        data['input_tokens'] = isl
        data['output_tokens'] = osl

        if re.search(r'\[STALL\]', cell):
            data['stalled'] = True
        if '============ Serving Benchmark Result ============' not in cell:
            data['no_result'] = True
            continue

        # Extract Total token throughput (tok/s) from the cell's result block
        throughput_match = re.search(r'Total token throughput \(tok/s\):\s+([\d.]+)', cell)
        if not throughput_match:
            data['no_result'] = True
            continue
        throughput = float(throughput_match.group(1))
        failed_match = re.search(r'Failed requests:\s+([\d,]+)', cell)
        if failed_match:
            data['failed'] = max(data['failed'], int(failed_match.group(1).replace(',', '')))

        # Keep the maximum throughput, and the latency measured in that same iteration
        if throughput > data['max_throughput']:
            data['max_throughput'] = throughput
            data['latency'] = _cell_latency(cell)

    return results


# The other figures of a `vllm bench serve` result block, by the key they are kept under.
_LATENCY_FIELDS = {
    'output_tput': r'Output token throughput \(tok/s\):\s+([\d.]+)',
    'ttft_p50': r'Median TTFT \(ms\):\s+([\d.]+)',
    'tpot_p50': r'Median TPOT \(ms\):\s+([\d.]+)',
    'itl_p50': r'Median ITL \(ms\):\s+([\d.]+)',
}


def _cell_latency(cell: str) -> Dict[str, float]:
    """The figures in _LATENCY_FIELDS that this cell's result block printed."""
    out = {}
    for key, pattern in _LATENCY_FIELDS.items():
        m = re.search(pattern, cell)
        if m:
            out[key] = float(m.group(1))
    return out


def latency_rows(data: Dict, nnodes: int):
    """(performance, metric) rows for one cell beyond its total throughput: total tok/s per
    node, output tok/s, output tok/s per user (1000 / median TPOT), and median TTFT, ITL and
    TPOT. Figures the result block did not print are left out."""
    lat = data.get('latency') or {}
    shape = f"isl={data['input_tokens']} osl={data['output_tokens']} con={data['concurrency']}"
    rows = []
    if data['max_throughput'] > 0 and nnodes > 0:
        rows.append((data['max_throughput'] / nnodes, f"tok/s/node ({shape})"))
    if 'output_tput' in lat:
        rows.append((lat['output_tput'], f"tok/s output ({shape})"))
    if lat.get('tpot_p50'):
        rows.append((1000.0 / lat['tpot_p50'], f"tok/s/user 1000/TPOT p50 ({shape})"))
    for key, label in (('ttft_p50', 'TTFT'), ('itl_p50', 'ITL'), ('tpot_p50', 'TPOT')):
        if key in lat:
            rows.append((lat[key], f"ms {label} p50 ({shape})"))
    return rows


def parse_kv_capacity(log_files):
    """KV-cache capacity in tokens of each engine in the given server logs.

    vLLM logs "GPU KV cache size: <N> tokens" once per engine core: once for a TP instance,
    once per DP rank on the wideEP path. Returns the list of N, one per engine."""
    sizes = []
    for path in log_files:
        try:
            with open(path, errors='replace') as f:
                for line in f:
                    m = re.search(r'GPU KV cache size:\s+([\d,]+)\s+tokens', line)
                    if m:
                        sizes.append(int(m.group(1).replace(',', '')))
        except OSError:
            continue
    return sizes


def kv_max_batch_rows(results: Dict, engine_tokens):
    """(performance, metric) rows: per ISL/OSL shape, how many requests of that shape the
    engines' KV caches hold at once. A request needs isl+osl tokens on one engine, so each
    engine fits floor(capacity / (isl+osl)) and the pool fits their sum."""
    rows = []
    if not engine_tokens:
        return rows
    for isl, osl in sorted({(k[0], k[1]) for k in results}):
        n = sum(t // (isl + osl) for t in engine_tokens)
        rows.append((float(n), f"requests KV-bounded max batch (isl={isl} osl={osl}; "
                               f"{len(engine_tokens)} decode engine(s), {sum(engine_tokens)} KV tokens)"))
    return rows


def cell_failed(data: Dict) -> bool:
    """A sweep cell failed if it stalled, printed no result, lost any request, or measured no
    throughput."""
    return data['stalled'] or data['no_result'] or data['failed'] > 0 or data['max_throughput'] <= 0


def save_to_csv(results: Dict[Tuple[int, int, int], Dict], output_file: str):
    """Save results to CSV file with specified columns."""
    if not results:
        print("No results to save.")
        return

    fieldnames = ['Concurrency', 'Input tokens', 'Output tokens', 'Total Token throughput (tok/s)']

    with open(output_file, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        # Sort by concurrency, then input tokens, then output tokens
        for (input_tokens, output_tokens, concurrency), data in sorted(results.items(),
                                                                         key=lambda x: (x[0][2], x[0][0], x[0][1])):
            row = {
                'Concurrency': data['concurrency'],
                'Input tokens': data['input_tokens'],
                'Output tokens': data['output_tokens'],
                'Total Token throughput (tok/s)': f"{data['max_throughput']:.2f}"
            }
            writer.writerow(row)

    print(f"Saved {len(results)} benchmark configurations to {output_file}")


def _workload_config_columns():
    """Descriptive columns naming the shape the benchmark ran at.

    These are workload CONFIGURATION, not run metadata: madengine knows where a job
    ran (nodes, GPUs, image, launcher) but not the parallelism the workload chose.
    Path A's run_vllm.py carries the same kind of columns (tp, dtype, bs), so a
    narrow CSV is the right home for them — unlike the topology fields that used to
    be hand-written into deployment_type, which madengine owns.

    Only non-empty values are emitted, so a launcher that does not set them produces
    no stray columns.
    """
    import os
    cols = {}
    # EP_TP_SIZE is the TP degree inside each wideEP DP rank. It says nothing about
    # the TP path, whose degree lives in the model's tp: flags, so leave it empty there.
    tp = os.environ.get('EP_TP_SIZE') if os.environ.get('WIDE_EP') == '1' else None
    pp = os.environ.get('PP_SIZE')
    if tp:
        cols['tp'] = tp
    if pp:
        cols['pp'] = pp
    if os.environ.get('ENABLE_EP') == '1' or os.environ.get('WIDE_EP') == '1':
        cols['ep_backend'] = (
            os.environ.get('ALL2ALL_BACKEND')
            or os.environ.get('VLLM_ALL2ALL_BACKEND')
            or 'enabled'
        )
    xP, yD = os.environ.get('xP'), os.environ.get('yD')
    if xP and yD and yD != '0':
        cols['prefill_decode'] = f'{xP}P{yD}D'
    return cols


def _get_run_metadata(pipeline: str = "vllm"):
    """Collect run metadata from environment variables (LEGACY full-schema path).

    Only used by save_perf_csv(narrow=False), i.e. by model cards that do not declare
    `multiple_results` and whose CSV madengine reads directly with no metadata to
    merge. Cards on the narrow contract get all of this from madengine instead, which
    is authoritative; prefer migrating rather than extending this function.

    Two launchers share this parser, and they describe their topology differently:

      * vllm_dissag  -> disaggregated, xP prefill + yD decode nodes.
      * vllm_multinode -> COLOCATED, one instance spanning NNODES nodes. It exports
        xP=1 yD=0 purely so the shared benchmark log filenames stay unique.

    Deriving the topology from xP/yD is therefore only valid for the disagg path;
    on the colocated path it reported a 2-node/16-GPU run as `disagg_1P0D` with
    1 node and 8 GPUs. NNODES is exported by both launchers and is authoritative,
    and a launcher whose shape is not "xP prefill + yD decode" states its own
    deployment_type/tags via PERF_DEPLOYMENT_TYPE / PERF_TAGS.
    """
    import os
    xP = os.environ.get('xP', '1')
    yD = os.environ.get('yD', '1')
    run_mori = os.environ.get('RUN_MORI', '0')
    run_deepep = os.environ.get('RUN_DEEPEP', '0')
    gpus = os.environ.get('GPUS_PER_NODE', '')   # the launcher's, from the run's platform

    # Determine backend tag: the EP backend the run resolved (vllm_disagg.sh exports WIDE_EP and
    # EP_BACKEND), so a wide-EP run named by WIDE_EP=1 alone is not labelled nixl.
    wide_ep = os.environ.get('WIDE_EP', '0')
    ep_backend = os.environ.get('EP_BACKEND', '')
    if run_mori == '1' or (wide_ep == '1' and ep_backend == 'mori'):
        backend = 'mori'
    elif run_deepep == '1' or (wide_ep == '1' and ep_backend == 'deepep'):
        backend = 'deepep'
    else:
        backend = 'nixl'

    def _as_int(value, default):
        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    gpus_per_node = _as_int(gpus, None)            # unknown: recorded as unknown, not guessed
    nnodes = _as_int(os.environ.get('NNODES'), _as_int(xP, 1) + _as_int(yD, 1))

    return {
        'pipeline': pipeline,
        'deployment_type': os.environ.get('PERF_DEPLOYMENT_TYPE') or f'disagg_{xP}P{yD}D',
        'tags': os.environ.get('PERF_TAGS') or f'{pipeline}_disagg,{backend}',
        'n_gpus': str(nnodes * gpus_per_node) if gpus_per_node else '',
        'nnodes': str(nnodes),
        'gpus_per_node': str(gpus_per_node) if gpus_per_node else '',
        'docker_image': os.environ.get('DOCKER_IMAGE_NAME', ''),
        'machine_name': os.environ.get('SLURM_JOB_NODELIST', ''),
        'launcher': 'slurm_multi',
        'gpu_architecture': os.environ.get('PERF_GPU_ARCH', ''),   # the detected GPU (launcher); unknown stays unknown
    }


def parse_niah_log(log_file: str) -> Dict[int, Dict]:
    """Parse NIAH benchmark log file and extract retrieval results per context length.

    Scans the summary lines emitted by benchmark_niah.py, one per context length (anything
    between max= and (n=, such as decoys= and a verdict, is tolerated):
      words=  2000  mean=10.0/10  min=10  max=10  decoys=0.0  RETRIEVAL  (n=3)
      words=  2000  mean=9.5/10  min=9  max=10  (n=2)  [1 timeout/err excluded]
      words=  2000  NO-RESULT (3/3 timed out or errored ...)
    Returns {n_words: {'mean', 'min', 'max', 'n', 'errors', 'no_result'}}. A length whose
    every request errored has a NO-RESULT entry rather than no entry, so it cannot pass by
    being absent; `errors` counts requests that timed out or errored, which the mean excludes.
    """
    results = {}
    with open(log_file, 'r') as f:
        for line in f:
            # Anything between max= and (n=) is tolerated: the scorer has grown
            # decoys= and a verdict since this was written, and requiring (n=
            # to sit directly after max= made the regex match nothing at all.
            m = re.search(
                r'words=\s*(\d+)\s+mean=([\d.]+)/10\s+min=(\d+)\s+max=(\d+)\b.*?\(n=(\d+)\)',
                line
            )
            if m:
                excluded = re.search(r'\[(\d+) timeout/err excluded\]', line)
                results[int(m.group(1))] = {
                    'mean': float(m.group(2)),
                    'min': int(m.group(3)),
                    'max': int(m.group(4)),
                    'n': int(m.group(5)),
                    'errors': int(excluded.group(1)) if excluded else 0,
                    'no_result': False,
                }
                continue
            m = re.search(r'words=\s*(\d+)\s+NO-RESULT\s+\((\d+)/(\d+)', line)
            if m:
                results[int(m.group(1))] = {
                    'mean': 0.0, 'min': 0, 'max': 0, 'n': int(m.group(3)),
                    'errors': int(m.group(2)), 'no_result': True,
                }
    return results


def parse_accuracy_log(log_file: str) -> Dict[str, Dict]:
    """Per-task-set summaries of benchmark_accuracy.py:
      ACCURACY task=<set> score=<s> correct=<c> n=<n> errors=<e>
    Returns {set: {'score', 'correct', 'n', 'errors'}}."""
    out = {}
    with open(log_file) as f:
        for line in f:
            m = re.search(r'ACCURACY task=(\S+) score=([\d.]+) correct=(\d+) n=(\d+) errors=(\d+)', line)
            if m:
                out[m.group(1)] = {'score': float(m.group(2)), 'correct': int(m.group(3)),
                                   'n': int(m.group(4)), 'errors': int(m.group(5))}
    return out


def save_accuracy_perf_csv(results: Dict[str, Dict], output_file: str, model_name: str = "",
                           pipeline: str = "vllm"):
    """One perf.csv row per task set: the score (0..1). A set whose requests failed, or that had
    no items, is FAILURE -- a low score is a measurement, not a failure."""
    if not results:
        print("No accuracy results to save to perf.csv.")
        return
    meta = _get_run_metadata(pipeline)
    with open(output_file, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=PERF_CSV_FIELDNAMES)
        writer.writeheader()
        for name in sorted(results):
            d = results[name]
            row = {f: '' for f in PERF_CSV_FIELDNAMES}
            row.update(meta)
            row.update({'model': model_name, 'performance': f"{d['score']:.4f}",
                        'metric': f"accuracy (task={name} n={d['n']})",
                        'status': 'FAILURE' if d['errors'] or not d['n'] else 'SUCCESS'})
            writer.writerow({k: row.get(k, '') for k in PERF_CSV_FIELDNAMES})
    print(f"Saved {len(results)} accuracy rows to perf.csv: {output_file}")


def parse_embeddings_log(log_file: str) -> Dict[int, Dict]:
    """benchmark_embeddings.py summaries, by concurrency:
      EMBEDDINGS concurrency=<c> requests_per_s=<r> inputs_per_s=<i> p50_ms=<a> p99_ms=<b> n=<n> errors=<e>"""
    out = {}
    pat = (r'EMBEDDINGS concurrency=(\d+) requests_per_s=([\d.]+) inputs_per_s=([\d.]+) '
           r'p50_ms=([\d.]+) p99_ms=([\d.]+) n=(\d+) errors=(\d+)')
    with open(log_file) as f:
        for line in f:
            m = re.search(pat, line)
            if m:
                c, rps, ips, p50, p99, n, e = m.groups()
                out[int(c)] = {'requests_per_s': float(rps), 'inputs_per_s': float(ips), 'p50_ms': float(p50),
                               'p99_ms': float(p99), 'n': int(n), 'errors': int(e)}
    return out


def save_embeddings_perf_csv(results: Dict[int, Dict], output_file: str, model_name: str = "",
                             pipeline: str = "vllm"):
    """One perf.csv row per concurrency: inputs embedded per second; FAILURE when requests failed."""
    if not results:
        print("No embeddings results to save to perf.csv.")
        return
    meta = _get_run_metadata(pipeline)
    with open(output_file, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=PERF_CSV_FIELDNAMES)
        writer.writeheader()
        for c in sorted(results):
            d = results[c]
            row = {k: '' for k in PERF_CSV_FIELDNAMES}
            row.update(meta)
            row.update({'model': model_name, 'performance': f"{d['inputs_per_s']:.1f}",
                        'metric': f"embeddings inputs/s (concurrency={c} p50_ms={d['p50_ms']:.0f} "
                                  f"p99_ms={d['p99_ms']:.0f})",
                        'status': 'FAILURE' if d['errors'] or not d['n'] else 'SUCCESS'})
            writer.writerow({k: row.get(k, '') for k in PERF_CSV_FIELDNAMES})
    print(f"Saved {len(results)} embeddings rows to perf.csv: {output_file}")


def parse_lora_log(log_file: str) -> Dict[int, Dict]:
    """benchmark_lora.py summaries, by concurrency."""
    out = {}
    pat = (r'LORA adapters=(\d+) concurrency=(\d+) requests_per_s=([\d.]+) p50_ms=([\d.]+) '
           r'p99_ms=([\d.]+) n=(\d+) errors=(\d+)')
    with open(log_file) as f:
        for line in f:
            m = re.search(pat, line)
            if m:
                k, c, rps, p50, p99, n, e = m.groups()
                out[int(c)] = {'adapters': int(k), 'requests_per_s': float(rps), 'p50_ms': float(p50),
                               'p99_ms': float(p99), 'n': int(n), 'errors': int(e)}
    return out


def save_lora_perf_csv(results: Dict[int, Dict], output_file: str, model_name: str = "", pipeline: str = "vllm"):
    """One perf.csv row per concurrency: requests/s over the adapters; FAILURE when requests failed."""
    if not results:
        print("No LoRA results to save to perf.csv.")
        return
    meta = _get_run_metadata(pipeline)
    with open(output_file, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=PERF_CSV_FIELDNAMES)
        writer.writeheader()
        for c in sorted(results):
            d = results[c]
            row = {k: '' for k in PERF_CSV_FIELDNAMES}
            row.update(meta)
            row.update({'model': model_name, 'performance': f"{d['requests_per_s']:.2f}",
                        'metric': f"lora requests/s (adapters={d['adapters']} concurrency={c} "
                                  f"p50_ms={d['p50_ms']:.0f} p99_ms={d['p99_ms']:.0f})",
                        'status': 'FAILURE' if d['errors'] or not d['n'] else 'SUCCESS'})
            writer.writerow({k: row.get(k, '') for k in PERF_CSV_FIELDNAMES})
    print(f"Saved {len(results)} LoRA rows to perf.csv: {output_file}")


def niah_length_failed(data: Dict) -> bool:
    """A context length failed if any of its requests timed out or errored. A low retrieval
    score is a measurement, not a failure."""
    return data['no_result'] or data['errors'] > 0


def _open_perf_csv(output_file: str, fieldnames):
    """Open perf.csv for writing, appending to an existing file of the same shape.

    BENCH=validate runs NIAH and then the concurrency sweep in one allocation, and
    both write this path. Truncating would leave only whichever ran last (
    lost all six NIAH rows to the sweep that followed it). Append instead, writing
    the header only when creating the file. A file with a different header is
    replaced rather than corrupted.
    """
    exists = os.path.isfile(output_file) and os.path.getsize(output_file) > 0
    if exists:
        with open(output_file, newline='') as f:
            first = f.readline().strip()
        if first != ','.join(fieldnames):
            exists = False
    f = open(output_file, 'a' if exists else 'w', newline='')
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    if not exists:
        writer.writeheader()
    return f, writer


def save_niah_perf_csv(results: Dict[int, Dict], output_file: str,
                       model_name: str = "", pipeline: str = "vllm"):
    """Save NIAH results in madengine perf.csv format (one row per context length)."""
    if not results:
        print("No NIAH results to save to perf.csv.")
        return

    meta = _get_run_metadata(pipeline)

    fieldnames = [
        'model', 'n_gpus', 'nnodes', 'gpus_per_node', 'training_precision',
        'pipeline', 'args', 'tags', 'docker_file', 'base_docker', 'docker_sha',
        'docker_image', 'git_commit', 'machine_name', 'deployment_type', 'launcher',
        'gpu_architecture', 'performance', 'metric', 'relative_change', 'status',
        'build_duration', 'test_duration', 'dataname', 'data_provider_type',
        'data_size', 'data_download_duration', 'build_number',
        'additional_docker_run_options',
    ]

    f, writer = _open_perf_csv(output_file, fieldnames)
    with f:
        for n_words in sorted(results.keys()):
            data = results[n_words]
            row = {
                'model': model_name,
                'performance': f"{data['mean']:.1f}",
                'metric': f"retrieval/10 (niah words={n_words} seeds={data['n']})",
                'status': 'FAILURE' if niah_length_failed(data) else 'SUCCESS',
            }
            row.update(meta)
            writer.writerow(row)

    print(f"Saved {len(results)} NIAH rows to perf.csv: {output_file}")


# The full (legacy) madengine perf.csv schema.
PERF_CSV_FIELDNAMES = [
    'model', 'n_gpus', 'nnodes', 'gpus_per_node', 'training_precision',
    'pipeline', 'args', 'tags', 'docker_file', 'base_docker', 'docker_sha',
    'docker_image', 'git_commit', 'machine_name', 'deployment_type', 'launcher',
    'gpu_architecture', 'performance', 'metric', 'relative_change', 'status',
    'build_duration', 'test_duration', 'dataname', 'data_provider_type',
    'data_size', 'data_download_duration', 'build_number',
    'additional_docker_run_options',
]


def save_perf_csv(results: Dict[Tuple[int, int, int], Dict], output_file: str,
                  model_name: str = "", pipeline: str = "vllm", narrow: bool = False,
                  kv_logs=None):
    """Save throughput results for madengine.

    Two schemas, selected by `narrow`:

    * narrow=True  -- the preferred contract. The workload reports only what it
      measured and madengine merges in the run metadata it already owns, via the
      model card's `multiple_results` declaration. Same contract as the templated
      launchers, so rows from different launchers stay comparable.
    * narrow=False -- legacy, and still the default. Writes the full 29-column
      perf.csv with metadata assembled from the environment by _get_run_metadata().
      With PERF_LATENCY_METRICS=1 each cell also gets latency_rows() (same status as its
      throughput row), and kv_logs (decode server logs) add kv_max_batch_rows().
      Required by the disagg model cards that do NOT declare `multiple_results`:
      madengine reads their CSV directly from a conventional path, with no metadata
      to merge, so a narrow CSV there would lose every descriptive column.

    To migrate a model: declare `multiple_results` on its card and pass --narrow.
    """
    if not results:
        print("No results to save to perf.csv.")
        return

    if narrow:
        config_cols = _workload_config_columns()
        fieldnames = (['model', 'benchmark', 'inp', 'out', 'max_concurrency',
                       'performance', 'metric'] + list(config_cols))
        f, writer = _open_perf_csv(output_file, fieldnames)   # appends after a NIAH run (BENCH=validate)
        with f:
            for (input_tokens, output_tokens, concurrency), data in sorted(
                results.items(), key=lambda x: (x[0][2], x[0][0], x[0][1])
            ):
                row = {
                    'model': model_name,
                    'benchmark': 'throughput_sweep',
                    'inp': data['input_tokens'],
                    'out': data['output_tokens'],
                    'max_concurrency': data['concurrency'],
                    'performance': f"{data['max_throughput']:.2f}",
                    'metric': 'tok/s',
                }
                row.update(config_cols)
                writer.writerow(row)
        print(f"Saved {len(results)} rows (narrow schema) to {output_file}")
        return

    meta = _get_run_metadata(pipeline)
    import os
    extra = os.environ.get('PERF_LATENCY_METRICS') == '1'
    nnodes = int(meta['nnodes'])

    fieldnames = PERF_CSV_FIELDNAMES

    f, writer = _open_perf_csv(output_file, fieldnames)
    with f:
        for (input_tokens, output_tokens, concurrency), data in sorted(
            results.items(), key=lambda x: (x[0][2], x[0][0], x[0][1])
        ):
            row = {
                'model': model_name,
                'performance': f"{data['max_throughput']:.2f}",
                'metric': f"tok/s (isl={data['input_tokens']} osl={data['output_tokens']} con={data['concurrency']})",
                'status': 'FAILURE' if cell_failed(data) else 'SUCCESS',
            }
            row.update(meta)
            writer.writerow(row)
            if extra:
                for performance, metric in latency_rows(data, nnodes):
                    row = {'model': model_name, 'performance': f"{performance:.2f}",
                           'metric': metric, 'status': 'FAILURE' if cell_failed(data) else 'SUCCESS'}
                    row.update(meta)
                    writer.writerow(row)
        if extra and kv_logs:
            for performance, metric in kv_max_batch_rows(results, parse_kv_capacity(kv_logs)):
                row = {'model': model_name, 'performance': f"{performance:.0f}",
                       'metric': metric, 'status': 'SUCCESS'}
                row.update(meta)
                writer.writerow(row)

    print(f"Saved {len(results)} rows to perf.csv: {output_file}")


def agentic_perf_rows(json_path: str):
    """(performance, metric, status) rows for one agentic aggregate JSON.

    The agentic replay (scripts/common/agentic_lib.sh) writes an aggregate JSON and no
    perf.csv, so madengine collected nothing from a run that had measured throughput,
    latency and cache hit rate ("0 perf files, 0 successful, 0 failed").
    Values are read as the JSON states them. Status follows the replay's own validator
    (validate_agentic_result.sh): FAILURE when nothing succeeded, when the error rate is
    above AGENTIC_MAX_ERROR_RATE (default 0.10), or when the run marked itself invalid.
    """
    import json
    import os
    with open(json_path) as f:
        d = json.load(f)
    # <workload>/agentic_*.json, or <workload>/conc<N>/agentic_*.json for a
    # concurrency sweep (benchmark_agentic_suite.sh): name the row by both.
    result_dir = os.path.dirname(os.path.abspath(json_path))
    workload = os.path.basename(result_dir)
    if re.fullmatch(r'conc\d+', workload):
        workload = f"{os.path.basename(os.path.dirname(result_dir))} {workload}"
    rm = d.get('request_metrics') or {}
    lat = rm.get('latency') or {}
    tput = rm.get('throughput') or {}
    # Counted as validate_agentic_result.sh counts them: with request_accounting, the
    # error rate is over measured requests only (profiled + error-dropped); warmup
    # records are dropped on purpose and records_total includes them.
    acct = d.get('request_accounting') or {}
    if acct:
        ok = acct.get('records_profiled') or 0
        errors = acct.get('records_error_dropped') or 0
        total = ok + errors
    else:
        total = d.get('num_requests_total') or 0
        ok = d.get('num_requests_successful') or 0
        errors = max(total - ok, 0)
    max_err = float(os.environ.get('AGENTIC_MAX_ERROR_RATE', '0.10'))
    invalid = os.path.exists(os.path.join(os.path.dirname(os.path.abspath(json_path)), 'RUN_INVALID.json'))
    failed = ok == 0 or invalid or (total and errors / total > max_err)
    status = 'FAILURE' if failed else 'SUCCESS'
    tag = f"agentic {workload}, {ok}/{total} requests"

    def p50(name):
        return (lat.get(name) or {}).get('p50')

    rows = [
        ((tput.get('total') or {}).get('tokens_per_second'), f"tok/s total ({tag})"),
        ((tput.get('output') or {}).get('tokens_per_second'), f"tok/s output ({tag})"),
        (None if p50('ttft') is None else p50('ttft') * 1000.0, f"ms TTFT p50 ({tag})"),
        (None if p50('tpot') is None else p50('tpot') * 1000.0, f"ms TPOT p50 ({tag})"),
        (None if p50('e2el') is None else p50('e2el') * 1000.0, f"ms E2E latency p50 ({tag})"),
    ]
    hit = ((d.get('server_metrics') or {}).get('cache') or {}).get('gpu_cache_hit_rate')
    if hit is not None:
        rows.append((hit * 100.0, f"% GPU prefix-cache hit ({tag})"))
    return [(f"{v:.2f}", m, status) for v, m in rows if v is not None]


def save_agentic_perf_csv(json_paths, output_file: str, model_name: str = "",
                          pipeline: str = "vllm"):
    """Write the agentic aggregate JSON(s) as madengine perf.csv rows."""
    meta = _get_run_metadata(pipeline)
    n = 0
    with open(output_file, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=PERF_CSV_FIELDNAMES)
        writer.writeheader()
        for path in json_paths:
            for performance, metric, status in agentic_perf_rows(path):
                row = {'model': model_name, 'performance': performance,
                       'metric': metric, 'status': status}
                row.update(meta)
                writer.writerow(row)
                n += 1
    print(f"Saved {n} agentic rows to perf.csv: {output_file}")
    if n == 0:
        # A header-only perf.csv is no result; the job verdict fails on it
        # (cluster_job_verdict), and this says why.
        print(f"ERROR: no metric rows in {', '.join(json_paths) or '(no aggregate JSON)'}: "
              "the aggregate has none of the throughput / latency / cache fields read here",
              file=sys.stderr)


def main():
    import sys
    import argparse

    parser = argparse.ArgumentParser(description='Parse vLLM benchmark log file and save results to CSV')
    parser.add_argument('log_file', type=str, help='Path to benchmark log file')
    parser.add_argument('-o', '--output', type=str, help='Output CSV file name (default: <log_file>_results.csv)')
    parser.add_argument('--perf-csv', type=str, help='Also generate madengine perf.csv at this path')
    parser.add_argument('--model-name', type=str, default='', help='Model name for perf.csv')
    parser.add_argument('--niah', action='store_true',
                        help='Parse NIAH retrieval log instead of throughput sweep (requires --perf-csv)')
    parser.add_argument('--lora', action='store_true',
                        help='Parse benchmark_lora.py summaries (requires --perf-csv)')
    parser.add_argument('--embeddings', action='store_true',
                        help='Parse benchmark_embeddings.py summaries (requires --perf-csv)')
    parser.add_argument('--accuracy', action='store_true',
                        help='Parse benchmark_accuracy.py summaries (requires --perf-csv)')
    parser.add_argument('--narrow', action='store_true',
                        help='Emit a narrow results CSV (model/performance/metric[/status]) for a model card '
                             'declaring multiple_results, letting madengine supply the run metadata. '
                             'Ignored with --niah, which is always narrow.')
    parser.add_argument('--kv-logs', nargs='*', default=None, metavar='LOG',
                        help='Decode server logs to read KV-cache capacity from, for the '
                             'KV-bounded max batch rows (PERF_LATENCY_METRICS=1 only)')
    parser.add_argument('--agentic-json', nargs='+', metavar='JSON',
                        help='Write agentic aggregate JSON(s) to --perf-csv (log_file is then ignored)')

    args = parser.parse_args()

    if args.agentic_json:
        if not args.perf_csv:
            print("Error: --agentic-json requires --perf-csv")
            sys.exit(1)
        save_agentic_perf_csv(args.agentic_json, args.perf_csv, args.model_name)
        return

    log_file = args.log_file

    if not Path(log_file).exists():
        print(f"Error: Log file not found: {log_file}")
        sys.exit(1)

    print(f"Parsing log file: {log_file}")

    if args.lora:
        if not args.perf_csv:
            print("Error: --lora requires --perf-csv")
            sys.exit(1)
        save_lora_perf_csv(parse_lora_log(log_file), args.perf_csv, args.model_name)
        return

    if args.embeddings:
        if not args.perf_csv:
            print("Error: --embeddings requires --perf-csv")
            sys.exit(1)
        save_embeddings_perf_csv(parse_embeddings_log(log_file), args.perf_csv, args.model_name)
        return

    if args.accuracy:
        if not args.perf_csv:
            print("Error: --accuracy requires --perf-csv")
            sys.exit(1)
        save_accuracy_perf_csv(parse_accuracy_log(log_file), args.perf_csv, args.model_name)
        return

    # NIAH mode: parse retrieval scores, write perf.csv only
    if args.niah:
        if not args.perf_csv:
            print("Error: --niah requires --perf-csv")
            sys.exit(1)
        results = parse_niah_log(log_file)
        if not results:
            print("No NIAH results found in log file.")
            return
        save_niah_perf_csv(results, args.perf_csv, args.model_name)
        print(f"\nSummary (NIAH):")
        print(f"  Context lengths parsed: {len(results)}")
        print(f"  perf.csv: {args.perf_csv}")
        return

    # Default: throughput sweep mode
    results = parse_benchmark_log(log_file)

    if not results:
        print("No benchmark results found in log file.")
        return

    if args.output:
        output_file = args.output
    else:
        output_file = Path(log_file).stem + '_results.csv'

    save_to_csv(results, output_file)

    if args.perf_csv:
        save_perf_csv(results, args.perf_csv, args.model_name, narrow=args.narrow,
                      kv_logs=args.kv_logs)

    print(f"\nSummary:")
    print(f"  Total unique configurations: {len(results)}")
    print(f"  Output file: {output_file}")


if __name__ == '__main__':
    main()
