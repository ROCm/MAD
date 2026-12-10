#!/bin/bash
# Agentic trace-replay helpers (aiperf driver) for the disaggregated P/D launchers.
#
# Ported from SemiAnalysisAI/InferenceX benchmarks/benchmark_lib.sh (agentic
# section). Drives aiperf's `inferencex-agentx-mvp` scenario against a live
# disagg endpoint (SGLang router :2322 or vLLM proxy) and writes aiperf
# artifacts + an aggregate JSON + plots. Does NOT touch parse_to_csv.py/perf.csv.
#
# The toolkit (customized aiperf + agentx scenario + WEKA trace loaders +
# result aggregator) is installed at RUN TIME into a throwaway uv venv that is
# kept OUT of the inference server's site-packages, from pinned commits.
#
# Consumed env (set by the caller / launcher):
#   MODEL_PATH            path the server was launched with (required)
#   MODEL                 served model name aiperf sends (auto-resolved if unset)
#   AGENTIC_PORT          endpoint port (default 2322 for sglang router)
#   AGENTIC_TRAFFIC_PORT  port aiperf sends requests to (default AGENTIC_PORT)
#   AGENTIC_CONC          session-tree concurrency (default 16)
#   DURATION              measurement window seconds (default 120; scenario min 900)
#   RESULT_DIR            output dir (default /run_logs/$SLURM_JOB_ID)
#   MODEL_PREFIX          model family key for trace-loader default (optional)
#   WEKA_LOADER_OVERRIDE  pin a specific trace loader (optional)
#   DRY_RUN=1             print the assembled command + resolved values, then exit 0
#
# Suite mode (scripts/common/benchmark_agentic_suite.sh) additionally consumes:
#   AGENTIC_CONFIG        path to agentic.yaml (a serving block + workloads LIST)
#   AGENTIC_WORKLOAD      single-workload shorthand (run just this named entry)
#   SUITE_CORPUS_DIR      persistent per-node cache for generated profile corpora
# Per-workload knobs the suite sets before build_replay_cmd (all default to the
# legacy hf/inferencex behavior when unset, so the single-workload path is
# unchanged / byte-identical):
#   WL_SOURCE             hf (default) | profile | corpus
#   CORPUS_DIR            for WL_SOURCE=profile/corpus: the weka_trace corpus dir
#   AGENTIC_MAX_CONTEXT_LENGTH  per-workload --max-context-length (else MAX_MODEL_LEN)
#
# Pins (Phase 0 blocker): concrete commits, overridable by env. Bump by editing
# these defaults after re-validating against a fresh smoke run.
INFERENCEX_REPO="${INFERENCEX_REPO:-https://github.com/SemiAnalysisAI/InferenceX.git}"
INFERENCEX_PIN="${AGENTIC_UTILS_PIN:-ef8a17ecf0c3679dc12020eddab3c1a36d285b58}"   # InferenceX main @ 2026-07-25
AIPERF_PIN="${AIPERF_PIN:-0d2aa0572ac685943d38c580675c4a61023581d3}"             # utils/aiperf submodule (cquil11/aiperf-agentx-v1.0)
# aiperf at that pin depends on `transformers @ git+...transformers.git` with
# NO ref, i.e. whatever transformers main is on the day of the run. Main
# dropped Python 3.10 on 2026-10-22 (huggingface/transformers#49251), so from
# then on the install fails in every image still on 3.10 -- the SGLang ROCm
# images among them -- before a single request is sent. Pinned to main as of
# the aiperf pin's own date (2026-07-02), which is what it was built against;
# that commit supports Python 3.10-3.14 and already has deepseek_v4.
AGENTIC_TRANSFORMERS_REF="${AGENTIC_TRANSFORMERS_REF:-9d011e8375ab802f1b9ada2d488af35232f6dd3e}"

# Replay driver. Two ways to get the same engine:
#   aiperf (default) - the pinned source build above (InferenceX + its aiperf
#                      submodule), i.e. today's behavior, byte-identical.
#   agentx           - the released wheel `agentx-harness==<AGENTX_HARNESS_VERSION>`
#                      that https://inferencex.semianalysis.com/agentx documents.
# The wheel ships the same aiperf codebase plus an `agentx` console script, and
# accepts the same flags and the same underscore loader names, so build_replay_cmd
# differs only in the binary and the default --scenario. InferenceX is still
# cloned either way: the result aggregator (utils.agentic.aggregation) lives in
# that repo, not in the wheel.
AGENTIC_HARNESS="${AGENTIC_HARNESS:-aiperf}"
AGENTX_HARNESS_VERSION="${AGENTX_HARNESS_VERSION:-1.0.7}"

set -o pipefail

# Replay arguments whose value may contain whitespace. REPLAY_CMD is a string
# the replay executes by word splitting, so a path with a space in it would
# arrive as two arguments; values that need to stay one argv element live here
# and are appended at execution (and, shell-quoted, wherever the command is
# shown).
declare -a REPLAY_EXTRA_ARGV=()

# The assembled command as a human-readable line: REPLAY_CMD plus the extra
# arguments, shell-quoted.
replay_cmd_display() {
    local shown="$REPLAY_CMD"
    if [ "${#REPLAY_EXTRA_ARGV[@]}" -gt 0 ]; then
        shown+="$(printf ' %q' "${REPLAY_EXTRA_ARGV[@]}")"
    fi
    printf '%s' "$shown"
}

agentic_log()  { echo "[agentic] $*"; }
agentic_warn() { echo "[agentic][WARN] $*" >&2; }
agentic_err()  { echo "[agentic][ERROR] $*" >&2; }
agentic_die()  { agentic_err "$*"; exit 1; }
# A condition that makes the result untrustworthy. Callers that need a result
# they can rely on set AGENTIC_STRICT_RESULT=1 and the run stops; every other
# caller keeps the earlier behaviour of warning and carrying on.
agentic_die_if_strict() {
    if [ "${AGENTIC_STRICT_RESULT:-0}" = "1" ]; then agentic_die "$*"; else agentic_warn "$*"; fi
}

# Location of the generic AgentX generator/verifier/loader + profiles.
AGENTX_DIR="${AGENTX_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/agentx}"
# Persistent per-node corpus cache (regenerate once per profile+seed).
SUITE_CORPUS_DIR="${SUITE_CORPUS_DIR:-${TMPDIR:-/tmp}/agentx_corpora}"

# --------------------------------------------------------------------------
# Runtime install (isolated uv venv, pinned sources)
# --------------------------------------------------------------------------
AGENTIC_RUNTIME_DIR="${AGENTIC_RUNTIME_DIR:-${TMPDIR:-/tmp}/mad-agentic-${SLURM_JOB_ID:-$$}}"
INFMAX_WS="${INFMAX_WS:-${AGENTIC_RUNTIME_DIR}/InferenceX}"
AIPERF_VENV="${AIPERF_VENV:-${AGENTIC_RUNTIME_DIR}/venv}"
AIPERF_UV_INSTALL_DIR="${AIPERF_UV_INSTALL_DIR:-${AGENTIC_RUNTIME_DIR}/uv/bin}"
AIPERF_UV_CACHE_DIR="${AIPERF_UV_CACHE_DIR:-${AGENTIC_RUNTIME_DIR}/uv-cache}"
AIPERF_PYTHON="${AIPERF_VENV}/bin/python"
case "$AGENTIC_HARNESS" in
    aiperf)  AIPERF_CLI="${AIPERF_VENV}/bin/aiperf" ;;
    agentx)  AIPERF_CLI="${AIPERF_VENV}/bin/agentx" ;;
    *) echo "[agentic][ERROR] unknown AGENTIC_HARNESS='$AGENTIC_HARNESS' (aiperf|agentx)" >&2; exit 2 ;;
esac
AIPERF_HF_CLI="${AIPERF_VENV}/bin/hf"
AIPERF_DEPS_READY=0
AIPERF_FAILED_REQUEST_THRESHOLD="${AIPERF_FAILED_REQUEST_THRESHOLD:-0.10}"

# Pin the uv release rather than tracking "latest", and gate the remote install
# behind an explicit opt-in (supply chain: don't silently pipe an unpinned
# installer into sh). An already-installed uv on PATH is always preferred.
AGENTIC_UV_VERSION="${AGENTIC_UV_VERSION:-0.5.11}"

ensure_agentic_uv() {
    if command -v uv >/dev/null 2>&1; then
        AIPERF_UV_BIN="$(command -v uv)"
        return
    fi
    AIPERF_UV_BIN="${AIPERF_UV_INSTALL_DIR}/uv"
    if [ ! -x "$AIPERF_UV_BIN" ]; then
        if [ "${AGENTIC_ALLOW_UV_INSTALL:-0}" != "1" ]; then
            agentic_die "uv not found on PATH and no cached uv at $AIPERF_UV_BIN. Install uv (>= $AGENTIC_UV_VERSION) or set AGENTIC_ALLOW_UV_INSTALL=1 to permit the pinned remote install."
        fi
        mkdir -p "$AIPERF_UV_INSTALL_DIR"
        curl -LsSf "https://astral.sh/uv/${AGENTIC_UV_VERSION}/install.sh" | UV_INSTALL_DIR="$AIPERF_UV_INSTALL_DIR" sh
    fi
    [ -x "$AIPERF_UV_BIN" ] || agentic_die "uv installation did not create $AIPERF_UV_BIN"
}

_clone_inferencex_pinned() {
    if [ -d "$INFMAX_WS/.git" ]; then
        # Reused only at the pinned revisions: a runtime dir kept across a pin
        # change would otherwise build from the old sources and then record the
        # new pins as installed.
        if [ "$(git -C "$INFMAX_WS" rev-parse HEAD 2>/dev/null)" != "$INFERENCEX_PIN" ]; then
            agentic_log "InferenceX checkout at $INFMAX_WS is not at $INFERENCEX_PIN; moving it to the pin"
            git -C "$INFMAX_WS" fetch --quiet origin "$INFERENCEX_PIN" 2>/dev/null || git -C "$INFMAX_WS" fetch --quiet origin
            git -C "$INFMAX_WS" checkout --quiet "$INFERENCEX_PIN" \
                || agentic_die_if_strict "cannot check out InferenceX $INFERENCEX_PIN in $INFMAX_WS"
            git -C "$INFMAX_WS" submodule update --init --recursive utils/aiperf
        else
            agentic_log "InferenceX checkout already present at $INFMAX_WS"
        fi
        _pin_aiperf_submodule
        return
    fi
    command -v git >/dev/null 2>&1 || { apt-get update && apt-get install -y git; }
    mkdir -p "$(dirname "$INFMAX_WS")"
    agentic_log "Cloning InferenceX @ $INFERENCEX_PIN (+ aiperf submodule @ $AIPERF_PIN)"
    git clone --filter=blob:none "$INFERENCEX_REPO" "$INFMAX_WS"
    git -C "$INFMAX_WS" checkout --quiet "$INFERENCEX_PIN"
    # Pull the aiperf submodule at the commit InferenceX pins (holds the
    # inferencex-agentx-mvp scenario + semianalysis_cc_traces_weka loaders).
    git -C "$INFMAX_WS" submodule update --init --recursive utils/aiperf
    _pin_aiperf_submodule
}

# The aiperf sources must be AIPERF_PIN, not merely whatever the InferenceX pin
# records: the environment is built editable from them and stamped with that
# pin, so a mismatch would be reused under the wrong name.
_pin_aiperf_submodule() {
    local sub="$INFMAX_WS/utils/aiperf" got
    got="$(git -C "$sub" rev-parse HEAD 2>/dev/null)"
    [ "$got" = "$AIPERF_PIN" ] && return
    agentic_log "aiperf submodule at ${got:-none}; checking out $AIPERF_PIN"
    git -C "$sub" fetch --quiet origin "$AIPERF_PIN" 2>/dev/null || git -C "$sub" fetch --quiet origin
    git -C "$sub" checkout --quiet "$AIPERF_PIN" \
        || agentic_die_if_strict "cannot check out aiperf $AIPERF_PIN in $sub"
}

install_agentic_deps() {
    [ "$AIPERF_DEPS_READY" = "1" ] && return
    # AIPERF_DEPS_READY lives in one shell; a caller that runs the hook once
    # per point gets a new shell each time. An environment this function built
    # earlier in the same runtime dir, for the same pins, is reused instead of
    # deleted and rebuilt.
    # The checkout's path is part of the key: aiperf is installed editable from
    # it and the aggregation runs from it, so the environment is only as good
    # as that tree. It is also checked below, not just trusted from the stamp.
    local _pins="harness=${AGENTIC_HARNESS}:${AGENTX_HARNESS_VERSION} inferencex=${INFERENCEX_PIN} aiperf=${AIPERF_PIN} transformers=${AGENTIC_TRANSFORMERS_REF} checkout=${INFMAX_WS}"
    if [ -f "$AIPERF_VENV/.mad_agentic_pins" ] && [ -x "$AIPERF_CLI" ] && [ -x "$AIPERF_HF_CLI" ] \
       && [ "$(cat "$AIPERF_VENV/.mad_agentic_pins")" = "$_pins" ] && _sources_at_pins; then
        agentic_log "reusing aiperf environment at $AIPERF_VENV ($_pins)"
        AIPERF_DEPS_READY=1
        return
    fi
    ensure_agentic_uv
    _clone_inferencex_pinned

    # aiperf must NOT share site-packages with the inference server: installing
    # it into SGLang/vLLM's Python can upgrade fastapi/starlette/transformers
    # under the live server. Build a throwaway venv instead.
    rm -rf "$AIPERF_VENV"
    mkdir -p "$AIPERF_UV_CACHE_DIR"
    UV_CACHE_DIR="$AIPERF_UV_CACHE_DIR" "$AIPERF_UV_BIN" venv --python "$(command -v python3)" "$AIPERF_VENV"
    # The released wheel vendors its own aiperf, so installing the pinned source
    # tree alongside it would have two copies racing for the same import name.
    local driver_pkgs
    if [ "$AGENTIC_HARNESS" = "agentx" ]; then
        driver_pkgs="agentx-harness==${AGENTX_HARNESS_VERSION}"
        agentic_log "replay driver: agentx-harness==${AGENTX_HARNESS_VERSION} (released wheel)"
    else
        driver_pkgs="-e|$INFMAX_WS/utils/aiperf"
        agentic_log "replay driver: pinned aiperf source @ $AIPERF_PIN"
    fi
    # shellcheck disable=SC2086  # driver_pkgs is a deliberate 1-or-2 token list
    UV_CACHE_DIR="$AIPERF_UV_CACHE_DIR" "$AIPERF_UV_BIN" pip install --python "$AIPERF_PYTHON" \
        -r "$INFMAX_WS/utils/agentic-benchmark/requirements.txt" \
        ${driver_pkgs//|/ } \
        "datasets>=4.7.0" "huggingface_hub[cli]>=0.25.0" urllib3 requests \
        --override <(echo "transformers @ git+https://github.com/huggingface/transformers.git@${AGENTIC_TRANSFORMERS_REF}")

    [ -x "$AIPERF_CLI" ] && [ -x "$AIPERF_HF_CLI" ] || \
        agentic_die "isolated $AGENTIC_HARNESS environment incomplete at $AIPERF_VENV (missing $AIPERF_CLI)"
    # Written last, so only a complete install is ever reused -- and only when
    # the sources it was built from are the requested pins. A non-strict caller
    # can get here after a checkout that failed with only a warning; stamping
    # that install with the requested pins would let a later strict run reuse it
    # as if it had been verified.
    if _sources_at_pins; then
        echo "$_pins" > "$AIPERF_VENV/.mad_agentic_pins"
    else
        agentic_warn "InferenceX/aiperf sources are not at the requested pins; this environment will not be reused"
    fi
    AIPERF_DEPS_READY=1
}

# True when the InferenceX checkout and its aiperf submodule are exactly at
# INFERENCEX_PIN and AIPERF_PIN.
_sources_at_pins() {
    [ "$(git -C "$INFMAX_WS" rev-parse HEAD 2>/dev/null)" = "$INFERENCEX_PIN" ] \
        && [ "$(git -C "$INFMAX_WS/utils/aiperf" rev-parse HEAD 2>/dev/null)" = "$AIPERF_PIN" ]
}

# --------------------------------------------------------------------------
# Trace source resolution (loader name is pure; download is retried)
# --------------------------------------------------------------------------
# Sets TRACE_LOADER + TRACE_DATASET; does no I/O so DRY_RUN can call it.
# For WL_SOURCE=profile the trace comes from a locally generated weka_trace
# corpus (--custom-dataset-type weka_trace --input-file), NOT an HF download.
# For WL_SOURCE=hf (default) the behavior is unchanged / byte-identical.
resolve_trace_loader() {
    if [ "${WL_SOURCE:-hf}" = "profile" ] || [ "${WL_SOURCE:-hf}" = "corpus" ]; then
        TRACE_LOADER=""
        TRACE_DATASET=""
        TRACE_SOURCE_FLAG="--custom-dataset-type weka_trace --input-file ${CORPUS_DIR}"
        return
    fi
    local default_loader
    case "${MODEL_PREFIX:-}" in
        dsv4*|deepseek*|DeepSeek*|glm5*|minimaxm3*)
            default_loader="semianalysis_cc_traces_weka_062126" ;;      # 1M-ctx families: full corpus
        *)
            default_loader="semianalysis_cc_traces_weka_062126_256k" ;; # shorter-ctx: 256k-capped
    esac
    TRACE_LOADER="${WEKA_LOADER_OVERRIDE:-$default_loader}"
    case "$TRACE_LOADER" in
        semianalysis_cc_traces_weka_062126)      TRACE_DATASET="semianalysisai/cc-traces-weka-062126" ;;
        semianalysis_cc_traces_weka_062126_256k) TRACE_DATASET="semianalysisai/cc-traces-weka-062126-256k" ;;
        semianalysis_cc_traces_weka_061526)      TRACE_DATASET="semianalysisai/cc-traces-weka-061526" ;;
        semianalysis_cc_traces_weka_061526_256k) TRACE_DATASET="semianalysisai/cc-traces-weka-061526-256k" ;;
        *) agentic_die "unknown WEKA_LOADER_OVERRIDE='$TRACE_LOADER' (see resolve_trace_loader)";;
    esac
    # Tier 2: an hf workload with a local filter is trimmed once into a weka_trace
    # dir and replayed through --input-file (like the profile path); without a
    # filter, keep the byte-identical --public-dataset behavior.
    if _hf_filter_active; then
        TRACE_SOURCE_FLAG="--custom-dataset-type weka_trace --input-file ${CORPUS_DIR}"
    else
        TRACE_SOURCE_FLAG="--public-dataset $TRACE_LOADER"
    fi
}

# True when a Tier 2 local filter is configured for the current hf workload.
_hf_filter_active() {
    [ -n "${WL_FILTER_MAX_ISL:-}" ] || [ -n "${WL_FILTER_MAX_TURNS:-}" ] || [ -n "${WL_FILTER_SAMPLE:-}" ]
}

# Deterministic cache-key dir name for a filtered hf corpus: hf_<loader>_<sha1(filter)[:8]>.
_hf_corpus_key() {
    local loader="$1" filter_json
    filter_json="$(printf '{"max_isl": %s, "max_turns": %s, "sample": %s}' \
        "${WL_FILTER_MAX_ISL:-null}" "${WL_FILTER_MAX_TURNS:-null}" "${WL_FILTER_SAMPLE:-null}")"
    printf 'hf_%s_%s' "$loader" "$(printf '%s' "$filter_json" | sha1sum | cut -c1-8)"
}

# Download the dataset into the shared HF cache with retries (3 attempts,
# 900s each, backoff). Fails the run only after all attempts.
resolve_trace_source() {
    resolve_trace_loader
    agentic_log "Trace loader: $TRACE_LOADER ($TRACE_DATASET)"
    local attempts="${AGENTIC_TRACE_DL_ATTEMPTS:-3}"
    local per_timeout="${AGENTIC_TRACE_DL_TIMEOUT:-900}"
    local i backoff=30
    for ((i = 1; i <= attempts; i++)); do
        agentic_log "trace download attempt $i/$attempts (timeout ${per_timeout}s)"
        if timeout "$per_timeout" "$AIPERF_HF_CLI" download --repo-type dataset "$TRACE_DATASET"; then
            return 0
        fi
        agentic_log "attempt $i failed"
        [ "$i" -lt "$attempts" ] && { sleep "$backoff"; backoff=$((backoff * 2)); }
    done
    agentic_die "trace download failed after $attempts attempts ($TRACE_DATASET)"
}

# --------------------------------------------------------------------------
# Profile corpus materialization (WL_SOURCE=profile) + context compatibility
# --------------------------------------------------------------------------
# Generate a weka_trace corpus for one workload profile into
# $SUITE_CORPUS_DIR/<name> if absent, then verify it as a PRE-GATE (die unless
# N/N axes within band). Sets CORPUS_DIR to the materialized corpus.
#   $1 = workload name        $2 = resolved profile JSON file (WL_PROFILE_FILE)
materialize_corpus() {
    local name="$1" profile_json="$2"
    local py="${AIPERF_PYTHON:-python3}"
    [ -f "$profile_json" ] || agentic_die "materialize_corpus($name): profile JSON not found: $profile_json"
    CORPUS_DIR="${SUITE_CORPUS_DIR}/${name}"
    if [ -d "$CORPUS_DIR" ] && [ -n "$(ls -A "$CORPUS_DIR" 2>/dev/null)" ] && [ "${SUITE_CORPUS_FORCE:-0}" != "1" ]; then
        agentic_log "corpus for '$name' already present at $CORPUS_DIR (SUITE_CORPUS_FORCE=1 to regen)"
    else
        agentic_log "generating corpus for '$name' -> $CORPUS_DIR"
        rm -rf "$CORPUS_DIR"
        "$py" "$AGENTX_DIR/gen_agentx_profile.py" --profile "$profile_json" --out-dir "$CORPUS_DIR" \
            || agentic_die "corpus generation failed for '$name'"
    fi
    agentic_log "verifying corpus '$name' against its profile (pre-gate)"
    local out
    out="$("$py" "$AGENTX_DIR/verify_agentx_profile.py" --profile "$profile_json" --corpus "$CORPUS_DIR")" || {
        echo "$out"; agentic_die "corpus '$name' failed conformance pre-gate (not N/N)"; }
    echo "$out"
}

# Tier 2: download an hf weka corpus once, filter/trim it locally to fit the
# model, and materialize a per-session weka_trace dir for --input-file replay.
# Sets CORPUS_DIR. Dies on download exhaustion or an empty (over-aggressive)
# filter result.  $1 = workload name   $2 = resolved loader (WL_LOADER)
materialize_hf_corpus() {
    local name="$1" loader="$2"
    local py="${AIPERF_PYTHON:-python3}"
    CORPUS_DIR="${SUITE_CORPUS_DIR}/$(_hf_corpus_key "$loader")"
    if [ -d "$CORPUS_DIR" ] && [ -n "$(ls -A "$CORPUS_DIR" 2>/dev/null)" ] && [ "${SUITE_CORPUS_FORCE:-0}" != "1" ]; then
        agentic_log "filtered hf corpus for '$name' already present at $CORPUS_DIR (SUITE_CORPUS_FORCE=1 to regen)"
        return 0
    fi
    agentic_log "downloading + filtering hf corpus for '$name' ($loader) -> $CORPUS_DIR"
    resolve_trace_source   # 3x retry/backoff download into the shared HF cache; sets TRACE_DATASET
    local raw
    raw="$("$py" - "$TRACE_DATASET" <<'PY'
import sys
from huggingface_hub import snapshot_download
print(snapshot_download(sys.argv[1], repo_type="dataset"))
PY
)" || agentic_die "could not locate downloaded corpus for $TRACE_DATASET"
    rm -rf "$CORPUS_DIR"
    "$py" "$AGENTX_DIR/filter_weka_corpus.py" --input "$raw" --out-dir "$CORPUS_DIR" \
        ${WL_FILTER_MAX_ISL:+--max-isl "$WL_FILTER_MAX_ISL"} \
        ${WL_FILTER_MAX_TURNS:+--max-turns "$WL_FILTER_MAX_TURNS"} \
        ${WL_FILTER_SAMPLE:+--sample "$WL_FILTER_SAMPLE"} \
        || agentic_die "filter too aggressive or corpus unreadable for '$name' (0 sessions?)"
}

# Smallest power of two >= n (used to size --max-context-length from the ISL tail).
_next_pow2() {
    local n="$1" p=1
    while [ "$p" -lt "$n" ]; do p=$((p * 2)); done
    echo "$p"
}

# Compare the workload's ISL tail against the served max_model_len and set the
# per-workload --max-context-length (AGENTIC_MAX_CONTEXT_LENGTH). WARNs (or skips
# when AGENTIC_STRICT_CONTEXT=1) if the model window cannot hold the ISL tail.
#   $1 = workload name   $2 = ISL tail (clamp-hi / P99)   $3 = served max_model_len
# Sets AGENTIC_MAX_CONTEXT_LENGTH and CONTEXT_VERDICT (OK|WARN|SKIP).
context_compat_check() {
    local name="$1" tail="$2" mml="$3"
    CONTEXT_VERDICT="OK"
    if [ -z "$tail" ] || [ "$tail" = "0" ]; then
        # Genuine "unknown" fallback only (tail==0): no ISL estimate available, so
        # keep the served window as-is. hf workloads now carry a loader-derived
        # tail (>0) and flow through the WARN/SKIP/auto-size path below.
        AGENTIC_MAX_CONTEXT_LENGTH="${mml:-0}"
        agentic_log "context[$name]: unknown ISL tail, --max-context-length=${AGENTIC_MAX_CONTEXT_LENGTH}"
        return 0
    fi
    local needed
    needed="$(_next_pow2 "$tail")"
    if [ -n "$mml" ] && [ "$mml" != "0" ] && [ "$needed" -gt "$mml" ]; then
        CONTEXT_VERDICT="WARN"
        AGENTIC_MAX_CONTEXT_LENGTH="$mml"
        agentic_warn "context[$name]: ISL tail $tail needs >= $needed but served max_model_len=$mml."
        agentic_warn "  Requests beyond $mml will be truncated. Serve with --max-model-len >= $needed for '$name'."
        if [ "${AGENTIC_STRICT_CONTEXT:-0}" = "1" ]; then
            CONTEXT_VERDICT="SKIP"
            agentic_err "context[$name]: AGENTIC_STRICT_CONTEXT=1 -> SKIP"
        fi
    else
        AGENTIC_MAX_CONTEXT_LENGTH="$needed"
        agentic_log "context[$name]: ISL tail $tail -> --max-context-length=$needed (served max_model_len=${mml:-unset})"
    fi
    return 0
}

# --------------------------------------------------------------------------
# Endpoint helpers: model-name alignment + router readiness (CRITICAL)
# --------------------------------------------------------------------------
# aiperf --model MUST equal the server's registered served-model name or every
# request 404s. Prefer the router's advertised id; fall back to basename.
resolve_served_model_name() {
    local base="http://127.0.0.1:${AGENTIC_PORT}"
    local name=""
    name="$(curl -sf "${base}/v1/models" 2>/dev/null \
            | "${AIPERF_PYTHON:-python3}" -c 'import sys,json;
d=json.load(sys.stdin); print((d.get("data") or [{}])[0].get("id",""))' 2>/dev/null)"
    if [ -z "$name" ]; then
        name="$(basename "${MODEL_PATH:-}")"
        agentic_log "served-model name not advertised; falling back to basename: $name"
    fi
    [ -n "$name" ] || agentic_die "could not resolve a served model name (set MODEL explicitly)"
    MODEL="$name"
    agentic_log "aiperf --model resolved to: $MODEL"
}

# Best-effort auto-detect of the served max_model_len (context window) so hf
# gating works model-agnostically when serving.max_model_len / MAX_MODEL_LEN is
# unset. SGLang (>=PR #4809) and vLLM both expose it in /v1/models
# data[0].max_model_len; /server_info is the old-sglang fallback. Config value
# always wins (caller only calls this when MAX_MODEL_LEN is empty/0). Retries 3x
# (server may be warming); prints "0" + WARN if all attempts fail.
# NB: the /server_info fallback reads context_length ONLY. Do not fall back to
# max_total_num_tokens -- that is the KV-cache token-pool budget (GPU mem / KV
# size across all concurrent seqs), not the per-request context window, so it
# would mis-gate the ISL tail (usually under-warn).
resolve_served_max_model_len() {
    local base="http://127.0.0.1:${AGENTIC_PORT}" i v=""
    for i in 1 2 3; do
        v="$(curl -sf "$base/v1/models" 2>/dev/null \
             | "${AIPERF_PYTHON:-python3}" -c 'import sys,json;d=json.load(sys.stdin);print((d.get("data") or [{}])[0].get("max_model_len") or "")' 2>/dev/null)"
        [ -n "$v" ] && { echo "$v"; return 0; }
        v="$(curl -sf "$base/server_info" 2>/dev/null \
             | "${AIPERF_PYTHON:-python3}" -c 'import sys,json;d=json.load(sys.stdin);print(d.get("context_length") or "")' 2>/dev/null)"
        [ -n "$v" ] && { echo "$v"; return 0; }
        sleep 2
    done
    agentic_err "could not auto-detect max_model_len from ${base}; set serving.max_model_len / MAX_MODEL_LEN"
    echo "0"
}

wait_for_router_ready() {
    local base="http://127.0.0.1:${AGENTIC_PORT}"
    local max="${AGENTIC_ROUTER_READY_TIMEOUT:-600}"
    local waited=0 step=5
    agentic_log "waiting for endpoint readiness at $base (max ${max}s)"
    while (( waited < max )); do
        if curl -sf "${base}/v1/models" >/dev/null 2>&1; then
            agentic_log "endpoint ready after ${waited}s"; return 0
        fi
        sleep "$step"; waited=$((waited + step))
    done
    agentic_die "endpoint not ready after ${max}s at $base"
}

# --------------------------------------------------------------------------
# aiperf command assembly
# --------------------------------------------------------------------------
build_replay_cmd() {
    local result_dir="$1"
    local duration="${DURATION:-120}"
    local conc="${AGENTIC_CONC:-16}"
    # Model-size-aware cache warmup: DeepSeek/large families need a longer warm.
    local cache_warmup
    case "${MODEL_PREFIX:-}${MODEL:-}${MODEL_PATH:-}" in
        *[Dd]eep[Ss]eek*|*dsv4*|*[Kk]imi*|*[Gg][Ll][Mm]*) cache_warmup="${AGENTIC_CACHE_WARMUP_DURATION:-300}" ;;
        *) cache_warmup="${AGENTIC_CACHE_WARMUP_DURATION:-60}" ;;
    esac

    export AIPERF_DATASET_CONFIGURATION_TIMEOUT=1800
    export AIPERF_SERVICE_PROFILE_CONFIGURE_TIMEOUT=1800

    # Scenario default tracks the driver. The released wheel registers an
    # `agentx` scenario that locks the published v1.0 invariants (1h default
    # window, 0.25/0.75 trajectory, seed 42, 393 entries, 1800s warmup grace) --
    # the same values this function sets by hand below, so passing them
    # explicitly stays consistent rather than conflicting. The pinned source
    # build predates that name and only has inferencex-agentx-mvp.
    local default_scenario="inferencex-agentx-mvp"
    [ "$AGENTIC_HARNESS" = "agentx" ] && default_scenario="agentx"
    REPLAY_CMD="$AIPERF_CLI profile --scenario ${AGENTIC_SCENARIO:-$default_scenario}"
    REPLAY_CMD+=" --url http://localhost:${AGENTIC_TRAFFIC_PORT:-$AGENTIC_PORT}"
    REPLAY_CMD+=" --endpoint /v1/chat/completions --endpoint-type chat --streaming"
    REPLAY_CMD+=" --model ${MODEL:-auto}"
    REPLAY_CMD+=" --concurrency $conc"
    REPLAY_CMD+=" --benchmark-duration $duration"
    REPLAY_CMD+=" --random-seed 42"
    REPLAY_CMD+=" --failed-request-threshold $AIPERF_FAILED_REQUEST_THRESHOLD"
    # Trajectory start window: hf captured traces resume mid-conversation (0.25/0.75);
    # generated profile corpora replay near-complete sessions (0.90/0.98). A
    # workload may override via WL_TRAJ_MIN/MAX (Tier 1); unset keeps today's values.
    local traj_min="0.25" traj_max="0.75"
    if [ "${WL_SOURCE:-hf}" = "profile" ]; then traj_min="0.90"; traj_max="0.98"; fi
    [ -n "${WL_TRAJ_MIN:-}" ] && traj_min="$WL_TRAJ_MIN"
    [ -n "${WL_TRAJ_MAX:-}" ] && traj_max="$WL_TRAJ_MAX"
    REPLAY_CMD+=" --trajectory-start-min-ratio $traj_min --trajectory-start-max-ratio $traj_max"
    REPLAY_CMD+=" --agentic-cache-warmup-duration $cache_warmup"
    REPLAY_CMD+=" --warmup-grace-period ${AGENTIC_WARMUP_GRACE_PERIOD:-1800}"
    REPLAY_CMD+=" --use-server-token-count --tokenizer-trust-remote-code"
    # Without --tokenizer aiperf loads the tokenizer by the served model name,
    # i.e. from the Hub: a gated repo without a token, or a node without
    # egress, fails before the first request. A caller that has the checkpoint
    # mounted points it here instead; unset keeps the old behaviour.
    REPLAY_EXTRA_ARGV=()
    if [ -n "${AGENTIC_TOKENIZER:-}" ]; then
        REPLAY_EXTRA_ARGV+=(--tokenizer "$AGENTIC_TOKENIZER")
    fi
    REPLAY_CMD+=" --no-gpu-telemetry --slice-duration 1.0"
    if [ -n "${AGENTIC_SERVER_METRICS:-}" ]; then
        REPLAY_CMD+=" --server-metrics ${AGENTIC_SERVER_METRICS}"
    elif [ "${AGENTIC_NO_SERVER_METRICS:-0}" = "1" ]; then
        # Without --server-metrics aiperf still discovers and scrapes the
        # inference endpoint's own /metrics. A caller whose server exports
        # names the result aggregator has no adapter for (it rejects the whole
        # run) opts out of the scrape entirely.
        REPLAY_CMD+=" --no-server-metrics"
    fi
    # --num-dataset-entries only applies to hf downloads (how many trace files to
    # pull); a generated profile corpus is consumed whole. Per-workload
    # WL_NUM_DATASET_ENTRIES (Tier 1) wins, then the AGENTIC_* env, then 393.
    if [ "${WL_SOURCE:-hf}" = "hf" ]; then
        REPLAY_CMD+=" --num-dataset-entries ${WL_NUM_DATASET_ENTRIES:-${AGENTIC_NUM_DATASET_ENTRIES:-393}}"
    fi
    # Per-workload context length: context_compat_check sets AGENTIC_MAX_CONTEXT_LENGTH
    # (profile ISL tail rounded up, capped at max_model_len). Falls back to
    # MAX_MODEL_LEN for the legacy/hf path (byte-identical). This also fixes the
    # #173 bug where Case-B was capped at 262144 instead of its required 524288.
    local ctx_len="${AGENTIC_MAX_CONTEXT_LENGTH:-${MAX_MODEL_LEN:-}}"
    if [ -n "$ctx_len" ] && [ "$ctx_len" != "0" ]; then
        REPLAY_CMD+=" --max-context-length $ctx_len"
    fi
    # Paths go in the argv array: REPLAY_CMD is executed by word splitting, so
    # a directory with a space in it would arrive as several arguments.
    REPLAY_EXTRA_ARGV+=(--output-artifact-dir "$result_dir/aiperf_artifacts")
    # The scenario enforces a 900s minimum; smoke runs opt into --unsafe-override
    # (marks submission_valid=false, expected for non-canonical runs).
    if [ "$duration" -lt 900 ] || [ "${AIPERF_UNSAFE_OVERRIDE:-false}" = "true" ]; then
        REPLAY_CMD+=" --unsafe-override"
    fi
    # A corpus replay names a directory (--input-file <dir>); keep that path as
    # one argument too. Any other trace source has no path and stays a string.
    local _corpus_prefix="--custom-dataset-type weka_trace --input-file "
    if [[ "$TRACE_SOURCE_FLAG" == "$_corpus_prefix"* ]]; then
        REPLAY_EXTRA_ARGV+=(--custom-dataset-type weka_trace
                            --input-file "${TRACE_SOURCE_FLAG#"$_corpus_prefix"}")
    else
        REPLAY_CMD+=" $TRACE_SOURCE_FLAG"
    fi
}

# --------------------------------------------------------------------------
# Run + aggregate + rollback
# --------------------------------------------------------------------------
write_agentic_result_json() {
    local result_dir="$1"
    # process_agentic_result reads aiperf artifacts from RESULT_DIR and writes
    # $AGENTIC_OUTPUT_DIR/$RESULT_FILENAME.json (RESULT_FILENAME is required).
    local result_filename="${AGENTIC_RESULT_FILENAME:-agentic_${SLURM_JOB_ID:-0}_xP${xP:-1}_yD${yD:-1}_${MODEL_NAME:-model}}"
    AGENTIC_RESULT_JSON="${AGENTIC_OUTPUT_DIR:-$result_dir}/${result_filename}.json"
    # A result dir can be reused; an aggregate left by an earlier replay must
    # not stand in for this one if the aggregation below fails.
    rm -f "$AGENTIC_RESULT_JSON"
    # process_agentic_result requires KV_OFFLOADING; "none" is the no-offload case
    # (and requires KV_OFFLOAD_BACKEND to be empty). All other metadata env vars
    # default cleanly.
    #
    # The labelling vars below name the run in the aggregate JSON; left unset
    # they serialize as "" / tp=1. TP is the one that also feeds a metric: the
    # aggregator reads TP (not TP_SIZE) and divides throughput by it for the
    # per_gpu fields, so an unset TP records a tp=8 server as tp=1 with 8x
    # per-GPU throughput.
    ( cd "$INFMAX_WS" && \
      RESULT_DIR="$result_dir" AGENTIC_OUTPUT_DIR="${AGENTIC_OUTPUT_DIR:-$result_dir}" \
      RESULT_FILENAME="$result_filename" \
      KV_OFFLOADING="${KV_OFFLOADING:-none}" \
      CONC="${AGENTIC_CONC:-0}" \
      MODEL="${MODEL:-}" MODEL_PREFIX="${MODEL_PREFIX:-}" \
      TP="${TP_SIZE:-1}" FRAMEWORK="${FRAMEWORK:-}" PRECISION="${PRECISION:-}" \
      IMAGE="${IMAGE:-}" RUNNER_TYPE="${RUNNER_TYPE:-}" \
      SPEC_DECODING="${SPEC_DECODING:-none}" \
      "$AIPERF_PYTHON" -m utils.agentic.aggregation.process_agentic_result )
    local agg_rc=$?
    "$AIPERF_PYTHON" "$INFMAX_WS/utils/generate_aiperf_plots.py" "$result_dir" 2>&1 || true
    if [ "$agg_rc" -ne 0 ] || [ ! -s "$AGENTIC_RESULT_JSON" ]; then
        agentic_err "aggregation failed (rc=$agg_rc); no aggregate JSON at $AGENTIC_RESULT_JSON"
        return 1
    fi
    agentic_log "aggregate JSON: $AGENTIC_RESULT_JSON"
}

run_agentic_replay_and_write_outputs() {
    local result_dir="$1"
    local replay_rc
    mkdir -p "$result_dir"
    echo "$(replay_cmd_display)" > "$result_dir/benchmark_command.txt"

    $REPLAY_CMD ${REPLAY_EXTRA_ARGV[@]+"${REPLAY_EXTRA_ARGV[@]}"} 2>&1 | tee "$result_dir/benchmark.log"
    replay_rc=${PIPESTATUS[0]}

    local agg_rc=0
    write_agentic_result_json "$result_dir" || agg_rc=$?

    # Post-benchmark health check (PASS/WARN on error + cache-hit). Best-effort
    # by default. AGENTIC_STRICT_RESULT=1 makes a missing aggregate, no
    # recorded request or an error rate above AGENTIC_MAX_ERROR_RATE fail the
    # run -- for callers whose run has no other result check (a route that
    # skips perf collection would otherwise report success). A low cache hit
    # stays a warning, and submission_valid is not consulted, so a short smoke
    # window still passes.
    local _validator="$(dirname "${BASH_SOURCE[0]}")/validate_agentic_result.sh"
    local _valid_rc=0
    if [ -f "$_validator" ] && [ -n "${AGENTIC_RESULT_JSON:-}" ]; then
        AIPERF_PYTHON="$AIPERF_PYTHON" bash "$_validator" "$AGENTIC_RESULT_JSON" || _valid_rc=$?
    else
        _valid_rc=2
    fi
    if [ "${AGENTIC_STRICT_RESULT:-0}" = "1" ]; then
        if [ "$_valid_rc" -ne 0 ]; then
            agentic_err "aggregate validation failed (rc=$_valid_rc) and AGENTIC_STRICT_RESULT=1"
            return 1
        fi
        # The validator counts requests and error rate; it does not look at the
        # throughput. A run with profiled requests but no usable total
        # throughput has measured nothing, so check that here too.
        if ! "${AIPERF_PYTHON:-python3}" - "$AGENTIC_RESULT_JSON" <<'PY'
import json, math, sys
d = json.load(open(sys.argv[1]))
acct = d.get("request_accounting") or {}
profiled = acct.get("records_profiled", d.get("num_requests_successful"))
tput = (((d.get("request_metrics") or {}).get("throughput") or {})
        .get("total") or {}).get("tokens_per_second")
def ok(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) \
        and math.isfinite(v) and v > 0
if not ok(profiled) or not ok(tput):
    sys.exit(f"[agentic][strict] no usable measurement: profiled requests="
             f"{profiled!r}, total throughput={tput!r}")
PY
        then
            agentic_err "aggregate has no usable measurement and AGENTIC_STRICT_RESULT=1"
            return 1
        fi
    fi

    # A failed aggregation fails the run only for callers that asked for a
    # trustworthy result; the others keep the earlier best-effort behaviour.
    if [ "$replay_rc" -eq 0 ] && [ "$agg_rc" -ne 0 ] && [ "${AGENTIC_STRICT_RESULT:-0}" = "1" ]; then
        echo '{"submission_valid": false, "reason": "aggregation_failed"}' \
            > "$result_dir/RUN_INVALID.json"
        agentic_err "agentic replay finished but its aggregation failed (run marked invalid)"
        return "$agg_rc"
    fi
    if [ "$replay_rc" -ne 0 ]; then
        # Automated rollback: mark the run invalid, leave logs for triage.
        echo '{"submission_valid": false, "reason": "replay_rc='"$replay_rc"'"}' \
            > "$result_dir/RUN_INVALID.json"
        agentic_err "agentic replay exited $replay_rc (results written, run marked invalid)"
        return "$replay_rc"
    fi
    agentic_log "agentic replay complete -> $result_dir"
}

# --------------------------------------------------------------------------
# DRY_RUN: resolve everything possible without contacting a server, print, exit
# --------------------------------------------------------------------------
agentic_dry_run() {
    local result_dir="$1"
    resolve_trace_loader
    : "${AIPERF_CLI:=aiperf}"
    if [ -z "${MODEL:-}" ]; then MODEL="$(basename "${MODEL_PATH:-<unset>}")"; fi
    build_replay_cmd "$result_dir"
    cat <<EOF
[agentic][DRY_RUN] resolved configuration
  MODEL (aiperf --model) : $MODEL
  MODEL_PATH             : ${MODEL_PATH:-<unset>}
  AGENTIC_PORT           : ${AGENTIC_PORT}
  AGENTIC_CONC           : ${AGENTIC_CONC:-16}
  DURATION               : ${DURATION:-120}
  trace loader / dataset : ${TRACE_LOADER} / ${TRACE_DATASET}
  RESULT_DIR             : ${result_dir}
  harness                : ${AGENTIC_HARNESS}$([ "$AGENTIC_HARNESS" = agentx ] && echo " (agentx-harness==${AGENTX_HARNESS_VERSION})")
  InferenceX pin         : ${INFERENCEX_PIN}
  aiperf pin             : ${AIPERF_PIN}

[agentic][DRY_RUN] assembled command:
$(replay_cmd_display)
EOF
}
