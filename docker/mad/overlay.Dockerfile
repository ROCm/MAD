# CONTEXT {'gpu_vendor': 'AMD', 'guest_os': 'UBUNTU'}
# MAD overlay: what a stack adds beyond its framework's upstream recipe, and the stack's record.
#
# Generic -- no model, stack or GPU names here. Every value comes from compat/rocm.yaml through
# scripts/common/stack/stack.py (`stack.py plan <stack>` prints the full build):
#   UPSTREAM_IMAGE      the image upstream's own recipe built (docker/upstream/<framework>/, verbatim)
#   MAD_SOURCE_WHEELS   pip specs built here from pinned commits ("git+URL@COMMIT"): reproducible,
#                       nothing is published; for pieces no upstream or ROCm wheel covers yet
#   MAD_INDEX_WHEELS    pinned requirements fetched from an index ("name==version")
#   MAD_CHECKS          shell checks the stack requires of the finished image (";"-separated)
#   MAD_STACK_JSON      the resolved stack (name, base, builds, features, deltas) -> /opt/mad/stack.json
ARG UPSTREAM_IMAGE

FROM ${UPSTREAM_IMAGE} AS wheels
ARG MAD_SOURCE_WHEELS=""
ARG MAD_INDEX_WHEELS=""
RUN set -e; mkdir -p /mad/wheels; \
    if [ -n "${MAD_SOURCE_WHEELS}" ]; then \
        command -v cargo >/dev/null 2>&1 || curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y; \
        export PATH="/root/.cargo/bin:${PATH}"; \
        pip wheel --no-deps -w /mad/wheels ${MAD_SOURCE_WHEELS}; \
    fi; \
    if [ -n "${MAD_INDEX_WHEELS}" ]; then pip download --no-deps -d /mad/wheels ${MAD_INDEX_WHEELS}; fi; \
    ls -l /mad/wheels

FROM ${UPSTREAM_IMAGE}
COPY --from=wheels /mad/wheels /tmp/mad-wheels
RUN set -e; if ls /tmp/mad-wheels/*.whl >/dev/null 2>&1; then pip install --no-deps /tmp/mad-wheels/*.whl; fi; \
    rm -rf /tmp/mad-wheels
ARG MAD_CHECKS=""
RUN set -e; [ -z "${MAD_CHECKS}" ] || bash -ec "${MAD_CHECKS}"
ARG MAD_STACK_JSON="{}"
# The stack as resolved, plus the versions the image really holds (the feature rules read these).
RUN mkdir -p /opt/mad && MAD_STACK_JSON="${MAD_STACK_JSON}" python3 -c 'import json, os; from importlib import metadata; \
s = json.loads(os.environ["MAD_STACK_JSON"] or "{}"); \
s["installed"] = {d.metadata["Name"].lower(): d.version for d in metadata.distributions() if d.metadata["Name"]}; \
json.dump(s, open("/opt/mad/stack.json", "w"), indent=1, sort_keys=True)'
