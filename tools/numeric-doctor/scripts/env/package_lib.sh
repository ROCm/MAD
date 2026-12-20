# The runtime a package's run.sh bakes in -- shared by the capture-to-reproducer job (5b's repro-<G>, the kernel
# capsule's repro-kernel) and modcheck_package.sh (step4-lockstep.md's module reproducer). Sourced after lib.sh,
# in a job (the profile loaded: IMAGE, RUNTIME, EXTRA_ENV, ...).
# ---- the runtime a package's run.sh bakes in (5b's repro-<G>, the kernel capsule's repro-kernel) ----
# bake_runtime: img, site_cmd, natv, rt_bake from this job's profile; runtime_lines: the run.sh lines.
bake_runtime() {
  img=${IMAGE:-${SIF:-}}
  # What reproduced, baked into run.sh as defaults: without them a vendor's
  # `sbatch run.sh` (no profile) took RUNTIME=auto -> podman on an apptainer site's node -> a registry pull with
  # no network.  Each default applies only where it can work (the runtime is installed, the SIF
  # exists); the caller's RUNTIME= / SIF= / IMAGE= / APPTAINER_FLAGS= / DOCKER_AS_USER= still override.
  site_gpus=""; [ -n "${SLURM_GPUS_FLAG:-}" ] && site_gpus=${SLURM_GPUS_FLAG//\{n\}/8}
  site_cmd=""; [ "${SCHED:-}" = slurm ] && site_cmd="sbatch ${SLURM_ARGS:-}${site_gpus:+ $site_gpus} run.sh"
  # A native package needs the venv the model ran in -- nothing to auto-detect -- so run.sh records
  # it; EXTRA_ENV (e.g. a library path the model needed) goes in on every runtime: the package's
  # run.sh is verified under env -i below.
  natv=""
  # the SIF the job really used: a profile resolves it from SIF_DIR + IMAGE, so SIF is often
  # unset -- baking only an explicit SIF left the package's run.sh without one
  sif_used=${SIF:-}
  [ "$RUNTIME" = apptainer ] && [ -z "$sif_used" ] && sif_used=$(_apt_sif 2>/dev/null)
  if [ "$RUNTIME" = native ]; then
    img="venv ${VENV:-${CONDA_ENV:+conda:$CONDA_ENV}}"; [ "$img" = "venv " ] && img="host python3 ($(command -v python3))"
    natv="export RUNTIME=\${RUNTIME:-native}   # no container: the model's own Python environment
export VENV=\${VENV:-${VENV:-}}
export CONDA_ENV=\${CONDA_ENV:-${CONDA_ENV:-}}"
  fi
  # Every runtime knob the profile set, so the package's run.sh -- verified below with no profile --
  # runs the container the way the job did: DOCKER_AS_USER=0 alone was once lost and every copy
  # died at `import aiter` (2026-11-19).  Site paths (PROJ, CONTAINER_PROJ, SIF_DIR, EXTRA_MOUNTS)
  # are not baked: another site has other paths; EXTRA_MOUNTS is named in a comment.
  rt_bake=""
  for v in DOCKER_AS_USER DOCKER_PULL DOCKER_SHM DOCKER_ARGS DOCKER_ENTRYPOINT \
           PODMAN_ARGS PODMAN_SHM PODMAN_ENTRYPOINT APPTAINER_FLAGS; do
    [ -n "${!v+x}" ] || continue
    rt_bake+="export $v=\${$v-$(printf '%q' "${!v}")}   # the profile's"$'\n'
  done
  [ -n "${EXTRA_MOUNTS:-}" ] && rt_bake+="# the profile also mounted (site paths, not baked): EXTRA_MOUNTS=$EXTRA_MOUNTS"$'\n'
}
runtime_lines() {
  # a site file only when this job had one: `[ -f "/nonexistent" ] && export SIF=""` read as a
  # broken placeholder to a vendor (2026-11-20)
  local sifl="" tarl=""
  [ -n "${sif_used:-}" ] && sifl="[ -n \"\${SIF:-}\" ] || { [ -f \"$sif_used\" ] && export SIF=\"$sif_used\"; }   # this site's SIF; else built/pulled from IMAGE"
  [ -n "${IMAGE_TAR:-}" ] && tarl="[ -n \"\${IMAGE_TAR:-}\" ] || { [ -f \"$IMAGE_TAR\" ] && export IMAGE_TAR=\"$IMAGE_TAR\"${IMAGE_ID:+ IMAGE_ID=$IMAGE_ID}; }   # this site's image archive (a node without the image, or with another build${IMAGE_ID:+ than IMAGE_ID})"
  cat <<EOF
export ND_REPO_HOST=\$HERE ND_ART_HOST=\$HERE
export IMAGE=\${IMAGE:-${IMAGE:-${SIF:-}}}
# the runtime that reproduced, where it is installed (else the first of docker / podman / apptainer)
[ -z "\${RUNTIME:-}" ] && [ -z "\${ND_ENV:-}" ] && command -v ${RUNTIME:-none} >/dev/null 2>&1 && export RUNTIME=${RUNTIME:-}
${sifl}
${tarl}
[ -n "\${IMAGE_BUILD_DIR:-}" ] || { [ -f "\$HERE/image/Dockerfile" ] && export IMAGE_BUILD_DIR=\$HERE/image; }   # a locally built image: built from image/ where it neither loads nor pulls
$natv
export EXTRA_ENV=\${EXTRA_ENV-'${EXTRA_ENV:-}'}   # env the model needed, passed to every copy
${rt_bake}
EOF
}
# localize_extra_env <dir>: a profile EXTRA_ENV value that is a path in the artifact dir (aiter's JIT cache,
# AITER_JIT_DIR=<ART>/aiter_jit) does not exist where the package runs, and the package's container mounts only the
# package: the value becomes $ND_ART/<rel> (nd resolves it per run: the job's artifact dir here, the package dir
# there) and the directory is copied into <dir>. 2026-12-16: a module package died at `import aiter` (cannot
# create the investigation's cache dir), as did a hand-built one in the blind run before it.
localize_extra_env() {
  local kv k v rel out="" art=${ND_ART_HOST:-}
  [ -n "$art" ] || return 0
  for kv in ${EXTRA_ENV:-}; do
    k=${kv%%=*}; v=${kv#*=}
    if [[ $v == "$art"/* ]]; then
      rel=${v#"$art"/}
      [ -e "$art/$rel" ] && mkdir -p "$1/$(dirname -- "$rel")" && cp -r -- "$art/$rel" "$1/$rel"
      kv="$k=\$ND_ART/$rel"
    fi
    out+="${out:+ }$kv"
  done
  EXTRA_ENV=$out
}

# ship_runtime <dir>: the runtime layer (nd + env) and a locally built image's build context
ship_runtime() {
  localize_extra_env "$1"
  mkdir -p "$1/scripts/env/profiles" "$1/scripts/jobs"
  cp -- "$ND_REPO_HOST/scripts/nd" "$1/scripts/" && chmod +x "$1/scripts/nd"
  cp -- "$ND_LIB_DIR"/lib.sh "$ND_LIB_DIR"/runtime_*.sh "$ND_LIB_DIR"/sched_*.sh "$ND_LIB_DIR"/zstdcat.py "$1/scripts/env/"
  cp -- "$ND_LIB_DIR"/profiles/local-*.env "$1/scripts/env/profiles/"
  # A locally built image (build_image.sh) is in no registry: ship its build context, so the
  # package's run.sh builds it off-site (runtime_docker.sh IMAGE_BUILD_DIR).  The site's IMAGE_TAR
  # path, baked in, exists only here (2026-11-20, sglang: the package did not run off-site).
  if [ -n "${IMAGE_BUILD_DIR:-}" ] && [ -f "$IMAGE_BUILD_DIR/Dockerfile" ]; then
    cp -r -- "$IMAGE_BUILD_DIR" "$1/image" || return 1
  fi
}
