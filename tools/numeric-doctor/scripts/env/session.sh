# The warm session and fan-out -- sourced by scripts/nd for `nd session` and `nd x`.
#
# A session is ONE node held for an investigation by a bounded job (scripts/jobs/session.sh) that made every
# given profile's image usable there; `nd x` then runs a command on that node, in a profile's image, as a job
# step (Slurm: srun --jobid=<session> --overlap -w <node>; SCHED=local: this host) -- the same `nd run` as a
# job's (mounts, env, $ND_REPO / $ND_ART, GPU visibility), without a queue, a node start or an image pull.
# An experiment costs its own runtime plus about a second.  `nd x --fan` runs several commands at once, each
# on its own GPU(s), and queues the rest on the GPUs that free up.
#
# Files (the session's artifact dir = the ND_ENV it was started with):
#   <ART>/jobs/SESSION            the name of the newest session (nd x / status / stop default to it)
#   <ART>/jobs/<name>.job         nd submit's record of the holder job
#   <ART>/jobs/<name>.session     written by the holder on the node: job= node= gpus= images=pulling|ready|failed
#                                 started= life= state=up|ended
#   <ART>/jobs/<name>.busy/       one file per running nd x command: the GPUs it uses (fan-out avoids them)
#   <ART>/jobs/x_<label>_<time>.log, <ART>/jobs/x_<label>_<time>/cmd<i>.log   nd x output
# A REF profile in <ART>/good (nd profile ... --art <ART>/good) finds its parent's session too.

ND_X_TAIL=${ND_X_TAIL:-3}

_ses_secs() {   # walltime [D-]HH:MM:SS | MM:SS | MM -> seconds
  local t=$1 d=0 h=0 m=0 s=0
  [[ $t == *-* ]] && { d=${t%%-*}; t=${t#*-}; }
  IFS=: read -r -a p <<<"$t"
  case ${#p[@]} in 3) h=${p[0]} m=${p[1]} s=${p[2]} ;; 2) m=${p[0]} s=${p[1]} ;; 1) m=${p[0]} ;; *) return 1 ;; esac
  for x in "$d" "$h" "$m" "$s"; do [[ $x =~ ^[0-9]+$ ]] || return 1; done
  echo $(( 10#$d * 86400 + 10#$h * 3600 + 10#$m * 60 + 10#$s ))
}
_ses_abs() { local f=$1; [ -r "$f" ] || nd_die "no profile file $f (an investigation's env.sh: nd profile ... --art <dir>)"
  echo "$(cd -- "$(dirname -- "$f")" && pwd -P)/$(basename -- "$f")"; }
_ses_kv() { sed -n "s/^$1=//p" "$2" 2>/dev/null | tail -n 1; }

# _ses_find [name]: SJD SNAME SID SMK -- the session's jobs dir, name, scheduler id, marker file
_ses_find() {
  local want=${1:-${ND_SESSION:-}} d
  SJD="" SNAME=""
  for d in "${ND_ART_HOST:-}/jobs" "$(dirname -- "${ND_ART_HOST:-/nonexistent}")/jobs"; do
    [ -n "${ND_ART_HOST:-}" ] && [ -d "$d" ] || continue
    if [ -n "$want" ]; then [ -r "$d/$want.job" ] && { SJD=$d SNAME=$want; break; }
    elif [ -r "$d/SESSION" ]; then SJD=$d SNAME=$(head -n 1 "$d/SESSION"); break; fi
  done
  [ -n "$SNAME" ] || nd_die "no session${want:+ $want} for ${ND_ART_HOST:-<no artifact dir>}: nd session start [--images <env.sh> ...]"
  SID=$(_ses_kv id "$SJD/$SNAME.job"); SMK=$SJD/$SNAME.session
  [ -n "$SID" ] || nd_die "session $SNAME: no job id in $SJD/$SNAME.job"
}

_ses_state() {   # the holder job's scheduler state (first word), ND_X_DRYRUN: RUNNING
  [ "${ND_X_DRYRUN:-0}" = 1 ] && { echo RUNNING; return; }
  [ "$SID" = pending ] && { echo SUBMIT_PENDING; return; }
  local s=${SID%%:*}; [ "$s" = "$SCHED" ] || { SCHED=$s; source "$ND_LIB_DIR/sched_$s.sh"; }
  sch_state "$SID" | awk '{print $1}'
}

_ses_left() {   # time left, as the scheduler says (Slurm) or from the holder's start + life
  case $SID in
    slurm:*) squeue -h -j "${SID#slurm:}" -o '%L' 2>/dev/null | head -1 ;;
    *) local st lf; st=$(_ses_kv started "$SMK"); lf=$(_ses_kv life "$SMK")
       [ -n "$st" ] && [ -n "$lf" ] && echo "$(( (st + lf - $(date +%s)) / 60 ))min" ;;
  esac
}

# _ses_busy: GPUs held by running nd x commands (any caller), one comma list per line
_ses_busy() {
  local f p h
  for f in "$SJD/$SNAME.busy"/*; do
    [ -f "$f" ] || continue
    read -r h p _ < <(head -n 1 "$f")
    if [ "$h" = "$(hostname -s)" ] && ! kill -0 "$p" 2>/dev/null; then rm -f "$f"; continue; fi
    sed -n 2p "$f"
  done
}

_ses_line() {
  local st=$1
  echo "ND_SESSION=$SID NAME=$SNAME STATE=$st NODE=$(_ses_kv node "$SMK" | grep . || echo -) IMAGES=$(_ses_kv images "$SMK" | grep . || echo -)" \
       "GPUS=$(_ses_kv gpus "$SMK" | grep . || echo -) LEFT=$(_ses_left | grep . || echo -)" \
       "BUSY=$(_ses_busy | paste -sd' ' | grep . || echo -) STEPS=$(_ses_steps | awk '{print $2}' | paste -sd, | grep . || echo -)"
}
# _ses_steps: "<step id> <ndx-label-i>" for each nd x command running on the session node (Slurm)
_ses_steps() {
  case $SID in slurm:*) squeue -h -s -j "${SID#slurm:}" -o '%i %j' 2>/dev/null | awk '$2 ~ /^ndx-/' ;; esac
}

# _ses_wait_ready <max sec>: 0 ready, 1 failed / ended, 3 still pulling at max
_ses_wait_ready() {
  local max=$1 t0=$SECONDS st im
  while :; do
    im=$(_ses_kv images "$SMK"); st=$(_ses_state)
    [ "$im" = ready ] && [ "$st" = RUNNING ] && return 0
    [ "$im" = failed ] && return 1
    case $st in DONE|FAILED|HELD|STOPPED|CANCELLED*) return 1 ;; esac
    [ $((SECONDS - t0)) -ge "$max" ] && return 3
    sleep 2
  done
}

_ses_single() {   # a one-SSH-session site: srun from the login would hold that session (env.md)
  [ "${SINGLE_SESSION:-0}" = 1 ] && nd_die "SINGLE_SESSION=1: no warm session here (nd x is a blocking srun) -- use nd submit jobs"
  return 0
}

nd_session() {
  local sub=${1:-}; shift || true
  [ "$sub" = start ] && _ses_single
  case $sub in
    start)
      local images=() time=3:00:00 name=session swait=${ND_CALL_BUDGET:-240} gpus=${ND_SESSION_GPUS:-8} f life envs=""
      while [ $# -gt 0 ]; do
        case $1 in
          --images) shift; while [ $# -gt 0 ] && [[ $1 != --* ]]; do images+=("$1"); shift; done ;;
          --time) time=$2; shift 2 ;;
          --name) name=$2; shift 2 ;;
          --wait) swait=$2; shift 2 ;;
          --gpus) gpus=$2; shift 2 ;;
          *) nd_die "nd session start [--images <env.sh> ...] [--time H:MM:SS] [--name NAME] [--wait SEC]: unknown $1" ;;
        esac
      done
      [ -n "${ND_ENV:-}" ] && [ -n "${ND_ART_HOST:-}" ] || nd_die "nd session start: ND_ENV=<ARTIFACT_DIR>/env.sh (the session lives in that artifact dir)"
      [[ $name =~ ^[A-Za-z0-9_.-]+$ ]] || nd_die "nd session start --name $name: letters, digits, . _ - only"
      life=$(_ses_secs "$time") || nd_die "nd session start --time $time: [D-]HH:MM:SS"
      for f in "$ND_ENV" "${images[@]+"${images[@]}"}"; do
        f=$(_ses_abs "$f"); [[ " $envs " == *" $f "* ]] || envs="${envs:+$envs }$f"
      done
      local jd; jd=$(nd_jobs_dir)
      # one session per name: a live one is reused (an agent's second start costs nothing)
      if [ -r "$jd/$name.job" ]; then
        SJD=$jd SNAME=$name SID=$(_ses_kv id "$jd/$name.job") SMK=$jd/$name.session
        case $(_ses_state) in
          RUNNING|PENDING|CONFIGURING|SUBMIT_PENDING)
            echo "SESSION_EXISTS (reused; nd session stop $name for a new one)"; echo "$name" > "$jd/SESSION"
            _ses_wait_ready "$swait"; local r=$?; _ses_line "$(_ses_state)"; return $r ;;
        esac
        mv -f "$jd/$name.job" "$jd/$name.${SID#*:}.job"; [ -f "$SMK" ] && mv -f "$SMK" "$jd/$name.${SID#*:}.session"
      fi
      rm -f "$jd/$name.session"; rm -rf "$jd/$name.busy"
      local t0=$SECONDS out
      # the holder's walltime is the session's lifetime; it ends its own wait 90 s before (cleanup first)
      out=$(ND_SESSION_NAME=$name ND_SESSION_ENVS=$envs ND_SESSION_LIFE=$(( life > 180 ? life - 90 : life )) \
            "$ND_SELF/nd" submit --name "$name" --gpus "$gpus" --exclusive --time "$time" -- session.sh) ||
        { printf '%s\n' "$out"; nd_die "nd session start: the holder job was not submitted"; }
      printf '%s\n' "$out" | grep -v '^ND_JOB='
      echo "$name" > "$jd/SESSION"
      SJD=$jd SNAME=$name SID=$(_ses_kv id "$jd/$name.job") SMK=$jd/$name.session
      _ses_wait_ready "$swait"; local rc=$?
      _ses_line "$(_ses_state)"
      case $rc in
        0) echo "ND_SESSION=$SID NODE=$(_ses_kv node "$SMK") IMAGES=ready secs=$((SECONDS - t0))" ;;
        3) echo "SESSION_STARTING: not ready in ${swait}s (queue or image pull) -- nd session status --wait 240; nd x waits for it too" ;;
        *) echo "SESSION_FAILED: $(_ses_kv failed "$SMK")$(grep -q . <<<"$(_ses_kv failed "$SMK")" || echo "the holder job ended") -- log $(_ses_kv log "$jd/$name.job")"
           tail -n 5 "$(_ses_kv log "$jd/$name.job")" 2>/dev/null ;;
      esac
      return $rc ;;

    status)
      local name="" w=0
      while [ $# -gt 0 ]; do case $1 in --wait) w=$2; shift 2 ;; *) name=$1; shift ;; esac; done
      _ses_find "$name"
      [ "$w" -gt 0 ] && _ses_wait_ready "$w"
      _ses_line "$(_ses_state)" ;;

    stop)
      _ses_find "${1:-}"
      local st; st=$(_ses_state)
      case $st in
        DONE|FAILED|STOPPED) echo "SESSION_STOPPED $SID (already $st)" ;;
        *)
          [ "$SID" = pending ] && { "$ND_SELF/nd" stop "$SNAME"; return; }
          local s=${SID%%:*}; [ "$s" = "$SCHED" ] || { SCHED=$s; source "$ND_LIB_DIR/sched_$s.sh"; }
          sch_stop "$SID" >/dev/null
          echo "stopped=$(date -Is)" >> "$SJD/$SNAME.job"
          # the holder's TERM trap removes the session's containers and exits: the node is free when the job has
          # left the queue -- else (a hung holder) a hard cancel
          local i; for i in $(seq 30); do st=$(_ses_state); case $st in RUNNING|COMPLETING|PENDING|CONFIGURING) sleep 2 ;; *) break ;; esac; done
          case $st in RUNNING|COMPLETING|PENDING|CONFIGURING)
            [ "$s" = slurm ] && scancel "${SID#slurm:}" 2>/dev/null; sleep 3; st=$(_ses_state)" (hard-cancelled)" ;; esac
          echo "SESSION_STOPPED $SID node=$(_ses_kv node "$SMK") STATE=$st" ;;
      esac
      [ "$(head -n 1 "$SJD/SESSION" 2>/dev/null)" = "$SNAME" ] && rm -f "$SJD/SESSION"
      return 0 ;;

    kill)
      # an nd x command whose caller is gone (its shell was SIGKILLed: the step runs on, unseen) or that must end now:
      # its step is cancelled, and the holder removes its container within a minute
      local pat=${1:-}; [ -n "$pat" ] || nd_die "nd session kill <nd x --name label | all> [NAME]"
      _ses_find "${2:-}"
      local id nm k=0
      while read -r id nm; do
        [ -n "$id" ] || continue
        if [ "$pat" = all ] || [[ $nm == ndx-$pat-* ]]; then scancel "$id" && { echo "cancelled step $id ($nm)"; k=$((k + 1)); }; fi
      done < <(_ses_steps)
      echo "SESSION_KILLED steps=$k (containers removed by the holder within ~1 min)" ;;

    *) nd_die "nd session start|status|stop|kill (nd --help)" ;;
  esac
}

# _x_argv <env file> <gpus> <label> <i> <cmd>: XARGV = the command line that runs <cmd> on the session node,
# XCNAME = its container's name.  --timeout runs ON the node, around `nd run`: its TERM reaches nd run, which
# stops the container gracefully.  A TERM to srun instead cancels the step with SIGKILL at once and the
# container (the docker daemon's child) ran on (a probe, 2026-12-17) -- _x_reap and the holder clean that up.
_x_argv() {
  local ef=$1 g=$2 label=$3 i=$4 cmd=$5 node e
  node=$(_ses_kv node "$SMK")
  XCNAME=ndx-${SID#*:}-$label-$i-$RANDOM
  XARGV=()
  case $SID in
    slurm:*) XARGV+=(srun --jobid="${SID#slurm:}" --overlap -w "$node" -N1 -n1 --quiet --unbuffered
                     --kill-on-bad-exit=0 --export=ALL --job-name="ndx-$label-$i") ;;
  esac
  [ -n "$XTIMEOUT" ] && XARGV+=(timeout -k 30 "$XTIMEOUT")
  # shellcheck disable=SC2207
  XARGV+=(env $(nd_profile_unset_args "${ND_ENV:-}" "$ef") ND_ENV="$ef"
          bash "$ND_SELF/nd" run --gpus "$g" --name "$XCNAME" --env "ND_X_I=$i")
  for e in "${XENVS[@]+"${XENVS[@]}"}"; do XARGV+=(--env "$e"); done
  XARGV+=(-- "set -o pipefail; $cmd")
}

# _x_reap <container name>...: remove those containers on the session node (a command killed by a signal, or
# an interrupted nd x: its step died with SIGKILL and its container may still run)
_x_reap() {
  [ $# -gt 0 ] || return 0
  local pre=()
  case $SID in slurm:*) pre=(srun --jobid="${SID#slurm:}" --overlap -w "$(_ses_kv node "$SMK")" -N1 -n1 --quiet) ;; esac
  # shellcheck disable=SC2016
  timeout 60 "${pre[@]}" bash -c 'for r in docker podman; do command -v $r >/dev/null && $r rm -f "$@"; done; true' _ "$@" >/dev/null 2>&1
  return 0
}

# the command's last lines: not nd's banners, not srun's restatement of the rc; one screen line each
_x_tail() { grep -vE '^(\[nd [0-9:]+\] |srun: error: .*: task [0-9]+: )' "$1" 2>/dev/null | tail -n "$ND_X_TAIL" | cut -c1-240 | sed 's/^/  | /'; }

nd_x() {
  local fan=0 gpus=0 per=1 label="" ef="" fanfile="" sess="" cmds=() cefs=() a single=()
  XENVS=() XTIMEOUT=""
  _ses_single
  while [ $# -gt 0 ]; do
    case $1 in
      --fan) fan=1; shift ;;
      --fan-file) fan=1; fanfile=$2; shift 2 ;;
      --gpus) gpus=$2; shift 2 ;;
      --gpus-per) per=$2; shift 2 ;;
      --env) XENVS+=("$2"); shift 2 ;;
      --env-file) ef=$(_ses_abs "$2"); shift 2 ;;
      --name) label=$2; shift 2 ;;
      --timeout) XTIMEOUT=$2; shift 2 ;;
      --session) sess=$2; shift 2 ;;
      --) shift
          if [ $fan = 1 ]; then for a in "$@"; do cmds+=("$a"); cefs+=("$ef"); done; else single=("$@"); fi
          break ;;
      --*) nd_die "nd x: unknown option $1" ;;
      *) [ $fan = 1 ] || nd_die "nd x: the command goes after -- (nd x [--gpus 0] -- '<cmd>'), or use --fan '<cmd1>' '<cmd2>' ..."
         cmds+=("$1"); cefs+=("$ef"); shift ;;
    esac
  done
  [ -z "$XTIMEOUT" ] || [[ $XTIMEOUT =~ ^[0-9]+$ ]] || nd_die "nd x --timeout $XTIMEOUT: whole seconds"
  [[ $per =~ ^[1-9][0-9]*$ ]] || nd_die "nd x --gpus-per $per: a count"
  [ -z "$label" ] || [[ $label =~ ^[A-Za-z0-9_.-]+$ ]] || nd_die "nd x --name $label: letters, digits, . _ - only"
  if [ -n "$fanfile" ]; then   # one command per line; a line `--env-file <path>` switches the profile for the lines after it
    [ -r "$fanfile" ] || nd_die "nd x --fan-file $fanfile: not readable"
    local line cur=$ef
    while IFS= read -r line || [ -n "$line" ]; do
      [[ $line =~ ^[[:space:]]*(#|$) ]] && continue
      if [[ $line =~ ^--env-file[[:space:]]+(.+)$ ]]; then cur=$(_ses_abs "${BASH_REMATCH[1]}"); continue; fi
      cmds+=("$line"); cefs+=("$cur")
    done < "$fanfile"
  fi
  _ses_find "$sess"
  local dfl=${ND_ENV:-}; [ -n "$dfl" ] || nd_die "nd x: ND_ENV=<ARTIFACT_DIR>/env.sh"
  local i; for i in "${!cefs[@]}"; do [ -n "${cefs[$i]}" ] || cefs[$i]=$dfl; done
  # the session must be up and its images ready (a just-started one: wait for it, bounded)
  local st; st=$(_ses_state)
  case $st in RUNNING|PENDING|CONFIGURING|SUBMIT_PENDING) ;;
    *) nd_die "session $SNAME ($SID) is $st (ended: its time was up, it was stopped, or its node failed) -- nd session start" ;; esac
  if [ "${ND_X_DRYRUN:-0}" != 1 ] && [ "$(_ses_kv images "$SMK")" != ready -o "$st" != RUNNING ]; then
    echo "ND_X waiting for session $SNAME ($SID: $st, images=$(_ses_kv images "$SMK" | grep . || echo -))" >&2
    _ses_wait_ready "${ND_X_READY_WAIT:-240}" || nd_die "session $SNAME not ready ($(_ses_state), images=$(_ses_kv images "$SMK")) -- nd session status"
  fi
  local stamp; stamp=$(date +%Y%m%d-%H%M%S)
  label=${label:-x}
  mkdir -p "$SJD/$SNAME.busy"

  if [ $fan = 0 ]; then
    [ ${#single[@]} -gt 0 ] || nd_die "nd x: no command after --"
    local cmd log t0=$SECONDS rc bf b g
    cmd=$(nd_join_cmd "${single[@]}")
    _x_argv "${ef:-$dfl}" "$gpus" "$label" 0 "$cmd"
    if [ "${ND_X_DRYRUN:-0}" = 1 ]; then echo "ND_X_PLAN cmd=0 gpus=$gpus argv=$(printf '%q ' "${XARGV[@]}")"; return 0; fi
    # someone else's nd x on these GPUs: said, not refused (a deliberate co-run is legal)
    for b in $(_ses_busy); do for g in ${gpus//,/ }; do
      [[ ,$b, == *",$g,"* || $b == all || $gpus == all ]] && { echo "ND_X_WARN GPU $g of the session is in use by another nd x ($b)" >&2; break 2; }
    done; done
    log=$SJD/x_${label}_$stamp.log
    bf=$SJD/$SNAME.busy/$$.0; printf '%s %s\n%s\n' "$(hostname -s)" "$$" "$gpus" > "$bf"
    # in the background and waited for: a foreground pipeline would hold a TERM / INT to nd x until the command
    # ends by itself; this way it stops the step, and the container is removed (_x_reap), at once
    "${XARGV[@]}" < /dev/null > >(tee "$log") 2>&1 & local xp=$!
    trap 'kill -TERM $xp 2>/dev/null; wait $xp; _x_reap "$XCNAME"; rm -f "$bf"; echo "ND_X rc=130 interrupted log=$log"; exit 130' INT TERM
    nd_wait_pid "$xp"; rc=$?
    trap - INT TERM
    wait 2>/dev/null   # tee's last lines
    [ "$rc" -gt 128 ] && _x_reap "$XCNAME"
    rm -f "$bf"
    echo "ND_X rc=$rc gpus=$gpus secs=$((SECONDS - t0)) log=$log"
    return "$rc" ;
  fi

  # ---- fan-out: each command on its own GPU group, the rest queued on the groups that free up
  local n=${#cmds[@]} ng slots=() dir pids=() cnames=() slotof=() t0s=() rcs=() k j running=0 ended=0 ok=0 T0=$SECONDS
  [ "$n" -gt 0 ] || nd_die "nd x --fan: no commands"
  ng=$(_ses_kv gpus "$SMK"); [[ $ng =~ ^[0-9]+$ ]] || ng=${NGPUS:-8}
  [ "$per" -le "$ng" ] || nd_die "nd x --gpus-per $per: the session node has $ng GPUs"
  for ((k = 0; k + per <= ng; k += per)); do
    if [ "$per" = "$ng" ]; then slots+=(all); else slots+=("$(seq -s, "$k" $((k + per - 1)))"); fi
  done
  dir=$SJD/x_${label}_$stamp; mkdir -p "$dir"
  echo "ND_X_FAN session=$SID node=$(_ses_kv node "$SMK") cmds=$n slots=${#slots[@]} gpus-per=$per logs=$dir"
  local -A inuse=()
  _slot_free() {   # $1 slot: not ours in use, no GPU of it held by another nd x
    [ -z "${inuse[$1]:-}" ] || return 1
    local b g
    for b in $(_ses_busy_others); do for g in ${slots[$1]//,/ }; do
      [[ ,$b, == *",$g,"* || $b == all || ${slots[$1]} == all ]] && return 1
    done; done
    return 0
  }
  _ses_busy_others() {   # the busy list without this call's own files
    local f p h
    for f in "$SJD/$SNAME.busy"/*; do
      [ -f "$f" ] || continue
      case $(basename "$f") in $$.*) continue ;; esac
      read -r h p _ < <(head -n 1 "$f")
      if [ "$h" = "$(hostname -s)" ] && ! kill -0 "$p" 2>/dev/null; then rm -f "$f"; continue; fi
      sed -n 2p "$f"
    done
  }
  _fan_stop() {
    echo "ND_X_FAN interrupted: stopping $running running command(s)" >&2
    for j in "${!pids[@]}"; do [ -n "${pids[$j]}" ] && kill -TERM "${pids[$j]}" 2>/dev/null; done
    wait; _x_reap "${cnames[@]}"; rm -f "$SJD/$SNAME.busy/$$".*; exit 130
  }
  trap _fan_stop TERM INT
  local next=0 s
  if [ "${ND_X_DRYRUN:-0}" = 1 ]; then
    for ((j = 0; j < n; j++)); do
      _x_argv "${cefs[$j]}" "${slots[$((j % ${#slots[@]}))]}" "$label" "$j" "${cmds[$j]}"
      echo "ND_X_PLAN cmd=$j gpus=${slots[$((j % ${#slots[@]}))]} argv=$(printf '%q ' "${XARGV[@]}")"
    done
    return 0
  fi
  while [ "$ended" -lt "$n" ]; do
    while [ "$next" -lt "$n" ]; do
      s=""; for k in "${!slots[@]}"; do _slot_free "$k" && { s=$k; break; }; done
      [ -n "$s" ] || break
      _x_argv "${cefs[$next]}" "${slots[$s]}" "$label" "$next" "${cmds[$next]}"
      printf '%s %s\n%s\n' "$(hostname -s)" "$$" "${slots[$s]}" > "$SJD/$SNAME.busy/$$.$next"
      "${XARGV[@]}" < /dev/null > "$dir/cmd$next.log" 2>&1 &
      pids[$next]=$!; cnames[$next]=$XCNAME; slotof[$next]=$s; t0s[$next]=$SECONDS; inuse[$s]=1; running=$((running + 1))
      next=$((next + 1))
    done
    sleep 0.5
    for j in "${!pids[@]}"; do
      [ -n "${pids[$j]}" ] || continue
      kill -0 "${pids[$j]}" 2>/dev/null && continue
      wait "${pids[$j]}"; rcs[$j]=$?
      [ "${rcs[$j]}" -gt 128 ] && _x_reap "${cnames[$j]}"
      pids[$j]=""; unset "inuse[${slotof[$j]}]"; running=$((running - 1)); ended=$((ended + 1))
      rm -f "$SJD/$SNAME.busy/$$.$j"
      [ "${rcs[$j]}" = 0 ] && ok=$((ok + 1))
      echo "ND_X cmd=$j rc=${rcs[$j]} gpus=${slots[${slotof[$j]}]} secs=$((SECONDS - t0s[$j])) profile=$(basename "$(dirname "${cefs[$j]}")") log=$dir/cmd$j.log"
      _x_tail "$dir/cmd$j.log"
    done
  done
  trap - TERM INT
  echo "ND_X_FAN_DONE n=$n ok=$ok failed=$((n - ok)) secs=$((SECONDS - T0)) logs=$dir"
  [ "$ok" = "$n" ]
}
