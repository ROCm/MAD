# Step 7, conditional: a fault below user space (runtime, GPU driver, Linux kernel)

Track (a) of step 7 follows this file when the data is already wrong before any GPU kernel computes on
it, and the cause may be the Linux memory manager, the GPU kernel driver (amdgpu and its compute part,
KFD), or how the ROCm runtime hands host memory to the driver. The step-7 loop, budget, ledger and
`hypotheses.md` rules stay as in `step7-rootcause.md`; this file says which experiments separate which
layers and how to read them. Track (b) (the mutation sweep) does not apply: no GPU kernel is at fault.
Sections 1–2 also serve step 5N: read them **before** you build a copy reproducer.

**Enter when** (any of):
* a capsule at a copy: a copy into the GPU delivered non-finite values
  from a finite source;
* the 5N reproducer of a copy hits (`NATIVE_KERNEL_BUG` on a copy: finite source, wrong destination);
* the first bad values are whole host pages of foreign content (code, text, zeros, another buffer's data);
* the rate follows the machine, not the model: load from other processes, the node, the number of
  processes or GPUs; a quiet node gives 0.

**Leave for `step7-rootcause.md` track (a)/(b)** when a GPU kernel writes the bad values: damage in
lanes, tiles or rows, values from arithmetic (`Inf - Inf`, overflow), a fix by swapping the kernel.

**The result** (`<ROOT_CAUSE>`) names three levels, each with its evidence class (section 7):
* **component** -- the layer that is wrong (the runtime, the driver, the kernel's memory manager, the hardware);
* **site** -- the function and the code branch at the version that ran;
* **mechanism** -- the sequence of events that breaks a contract (what the code promises, and how that
  promise fails).

A workaround that removes the corruption (e.g. a staging copy) shows **which path** is involved, not
**which layer** is wrong. Do not stop there.

## Plan for a 60-minute step-7 budget

| minutes | do | leave with |
|---|---|---|
| before step 7 (5N/6), at most ~25 min | sections 1–2: bytes, a copy reproducer, its **rate**, and the strength gate (2) | a reproducer strong enough for the arms, or the decision to use fewer arms |
| 0–10 | section 3: check **on the node** which route the bad copy takes (logs, `strace`), then fill the path table from the source where you have it | the route, with the setting that selects each branch, checked |
| 10–40 | section 4: two or three powered one-variable arms, most informative first (run next to a control, see *Order in time*, so they fit); read the source of the branch an arm switches (6) while the arms run | the layer and the branch, with counts at the independent unit |
| 40–50 | section 7: one prediction test of the mechanism you read in the source, if it fits | *supported* / *not supported* |
| 50–60 | `ROOT_CAUSE.md` with the evidence table (7); next experiments that need root or more time | an honest result |

An arm you cannot power in its slot is not run: say so, and run the next most informative one.

## Permissions and safety (before the first experiment)

```bash
sysctl kernel.dmesg_restrict kernel.kptr_restrict kernel.perf_event_paranoid
ls -ld /sys/kernel/tracing; cat /proc/sys/kernel/modules_disabled; id
cat /sys/kernel/security/lockdown /sys/module/module/parameters/sig_enforce
```

| experiment | needs | when not allowed |
|---|---|---|
| bytes, reproducer, A/B with environment switches | `/dev/kfd` + `/dev/dri` (groups `video`/`render`); a container is fine | -- |
| one-GPU arm | docker, a container with `/dev/kfd` and one `/dev/dri/renderD<minor>` (no `--privileged`) | none: no environment variable reduces what the driver binds (section 4) |
| `dmesg` | `kernel.dmesg_restrict = 0`, or root | ask the node owner for the kernel log of the job's window |
| `/proc/vmstat`; `/sys/class/kfd/kfd/proc/<pid>/` | none; the second needs the host PID namespace (`docker run --pid=host`) | -- |
| kprobes / ftrace, bpftrace | root on the host, or a `--privileged` container | no trace: the site and mechanism stay *inferred* or *supported* (7) |
| optional arms: another kernel, THP or compaction settings, IOMMU mode | root, often a reboot | leave out, say so |
| load a patched module | root, `modules_disabled = 0`, lockdown `[none]` and `sig_enforce` `N` (or a signing key) | deliver the patch unrun (step 8 labels it) |

* `--privileged` is root on the host, and `docker` group membership gives it: ask the node owner first,
  as for any step-1 threshold beyond the user's allocation.
* **Dumps** of corrupted data can hold other users' data (heap, page cache, secrets): keep them in
  `<ARTIFACT_DIR>`, never in a report; quote only short excerpts you have read.
* **Device-to-host tests** write into pages that may belong to other processes (page cache, files): only
  on a drained, exclusive node; get it rebooted afterwards. Host-to-device tests only read.
* **Load generators** can start the OOM killer: exclusive node, as every step-7 experiment. Without `dmesg`,
  watch `oom_kill` in `/proc/vmstat`.
* Under Slurm a job may get a private `/tmp` that docker cannot see: build and mount from a shared
  directory (`<ARTIFACT_DIR>`), not `/tmp`.

## 1. Byte forensics

* **Dump** both buffers raw and the host-side address, e.g.
  `open('bad.bin','wb').write(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())` for the
  destination and the source, and `src.data_ptr()` (H2D) or `dst.data_ptr()` (D2H). A capsule with
  values (`NAN_CAPTURE_DATA=1`) holds the copy's source (`capsule_operands.py`: `c.args`), but of the
  destination only its shape and non-finite counts (`c.out`): dump the destination in the reproducer.
* **Geometry:** for each bad range, `(host_address + offset) % page_size`. Ranges that start and end on
  host page boundaries (4 KiB; 2 MiB if the host buffer sits in a transparent huge page: `AnonHugePages` in
  `/proc/<pid>/smaps` for that address) mean the device moved whole pages: memory movement, not
  compute. Not page-aligned -> back to `step7-rootcause.md` (a GPU kernel or a user-space race). Device pages
  and copy-engine chunks are page-sized too: in the reproducer, also copy from a host buffer that starts off a
  page boundary (e.g. +256 B); damage that follows the **host** pages then points at the host side.
* **Content:** zeros (a fresh page); readable text (`strings -n 8 bad.bin`); GPU code
  (`python3 -c "b=open('bad.bin','rb').read(64); print(' '.join('0x%02x'%x for x in b))" > bad.hex;
  /opt/rocm/llvm/bin/llvm-mc --disassemble -triple=amdgcn-amd-amdhsa -mcpu=<gfx> bad.hex`); a buffer of your
  own (stamp every buffer with a tag -- owner and counter -- before you free or reuse it: the tag dates it).
* **Origin:** `python3 <REPO_ROOT>/scripts/page_search.py --host-address <host address of bad.bin's first byte>
  bad.bin /opt/rocm/lib <site-packages> <data dir>` (`PAGE <i> in <file>`; it cuts pages at the host page
  boundaries and reports the head and tail bytes it did not search and every file it could not read; `--unaligned`
  also finds copies at any file offset, slowly; no match is not proof of anything, see its help).
* Ledger: `<geometry>, <content>, <owner if found>` -> one line in `hypotheses.md`.

## 2. A copy reproducer, its rate, and the strength gate

Remove the framework: a program that copies the way the model copies -- same direction, host memory kind
(pageable, pinned for life, registered per copy, managed), size range, async on several streams, several
threads and processes -- and checks **every** copy word by word against a per-copy pattern (on the GPU, so the
check is cheap), stamps the host buffer with a tag before freeing it, and prints one `MISMATCH` line per bad copy
(offset of the first bad byte, bad words, a `CLOCK_MONOTONIC` start/end) and a last line `<bad>/<copies>`. Take
the 5N reproducer's copy as the spec. Run it with `native_run.sh`-style placement (several copies per GPU) and
ledger the versions it ran with.

* **The trigger, from measurement:** log the node's counters during a model run that hits, on the same clock as
  the bad copies: memory (`MemAvailable`; `/proc/vmstat`: reclaim, compaction, migration, THP, `oom_kill`), the
  processes and their GPUs, and the hardware's error counters (EDAC `ce_count`/`ue_count` under
  `/sys/devices/system/edac/mc/`, PCIe AER counters under `/sys/bus/pci/devices/<bdf>/aer_dev_*`, the GPU's RAS
  error counts from `amd-smi`). Find the counter that moves with the hits and reproduce that condition, not a
  guessed one. One tool for host memory load: `python3 <REPO_ROOT>/scripts/host_pressure.py --target-gb <gb> --seconds <s>` (several in
  parallel; `<gb>` is an absolute `MemAvailable` target: start high, about 10% of `MemTotal`, and lower it while
  `dmesg` shows no OOM kills; it prints the vmstat churn every 10 s).
* **Rate:** `<bad>/<copies>` per arm, and how the hits fall in time (one per minute, or bursts). Note the
  **burst period**: section 4 needs it.
* **Valid** when: no load gives 0; the known workaround gives 0; the bad pages look like the model's.
* **Strength gate (before step 7).** Count in the independent unit of section 4 (when hits come in bursts, a
  burst is one event). With control rate `r` per unit, `power.py <r> --floor 1` gives the units an arm needs for
  about 30 expected events (without `--floor 1` it never asks for fewer than 1000, a floor for per-run rates);
  convert to minutes per arm at the reproducer's pace, control time included (an arm next to
  a control, 4, costs no extra time). If one arm needs more than about 12 minutes: first raise the rate -- more of the measured trigger, more
  copy processes, longer copies of the hitting size, the model's allocator -- for at most ~15 minutes, measuring
  the rate after each change. Still too weak: plan only the two most informative arms (4), or use the model as
  the vehicle (trials, 4), and write the decision in the ledger before step 7. Do not start arms that cannot
  reach `POWER=CLEAN`; a guessed trigger that does not raise the rate is not the trigger.
* **0 under load:** match the model more closely (sizes, the model's allocator, including an `LD_PRELOAD`ed
  one, processes, threads, streams); short repeated runs if the model's hits cluster at load time. Still 0 after
  10x the copies you expected to need: use the model or the 5N reproducer as the A/B vehicle and ledger that no
  copy reproducer exists.

## 3. The call path, and which path each setting really takes

**Consider every route, not only one.** Host memory reaches the GPU by several routes, each with its own
runtime and driver code. From the sources of the versions that ran, write the path of one bad copy from the API
to the driver ioctl, and mark at each layer the setting or condition that selects each branch (search each layer
for the environment variables and flags it reads, e.g. `getenv`, a flags table). For ROCm the layers are the HIP
runtime (`ROCm/clr`, ROCclr), ROCr (`ROCm/ROCR-Runtime`), the thunk (`libhsakmt`, same repo), and KFD/amdgpu
(the driver package or the kernel tree, 6). One row per route, filled for your copy:

| route (host memory kind) | framework (PyTorch) | runtime: how it hands the memory down | thunk / ioctl | driver code that owns the pages' GPU mapping |
|---|---|---|---|---|
| pageable, small copy | a plain tensor, `non_blocking` or not | staged through a runtime buffer, or pinned per copy (size threshold: find it) | ... | ... |
| pageable, large copy | same | pinned per copy, or staged (same threshold) | ... | ... |
| pinned for its life (`hipHostMalloc`) | `pin_memory()`, the caching host allocator | allocated by the runtime | ... | ... |
| registered (`hipHostRegister`) | a host-register option, extensions | registered by the user | ... | ... |
| managed / unified memory | rarely by default | migrated or mapped on demand | ... | ... |

A layer may offer more than one way for the same route (e.g. two ways to register host memory with the driver,
chosen by a setting or by support on the device, with a silent fallback): write every way in the row. Each arm of
section 4 sends the copy down one of them.

Then **check** each branch on the node (an environment switch the runtime ignores is a silent no-op arm). This
works without any source, so do it first:
* the driver calls a copy makes: `strace -f -e trace=ioctl -o <ARTIFACT_DIR>/ioctl.txt <reproducer>` (the ioctl
  request names show which registration and mapping calls run, per route and per arm);
* pinning vs staging: `AMD_LOG_LEVEL=4 ./copy_repro ... 2>&1 | grep -c "Pinned resource"` -- many lines when
  copies are pinned, none when they are staged;
* runtime mode: `gcc -O2 <REPO_ROOT>/scripts/hsa_mode.c -I/opt/rocm/include -L/opt/rocm/lib
  -lhsa-runtime64 -o <ARTIFACT_DIR>/hsa_mode`, then run it with each arm's environment; it prints
  `svm_supported=<0|1> ... xnack_enabled=<0|1> ... gpu_agents=<n>`;
* the thunk's own choices and fallbacks: `HSAKMT_DEBUG_LEVEL=7` prints its debug lines;
* the GPUs the driver binds to a process: while it runs, `ls /sys/class/kfd/kfd/proc/<pid>/ | grep -c
  '^vram_'` (one entry per GPU).

## 4. Layer bisection by A/B

Each arm changes **one** thing. Pick the arms from the path table (3); the list does not rank the layers:

| arm | change | separates |
|---|---|---|
| staging | `GPU_PINNED_MIN_XFER_SIZE` above the largest copy (MiB) | pin-per-copy route vs a staged copy |
| pinned source | `hipHostMalloc` source | registration per copy vs memory pinned for its whole life |
| registered source | `hipHostRegister` per copy | the runtime's own transient pin vs the same driver registration |
| runtime bypass (optional) | copy through ROCr directly (`hsa_amd_memory_lock` + `hsa_amd_memory_async_copy`) | the HIP runtime vs ROCr and below |
| registration mode | `HSA_USE_SVM=0` | the thunk's two ways to register host memory with the driver (user space changes too) |
| driver fault mode | `HSA_XNACK=1` | the same user-space copy path; the driver handles GPU access to host pages differently |
| copy engine | `HSA_ENABLE_SDMA=0` | SDMA engines vs blit kernels |
| one GPU | container with `/dev/kfd` + one `/dev/dri/renderD<minor>` | the driver works for 1 GPU per process instead of all |

**Which arm first.** The one that splits the remaining candidates most evenly and changes one layer only. Once
an arm has shown the route (e.g. staging clean), take the arms below it. When reading results, an arm that
changes only the driver side is more specific evidence than one that also changes user space -- check with 3
that it really left user space unchanged.

* **One GPU needs device isolation.** `HIP_VISIBLE_DEVICES` / `ROCR_VISIBLE_DEVICES` filter in user space;
  the driver still binds every GPU the process can open (check 3). A Slurm job with one GPU (`--gres=gpu:1` on a
  site with device cgroups) isolates without docker; check the `vram_` count. With docker, render minors:
  `/sys/class/kfd/kfd/topology/nodes/<n>/properties` (`drm_render_minor`, nodes with `simd_count > 0`):
  ```bash
  docker run --rm --device=/dev/kfd --device=/dev/dri/renderD<minor> \
    --group-add $(stat -c %g /dev/dri/renderD<minor>) --group-add $(stat -c %g /dev/kfd) \
    -v <ARTIFACT_DIR>:<ARTIFACT_DIR> <image> <ARTIFACT_DIR>/hsa_mode       # gpu_agents=1
  ```
  (numeric group ids: the image may have no `render` group).
* **Side effects:** `HSA_XNACK=1` changes the process's XNACK mode (code objects built `xnack-` may not load
  on some GPUs; copies can be slower; check `dmesg` for GPU faults during that arm -- an arm with faults is
  compromised, not clean); the one-GPU container gives the runtime fewer agents. Compare per copy, check with 3
  that the arm took effect.
* **Same trigger in every arm.** Arms change timing. Ledger per arm the counter that tracks the hits (2) and the
  copies; recompute the power of a "clean" arm at the trigger that arm got (the hit rate may fall faster than the
  trigger), else raise that arm's load and repeat.

**Order in time.**
* Steady trigger: one arm at a time, ABBA (`A B B A`; three arms `A B C C B A`), each block long enough for its
  share of the expected hits.
* **Bursty trigger** (hits come in bursts, section 2): sequential blocks shorter than a few burst periods are
  unreadable. Use many short alternating blocks (`A B A B ...`, each block a few burst periods), or run the
  control and the arm **at the same time** on different GPUs or processes, under one load. This also fits three
  arms into a 30-minute slot. Two checks: the control's rate alone and next to the arms must agree (processes in
  different runtime modes on one node may affect each other), and a second run swaps the GPUs between arms and
  control, so that a GPU or slot effect shows.

**Reading** (an arm that changes only the driver side outranks one that also changes user space):

| result | conclusion | next |
|---|---|---|
| staging still fails | not (only) the pin-per-copy route | other routes (registered, managed memory); re-check 1 |
| staging clean | the pin-per-copy route is involved; layer open | registered source, bypass |
| registered source clean | the runtime's transient pin handling | read the HIP runtime source of the release |
| registered source (and bypass) fail | below the runtime's pin handling ("ROCr or below") | registration mode, driver fault mode, one GPU |
| registration mode changes the result | the fault is in or below one of the two registration ways, or in their user-space caller (the thunk changed too); the setting is also a workaround | driver-only arms; then read both ways, user space and driver (6) |
| registration mode does not change the result | code both registration ways share (the copy engine, the IOMMU, core memory management) or a layer above the thunk | copy engine arm; optional kernel arms; 5 |
| driver fault mode or one GPU changes the result | the driver's handling of host pages under the copy (user space unchanged) | 5, 6 on that driver code |
| copy engine changes the result | the SDMA path | trace job submission (5) |
| mixed (e.g. one arm of a pair clean, the other not) | check with 3 that both took their path; repeat both; two findings are possible | -- |

**Statistics** (written in `hypotheses.md` before the runs):
* **Count at the level of independent events.** Copies inside one burst are not independent; nor are the copies
  of one process slot or the trials of one wave. Decide the unit before the run (burst, process or GPU slot,
  trial, wave) and give the counts at that unit next to the per-copy counts. A per-copy p-value with clustered
  hits overstates: e.g. 120 of 300k copies vs 0 of 300k (p ~ 1e-36 per copy) can be 3 of 6 process slots vs
  0 of 6 (p = 0.18).
* each arm sized by `power.py <control rate> --floor 1`; a 0 is CLEAN only if `power.py <control> --clean <arm>`
  says `POWER=CLEAN` (at the arm's own trigger); a null result without power is "not tested", not "clean";
* a difference: `python3 <REPO_ROOT>/scripts/ab_stats.py <arm> <control>` (arm first): two-sided Fisher p < 0.05
  at the independent unit, and the sign written beforehand; several arms against one control: p x the number
  of arms;
* drift: the control blocks of one run within 2x in rate when each block has at least ~20 hits (fewer hits:
  Poisson noise alone exceeds 2x); at millions of copies normal drift is "significant" as a p-value; claim only
  effects well above the drift;
* model trials (rare hits): one arm per wave, waves alternating, NaN per **ended** trial, and the same
  direction in waves with >= 1 hit (Fisher on waves too): trials of one wave share the node's state.

## 5. Kernel-side evidence

* **dmesg** in the job's window: `dmesg -T | grep -iE 'amdgpu|kfd'`. A silent data corruption logs
  nothing; GPU page faults and `Queue preemption failed` in the same window are related
  symptoms, not proof. Compare the **rate** of each message between arms; the same message in both arms can
  still differ in rate. Hardware error counters (2) before and after each arm.
* **vmstat** every few seconds, on the same clock as the bad copies.
* **kprobes** (root; tracefs `/sys/kernel/tracing`). Probe the driver functions on the path of 3 and pair
  each entry with its return:
  * a function without a symbol (`grep -E ' <function>(\s|$)' /proc/kallsyms` prints nothing) is inlined: probe
    its caller;
  * x86-64 arguments are `%di, %si, %dx, %cx, %r8, %r9`; a field is `+<offset>(%si)` -- offsets of core
    kernel structs from the host's headers (`/lib/modules/$(uname -r)/build/include/linux/...`), of driver
    structs from the driver source of the exact version (out-of-tree modules usually have no BTF);
  ```bash
  T=/sys/kernel/tracing
  cleanup(){ echo 0 > $T/tracing_on; echo 0 > $T/events/nd/enable; echo '-:nd/f' >> $T/kprobe_events; echo '-:nd/f_ret' >> $T/kprobe_events; }
  trap cleanup EXIT
  echo mono > $T/trace_clock; echo > $T/trace                               # empty buffer, loss counters 0
  echo 'p:nd/f <function> arg1=%di:x64 arg2=%si:x64' >> $T/kprobe_events
  echo 'r128:nd/f_ret <function> ret=$retval:s32' >> $T/kprobe_events     # r128: 128 calls in flight
  echo 1 > $T/events/nd/enable; echo 1 > $T/tracing_on
  cat $T/trace_pipe > <node-local disk>/trace.txt &                         # not NFS: a stream can stall
  # ... the reproducer ...
  echo 0 > $T/tracing_on; cat $T/kprobe_profile                              # hits and MISSED per probe
  grep -E 'overrun|dropped' $T/per_cpu/cpu*/stats | grep -v ': 0$'          # events lost in the ring buffer
  grep -c 'LOST' <node-local disk>/trace.txt                                 # gaps marked in the stream
  ```
  * **nothing lost**: 0 missed per probe in `kprobe_profile` (probes that did not run), 0 `overrun` and
    `dropped events` in every `per_cpu/cpu*/stats` and no `CPU:<n> [LOST ... EVENTS]` line in the trace (events
    the ring buffer lost before `trace_pipe` read them). Else raise `$T/buffer_size_kb` (per CPU) or probe fewer
    functions, and repeat: with a gap the trace cannot show that something did not happen;
  * pair entry/return by task (the `pid` of each line) and order; arguments only on the entry;
  * match the reproducer's `MISMATCH` timestamps (trace clock `mono`) and host addresses;
  * **window test with a control:** for each bad copy, does the suspect event overlap it? Repeat with the
    windows shifted by more than the burst period, many times (or a circular shift of the whole timeline): the
    real windows must match far more often than the shifted ones. Without root the same test works on what you
    can log (vmstat counters, your own events).

## 6. The source and its history

* **Which source.** Read the version that ran. In this order: the source the person provides for the run
  (a path in the prompt or a step-1 answer -- use it, read-only); on the node, the DKMS source if installed
  (`/usr/src/amdgpu-<version>/`) and the host kernel headers (`/lib/modules/$(uname -r)/build`); the public
  repositories at the release tag. Code newer than the
  version that ran (a later tag, upstream) answers "is it fixed later?", not "what ran": label it so. No source
  at all: say so; the route (3, from `strace` and the logs) and the layer (4) can still be shown, the site and
  the mechanism stay unproven.
* **Version.** Out-of-tree driver: the packages name the release (`rpm -qa | grep -i amdgpu` /
  `dpkg -l | grep -i amdgpu`; `modinfo -F filename amdgpu` under `extra/` or `updates/`), i.e. a release tag
  of the driver repository. Unsure between two tags: `git diff <tagA> <tagB> -- <file>` -- if the code you read
  is the same in both, it does not matter. In-tree driver: the kernel source of `uname -r` (the distribution's
  source package). No exact tag: the nearest public one, labelled.
* **Large trees.** Search narrowly: first the directories of the path table (3), then grow. With git:
  `git grep -n '<pattern>' <tag> -- <dirs>`; without: `grep -rn --include='*.c' '<pattern>' <dirs>`.
* **Where to start:** the code that the arm of 4 which changed the result switches on or off. Host memory used
  by a device has a life cycle; each stage is a candidate, with equal weight until an arm separates them:

  | stage | what to find in the source (for the route of 3) |
  |---|---|
  | registration / pin | the ioctl handler of the registration call (from the `strace` names), what it pins or records |
  | DMA mapping | where the pages are mapped for the device (DMA / IOMMU mapping) and unmapped |
  | GPU page tables | where the device mapping is written, updated and flushed |
  | change of the host pages | how the driver learns that host pages move or go away (in Linux: interfaces such as MMU notifiers -- `grep -rn 'mmu_interval_notifier_ops\|mmu_notifier_ops' <driver dirs>`, one row per registrant), and what the kernel's interface contract demands (its header) |
  | copy submission and completion | how the copy is queued, fenced, and when the runtime may reuse the memory |
  | release | unpin, unregister, unmap; what happens if the device still uses the pages |

  On the stage the arms point at, read every return path and check that its promise holds in each: early
  returns, error paths, two calls at the same time, a call while the device is using the memory.
* **Kernel, driver or hardware?** A layer that follows its interface contract is not at fault because a
  later layer misuses the result (e.g. the kernel reusing a page after the driver told it the page is free).
  Blame the kernel only when a driver path that keeps its contract still loses, or the optional kernel arms change
  the result; suspect the hardware when the error counters of 2 move with the hits.
* **The twin code path.** Drivers often implement one idea twice (two ways to register the same memory, two
  queue or engine types, two generations of a structure). When an arm of 4 separates two such paths, read both
  side by side: a difference in how each keeps the same promise is a lead, not a proof. Search the sibling
  files for the same pattern and, if you have history, its log (`git log --oneline -G'<pattern>' <tag> --
  <twin file>`): a fix applied to the twin and never to your copy is both evidence and the shape of the patch.

## 7. From a proven branch to a supported mechanism, and honest labels

An arm proves a **branch**: "with this switch the fault goes away". A mechanism read in the source is a
**hypothesis** until an experiment tests it. Without root:
* **Write the mechanism as a prediction** that changes only its precondition, and test it as an arm: e.g. if it
  needs two events to overlap, change how often they overlap at the same total volume; if it needs a timing
  window, widen or narrow it; if it needs a size, a mode or an order, change that; if one of two twin paths lacks
  a guard the other has, the twin arm (4) is already the test. Two levels give a contrast, three or more a
  dose-response. A change in the predicted direction (powered, at the independent unit) is **supported**; a
  powered null is **not supported**; an unpowered null is **not tested**.
* **Proven** needs a trace that shows the event at the bad copies (5, window test with control) or a patched
  module that removes the fault (section 8).
* In `ROOT_CAUSE.md`, one table:

  | level | statement | proven by | supported by | inferred from |
  |---|---|---|---|---|
  | component | ... | arm(s), counts at the unit | ... | ... |
  | site | ... | ... | ... | source file:line, version |
  | mechanism | ... | ... | prediction test, counts | source reading |

  Fill only what you have; an empty "proven by" is an honest answer. Whether the result is a valid
  `<ROOT_CAUSE>` follows from the next item, not from the table.
* **Validity (`step7-rootcause.md` *Decide*) on this page.** Every item holds as written there, read as
  follows; one item is relaxed, with or without root:
  * *where*: the component and the branch an arm switches, and the site in the source of the version that ran;
    *mechanism*: the sequence of events read there; *trigger*: the counter of 2 that moves with the hits,
    reproduced; *consistent* with every ledger fact; *why it was not prevented*: from the same source;
  * *causal evidence* (**relaxed**): a powered arm of 4 that makes the reproducer clean (`POWER=CLEAN` at the
    arm's own trigger) while its control in the same run still fails is the intervention, clean and undone, for
    the **branch**. The **mechanism** needs to be *supported* (a powered prediction test, above), not proven:
    the direct intervention on it, a patched module, needs root and is step 8's experiment.

  So a *supported* mechanism is a valid `<ROOT_CAUSE>` and step 8 starts; `ROOT_CAUSE.md` and the report keep
  the labels of the table. In step 8 a patched module that removes the fault proves the mechanism; one that does
  not refutes it: back to step 7 while `<RC_BUDGET>` lasts, else `NO_ROOT_CAUSE`. A mechanism that is only
  *inferred*, *not supported* or *not tested* is a hypothesis: `NO_ROOT_CAUSE`, step 8 does not start, and
  `ROOT_CAUSE.md` keeps the table (the proven branch, the open mechanism) and the arm that removed the fault, for
  step 9 to report as a workaround.

## 8. Proving the fix (step 8)

Root, exclusive node(s), the node owner's agreement on recovery (a hung `rmmod` or a failed `insmod` ->
stop, drain, reboot; never retry in a loop). Build the module set **twice** from one tree with one compiler,
unpatched and patched; only the patched files may differ (`modinfo -F srcversion` of every other module
equal; vermagic equal to the stock driver's). Gate: the unpatched build behaves like stock (GPU count,
render nodes, module parameters, a short copy test). Swap in ABBA order: stop all GPU work, `rmmod` the
driver's module set (dependents first), `insmod` the chosen set (dependencies first, the driver last, with
the stock module options), restore stock (`modprobe amdgpu`) after every job and check its `srcversion`.
An in-tree driver shares helper modules (`ttm`, `gpu_sched`, `drm_buddy`, ...) with other DRM drivers:
swap only `amdgpu.ko` when only it changes. Test the copy reproducer and the model, both copy directions
if the fault is symmetric (device-to-host only under the safety rules), a soak, and `dmesg` for hangs and
lock warnings; the statistics of 4. Report what was not run (e.g. lockdep needs `CONFIG_PROVE_LOCKING`:
`grep PROVE_LOCKING /boot/config-$(uname -r)`). No root: step 8 ships the patch as the real fix labelled
`not validated here -- please try` (`step8-fix.md`), with these steps as its `BUILD.md`, beside the workarounds
it validates (e.g. the switch of the arm that removed the fault); the mechanism stays *supported*.

## Wrong turns

| belief | test |
|---|---|
| a GPU kernel wrote it | first bad value at a copy, before compute; page-granular foreign content |
| the framework or a Python-level race | the pure reproducer fails the same way |
| a version mismatch between layers | aligning versions does not change the rate |
| another real bug found on the way | fix or avoid it: the rate must change, and size and content must match |
| "needs condition X to fail" (several processes, a model size, a node) | X may only be a proxy for a resource it uses up (memory, bandwidth, contention): measure the resource and test it directly |
| the path you assume (a document, a name) | check 3 on the node: assumed paths are often wrong |
| the copy engine; the HIP runtime | copy-engine arm; registered-source and bypass arms |
| a guessed amplifier | if it does not raise the rate it is not the trigger; measure the real one |
| a large drop from a few dozen hits, or from clustered hits | recount at the independent unit (4) |
| a mechanism that "explains everything" from the source | write its prediction and test it (7) |

**Pitfalls:** stopping at the workaround (it shows the path, not the layer); a no-op arm (check 3);
underpowered arms (gate in 2); sequential blocks under a bursty trigger; numbers from different nodes, node
states or loads; containers that survive `scancel` (name them, remove them in an EXIT/TERM trap).
