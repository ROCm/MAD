export const meta = {
  name: 'mad-debug',
  description: 'Debug one MAD model from its symptom and log. Routes to Numeric Doctor (NaN, Inf, wrong values), slowdown analysis (training or vLLM/SGLang serving), hang classification, or OOM classification + expandable_segments test. Writes report.md, result.json, Jira and PR drafts and an incident card. Nothing is posted.',
  phases: [
    { title: 'Resolve', detail: 'pre-flight and resolve one model (or a script)' },
    { title: 'Intake', detail: 'run folder and lease, then triage from the log and the symptom' },
    { title: 'Numeric', detail: 'bridge to a run script, headless Numeric Doctor, verify the reproducer' },
    { title: 'Slowdown', detail: 'monitored sample run, score the six causes, targeted tests, verify' },
    { title: 'Hang', detail: 'monitored sample and hang classification' },
    { title: 'OOM', detail: 'monitored sample, OOM classification, expandable_segments test' },
    { title: 'Report', detail: 'findings, debug-tools card, incident card' },
  ],
}

// ARGS, a structured object or a CLI string:
//   --tag <model> --symptom "loss NaN at step ~3k" [--log <file>] [--kind numeric|slowdown|hang|oom]
//   [--script path/run.sh]       numeric route only, no madengine
//   [--max-hours 8] [--max-gpus 8] [--max-usd 20] [--gpus 1] [--nodes 1]
//   [--probe] [--tokens-per-step N] [--arg num_workers=8] [--run-id ID]
//   [-c '<ctx>'] [--execute]
//
// Plans by default: resolve and triage run (both only read), then the route and
// every command are printed. --execute runs the rest. The copies of tokenize,
// pyLiteralToJson, normalizeContext and parseCli match mad-optimize.js.
//
// Decisions are made in code: debug-tools.py triage picks the route, score
// decides which causes are supported, and verify decides what is confirmed.
// The agents only run commands and copy their JSON, so a language model cannot
// argue a cause into being true.

function tokenize(s) {
  const out = []
  let cur = '', q = null
  for (let i = 0; i < s.length; i++) {
    const c = s[i]
    if (q) {
      if (c === q) q = null
      else cur += c
    } else if (c === '"' || c === "'") {
      q = c
    } else if (c === ' ' || c === '\t' || c === '\n') {
      if (cur) { out.push(cur); cur = '' }
    } else {
      cur += c
    }
  }
  if (cur) out.push(cur)
  return out
}

function pyLiteralToJson(s) {
  let out = '', i = 0
  while (i < s.length) {
    const c = s[i]
    if (c === "'" || c === '"') {
      let str = ''
      i++
      while (i < s.length && s[i] !== c) {
        if (s[i] === '\\' && i + 1 < s.length) {
          const n = s[i + 1]
          str += (n === "'" ? "'" : n === '"' ? '"' : '\\' + n)
          i += 2
        } else {
          str += s[i++]
        }
      }
      if (i >= s.length) throw new Error('unterminated string')
      i++
      out += JSON.stringify(str.replace(/\\(.)/g, (m, n) => JSON.parse('"\\' + n + '"')))
    } else if (/[A-Za-z_]/.test(c)) {
      let w = ''
      while (i < s.length && /[A-Za-z0-9_]/.test(s[i])) w += s[i++]
      out += ({ True: 'true', False: 'false', None: 'null' })[w] || w
    } else {
      out += c
      i++
    }
  }
  return out.replace(/,(\s*[}\]])/g, '$1')
}

function normalizeContext(raw) {
  if (raw == null || raw === '') return null
  if (typeof raw === 'object' && !Array.isArray(raw)) return raw
  let obj
  try { obj = JSON.parse(raw) } catch (e) {
    try { obj = JSON.parse(pyLiteralToJson(String(raw))) } catch (e2) {
      throw new Error(`--additional-context (-c) must be a JSON object or a Python dict literal (${e2.message}): ${raw}`)
    }
  }
  if (!obj || typeof obj !== 'object' || Array.isArray(obj))
    throw new Error(`--additional-context (-c) must be an object, got: ${raw}`)
  return obj
}

function parseCli(s) {
  const toks = tokenize(s)
  const cfg = { execute: false }
  const valued = {
    '--tag': 'tag', '--tags': 'tag', '--symptom': 'symptom', '--log': 'log', '--kind': 'kind',
    '--script': 'script', '--max-hours': 'maxHours', '--max-gpus': 'maxGpus', '--max-usd': 'maxUsd',
    '--gpus': 'gpus', '--nodes': 'nodes', '--tokens-per-step': 'tokensPerStep', '--arg': 'arg',
    '--run-id': 'runId', '-c': 'additionalContext', '--additional-context': 'additionalContext',
  }
  for (let i = 0; i < toks.length; i++) {
    const t = toks[i]
    if (Object.prototype.hasOwnProperty.call(valued, t)) cfg[valued[t]] = toks[++i]
    else if (t === '--probe') cfg.probe = true
    else if (t === '--execute') cfg.execute = true
    else if (t === '--plan' || t === '--no-execute' || t === '--dry-run') cfg.execute = false
  }
  return cfg
}

function shellQuote(s) {
  return "'" + String(s).replace(/'/g, "'\\''") + "'"
}

function safeName(name) {
  return String(name || 'model').replace(/[^A-Za-z0-9._-]/g, '_')
}

function stamp() {
  return new Date().toISOString().replace(/[-:]/g, '').replace(/\.\d+Z$/, 'Z')
}

function positive(v, fallback) {
  const n = Number(v == null || v === '' ? fallback : v)
  return Number.isFinite(n) && n > 0 ? n : fallback
}

// The owner of a cause decides who gets the drafted ticket.
function ownerFor(cause) {
  if (cause === 'throttle') return 'node owner (cooling and power cap)'
  if (cause === 'slow_rank') return 'cluster or node owner (the slow rank)'
  if (cause === 'kv_cache' || cause === 'host_cpu') return 'serving owner (engine and scheduler config)'
  if (cause === 'request_mix') return 'workload owner (request mix and prefix cache)'
  return 'model owner'
}

// One finding per supported cause (or per numeric result). Evidence is decided
// later by debug-tools.py card from these fields, not here.
function findingFor(cause, scoreCause, opts = {}) {
  const title = (scoreCause && scoreCause.title) || cause
  const pct = scoreCause && typeof scoreCause.score === 'number' ? Math.round(scoreCause.score * 100) : null
  return {
    id: cause,
    cause,
    title,
    claim: `${title}: ${pct == null ? 'no score' : pct + '% of its checks passed'}. ${opts.note || ''}`.trim(),
    owner: opts.owner || ownerFor(cause),
    self_check: opts.selfCheck !== false,
    multi_node: opts.multiNode === true,
    verification: { reproduced: opts.reproduced === true },
    numbers: opts.numbers || {},
    tested: opts.tested === true,
  }
}

// The six causes, in the order debug-tools.py uses. Each one's intervention is
// the test that tries to break its explanation.
function causeNote(cause) {
  return {
    memory: 'intervention: expandable allocator segments',
    throttle: 'test: a second clean run after a cool-down',
    data: 'intervention: more loader workers (--arg)',
    periodic: 'intervention: a longer checkpoint or eval interval (--arg)',
    workload: 'test: two profiled windows, before and after the drop',
    slow_rank: 'test: two profiled windows on each rank',
    kv_cache: 'intervention: lower concurrency or raise KV cache budget (--arg)',
    host_cpu: 'intervention: adjust batch/scheduler limits (--arg)',
    request_mix: 'intervention: replay with a fixed request trace (--arg)',
  }[cause] || ''
}
const CAUSES = ['memory', 'throttle', 'data', 'periodic', 'workload', 'slow_rank']

// ---------------------------------------------------------------- setup

let cfg
if (typeof args === 'string') {
  cfg = parseCli(args)
} else if (args && typeof args === 'object') {
  cfg = { execute: false, ...args }
} else {
  cfg = { execute: false }
}

const tag = cfg.tag || null
const script = cfg.script || null
if (!tag && !script)
  throw new Error('mad-debug needs --tag <model> (or --script <run.sh> for the numeric route), e.g. --tag pyt_vllm_qwen3-8b --symptom "loss NaN at step 3000"')
if (tag && script) throw new Error('mad-debug takes --tag or --script, not both')
const symptom = String(cfg.symptom || '')
if (!symptom.trim()) throw new Error('mad-debug needs --symptom "<what you see>"')
if (cfg.kind && !['numeric', 'slowdown', 'hang', 'oom'].includes(cfg.kind))
  throw new Error(`--kind must be numeric, slowdown, hang or oom, got ${cfg.kind}`)

const execute = cfg.execute === true
const maxHours = positive(cfg.maxHours, 8)
const maxSec = Math.round(maxHours * 3600)
const maxGpus = Math.max(1, Math.trunc(positive(cfg.maxGpus, 8)))
const maxUsd = positive(cfg.maxUsd, 20)
const gpusFallback = Math.min(maxGpus, Math.max(1, Math.trunc(positive(cfg.gpus, 1))))
let gpus = gpusFallback
const nodes = Math.max(1, Math.trunc(positive(cfg.nodes, 1)))
const probe = cfg.probe === true
const tokensPerStep = cfg.tokensPerStep ? Math.trunc(positive(cfg.tokensPerStep, 0)) : 0
const ctxObj = normalizeContext(cfg.additionalContext)
const runId = cfg.runId || `dbg-${safeName(tag || 'script')}-${stamp()}`
if (!/^[A-Za-z0-9._-]+$/.test(runId)) throw new Error(`--run-id must match [A-Za-z0-9._-]+, got ${runId}`)
const RUN = `.mad-debug/${runId}`
const LEASE = `${RUN}/lease.json`
const LOG = cfg.log || null
const kindArg = cfg.kind || null

const DBG = 'python3 .claude/skills/mad-common/debug-tools.py'
const HANG_DIGEST = 'python3 .claude/skills/mad-common/hang_digest.py'
const OOM_DIGEST = 'python3 .claude/skills/mad-common/oom_digest.py'
const KT = 'python3 .claude/skills/mad-common/kernel-tools.py'
const MONITOR = 'bash .claude/skills/mad-common/gpu-monitor.sh'
const ND = 'bash .claude/skills/mad-common/nd-session.sh'
const MAD_RUN = 'bash .claude/skills/mad-common/mad-run.sh'
const PREFLIGHT = 'bash .claude/skills/mad-common/preflight.sh'
const RUN_HOW = `Each Bash call runs exactly one command. A call that joins two commands with &&, ;, | or a newline is denied and the phase stops. Never join commands.
Run every madengine command through the run helper, never in the foreground (a tool call ends after 10 minutes).`

// Context without the profiler: a clean run is never measured under a profiler.
// For local Docker runs, pin docker_gpus to the leased GPU count so models with
// n_gpus="-1" do not grab all host GPUs when --gpus 1 was requested.
function withoutTools() {
  const obj = { ...(ctxObj || {}) }
  delete obj.tools
  if (obj.docker_gpus == null && !obj.slurm && !obj.k8s && !obj.kubernetes && gpus > 0) {
    obj.docker_gpus = Array.from({ length: gpus }, (_, i) => i).join(',')
  }
  return Object.keys(obj).length ? obj : null
}
function baseJson() {
  return JSON.stringify(withoutTools() || {})
}
// The probe context. __REPO__ is replaced by the agent with the absolute repo path.
// `hooks` mounts the same folders for the hang and OOM hooks, which live in the same
// sitecustomize.py but load without the probe: they need the mount and PYTHONPATH too.
function probeContext(id, hooks = false) {
  if (!probe && !hooks) return withoutTools()
  const obj = { ...(withoutTools() || {}) }
  const existingPyPath = obj.docker_env_vars && obj.docker_env_vars.PYTHONPATH
  const pyPath = existingPyPath && !existingPyPath.split(':').includes('/mad_debug_probe')
    ? `/mad_debug_probe:${existingPyPath}`
    : (existingPyPath || '/mad_debug_probe')
  obj.docker_env_vars = {
    ...(obj.docker_env_vars || {}),
    PYTHONPATH: pyPath,
    ...(probe ? {
      MAD_DEBUG_PROBE: '/mad_debug/probe.jsonl',
      ...(tokensPerStep ? { MAD_DEBUG_TOKENS_PER_STEP: String(tokensPerStep) } : {}),
    } : {}),
  }
  obj.docker_mounts = {
    ...(obj.docker_mounts || {}),
    '/mad_debug': `__REPO__/.mad-debug/${id}`,
    '/mad_debug_probe': '__REPO__/.claude/skills/mad-common/debug-probe',
  }
  return obj
}

function admitCmd(gpus, sec, usd, purpose) {
  return `${DBG} lease admit --file ${LEASE} --gpus ${gpus} --runtime-sec ${sec} --llm-usd ${usd} --purpose ${shellQuote(purpose)}`
}

const RESOLVE_SCHEMA = {
  type: 'object',
  required: ['preflightOk', 'resolvedModels'],
  properties: {
    preflightOk: { type: 'boolean' },
    preflightOutput: { type: 'string' },
    resolvedModels: { type: 'array', items: { type: 'string' } },
    model: { type: 'string' },
    nGpus: { type: ['number', 'null'] },
    dockerfile: { type: 'string' },
    url: { type: 'string' },
    args: { type: 'string' },
  },
}
const OK_SCHEMA = {
  type: 'object',
  required: ['status'],
  properties: { status: { type: 'string' }, reason: { type: 'string' } },
}
const TRIAGE_SCHEMA = {
  type: 'object',
  required: ['route', 'ambiguous'],
  properties: {
    route: { type: 'string', enum: ['numeric', 'slowdown', 'hang', 'oom', 'out_of_scope', 'unknown'] },
    ambiguous: { type: 'boolean' },
    routes: { type: 'array', items: { type: 'string' } },
    reasons: { type: 'array', items: { type: 'string' } },
    dropStep: { type: ['number', 'null'] },
    dropPct: { type: ['number', 'null'] },
    shape: { type: ['string', 'null'] },
    neededSteps: { type: ['number', 'null'] },
    baseline: { type: ['number', 'null'] },
    priorsCount: { type: ['number', 'null'] },
  },
}
const BRIDGE_SCHEMA = {
  type: 'object',
  required: ['status'],
  properties: { status: { type: 'string', enum: ['ok', 'error'] }, scriptPath: { type: ['string', 'null'] }, reason: { type: 'string' } },
}
const ND_SCHEMA = {
  type: 'object',
  required: ['status'],
  properties: {
    status: { type: 'string', enum: ['succeeded', 'failed', 'refused'] },
    artifact: { type: ['string', 'null'] },
    title: { type: ['string', 'null'] },
    claim: { type: ['string', 'null'] },
    reason: { type: 'string' },
  },
}
const VERIFY_N_SCHEMA = {
  type: 'object',
  required: ['reproduced'],
  properties: {
    reproduced: { type: ['boolean', 'null'] },
    fixValidated: { type: ['boolean', 'null'] },
    notes: { type: 'string' },
  },
}
const MEASURE_SCHEMA = {
  type: 'object',
  required: ['status'],
  properties: {
    status: { type: 'string', enum: ['succeeded', 'failed', 'refused', 'needs_arg'] },
    tagName: { type: ['string', 'null'] },
    log: { type: ['string', 'null'] },
    curve: { type: ['string', 'null'] },
    reason: { type: 'string' },
  },
}
const SCORE_SCHEMA = {
  type: 'object',
  required: ['status', 'ranked'],
  properties: {
    status: { type: 'string', enum: ['ok', 'error'] },
    ranked: { type: 'array', items: { type: 'string' } },
    causes: { type: 'array', items: { type: 'object' } },
    dropStep: { type: ['number', 'null'] },
    dropPct: { type: ['number', 'null'] },
    reason: { type: 'string' },
  },
}
const WINDOWS_SCHEMA = {
  type: 'object',
  required: ['status'],
  properties: {
    status: { type: 'string', enum: ['ran', 'error', 'refused'] },
    diffPath: { type: ['string', 'null'] },
    newKernels: { type: 'array', items: { type: 'string' } },
    slowerKernels: { type: 'array', items: { type: 'string' } },
    idleShareDelta: { type: ['number', 'null'] },
    reason: { type: 'string' },
  },
}
const VERIFY_SCHEMA = {
  type: 'object',
  required: ['verified'],
  properties: {
    verified: { type: 'boolean' },
    method: { type: 'string' },
    numbers: { type: 'object' },
  },
}
const CARD_SCHEMA = {
  type: 'object',
  required: ['status'],
  properties: { status: { type: 'string', enum: ['ok', 'error'] }, summary: { type: 'string' }, reason: { type: 'string' } },
}
const DIAGNOSE_SCHEMA = {
  type: 'object',
  required: ['status'],
  properties: {
    status: { type: 'string' },
    cause: { type: 'string' },
    title: { type: 'string' },
    owner: { type: 'string' },
    action: { type: 'string' },
    canTestExpandable: { type: 'boolean' },
    numbers: { type: 'object' },
    evidenceLines: { type: 'array', items: { type: 'string' } },
    reason: { type: 'string' },
  },
}

// ---------------------------------------------------------------- plan and finish

// Writes the report through debug-tools.py card. The findings file is written with
// the Write tool, so no JSON literal goes through a Bash command.
async function finish(route, findings, extra = {}) {
  const base = { execute, runId, runDir: RUN, route, reason: extra.reason || null, findings, ...extra }
  if (!execute) return { ...base, status: 'planned' }
  const sampleCurve = extra.sampleCurve ? ` --curve ${extra.sampleCurve}` : ''
  const scoreFlag = extra.scoreFile ? ` --score ${extra.scoreFile}` : ''
  const card = await agent(
    `Write the mad-debug report for ${runId}. Run from the MAD repo root. Two steps, in order.
1. With the Write tool, create ${RUN}/findings.json with exactly this content:
${JSON.stringify(findings, null, 2)}
2. One Bash call: ${DBG} card --run-dir ${RUN} --findings ${RUN}/findings.json --symptom ${shellQuote(symptom)} --route ${route}${tag ? ' --tag ' + shellQuote(tag) : ''} --triage ${RUN}/triage.json --lease ${LEASE}${sampleCurve}${scoreFlag}
Return status "ok" with the summary line the command printed, or status "error" with its message.`,
    { label: 'card', phase: 'Report', schema: CARD_SCHEMA, agentType: 'mad-debug-runner' }
  )
  return {
    ...base,
    status: card && card.status === 'ok' ? 'reported' : 'error',
    summary: card && card.summary,
    reason: card && card.status !== 'ok' ? card.reason : base.reason,
  }
}

function stop(reason, extra = {}) {
  log(reason)
  return { execute, runId, runDir: RUN, status: 'stopped', reason, ...extra }
}

// ---------------------------------------------------------------- measure, score, verify

// One madengine run with a fixed folder .mad-debug/<id>: optional intervention
// context, optional host monitor and probe, a lease grant, and the curve of its log.
async function measure(stage, o) {
  const id = o.id
  const MDIR = `.mad-debug/${id}`
  const lines = [
    `Run one ${stage} run of "${tag}" for mad-debug, run id ${id}. Run from the MAD repo root. ${RUN_HOW}`,
  ]
  let n = 0
  const step = text => lines.push(`${++n}. ${text}`)
  if (o.cooldownSec) step(`Cool down: one Bash call, \`sleep ${o.cooldownSec}\`, and nothing else in it.`)
  if (o.intervention) {
    step(`${DBG} intervention --cause ${o.intervention} --context ${shellQuote(baseJson())}${o.arg ? ' --arg ' + shellQuote(o.arg) : ''} --align ${RUN}/score.json --out ${RUN}/intervention_${o.intervention}.json
   Read ${RUN}/intervention_${o.intervention}.json. If its status is "needs_arg", stop now and return status "needs_arg" with its note. Otherwise its tag_suffix (possibly empty) is appended to the tag, and its "context" field becomes the run context in the next step.`)
  }
  const baseCtx = probeContext(id, Boolean(o.extraEnv)) || {}
  if (o.extraEnv) {
    baseCtx.docker_env_vars = { ...(baseCtx.docker_env_vars || {}), ...o.extraEnv }
  }
  const contextText = o.intervention
    ? 'the "context" field from the intervention file of the previous step'
    : `exactly this JSON (replace __REPO__ with the absolute repo path from \`pwd\`): ${JSON.stringify(baseCtx)}`
  step(`With the Write tool, create ${MDIR}/context.json with ${contextText}.`)
  step(`${admitCmd(gpus, o.timeoutSec, 0, o.purpose)}. If "admitted" is false, return status "refused" with its reason and stop.`)
  if (o.monitor) step(`${MONITOR} start ${id} 5`)
  step(`${MAD_RUN} start ${id} -- madengine run --tags ${shellQuote(tag + '<tag_suffix>')} --live-output -o ${MDIR}/perf.csv --timeout ${o.timeoutSec} --additional-context-file ${MDIR}/context.json
   (append the tag_suffix from the intervention step to the tag, or use the bare tag when there is none)`)
  step(`Repeat \`${MAD_RUN} wait ${id}\` until its first line says MAD_RUN_STATUS=succeeded or failed. A call ends after 10 minutes, so keep calling.`)
  if (o.monitor) step(`${MONITOR} stop ${id}`)
  step(`${DBG} lease record --file ${LEASE} --id <grant id from the admit step> --measured-runtime-sec <seconds from start to end>`)
  step(`${DBG} curve --log .mad-runs/${id}/log${probe ? ` --probe ${MDIR}/probe.jsonl` : ''} --out ${MDIR}/curve.json`)
  lines.push(`Return status (succeeded, failed, refused or needs_arg), tagName (the tag you ran), log ".mad-runs/${id}/log", curve "${MDIR}/curve.json", and reason (the MAD_RUN_STATUS line when it failed).`)
  lines.push('Do not start any other run. Do not change any file except the ones named here.')
  return agent(lines.join('\n'), { label: stage, phase: 'Slowdown', schema: MEASURE_SCHEMA, agentType: 'mad-debug-runner' })
}

// Score one run: its curve, then the six causes against its monitor and probe.
async function scoreRun(stage, id, withMonitor, out) {
  const MDIR = `.mad-debug/${id}`
  const monitorFlag = withMonitor ? ` --monitor ${MDIR}/monitor.csv` : ''
  const probeFlag = withMonitor && probe ? ` --probe ${MDIR}/probe.jsonl` : ''
  return agent(
    `Score the ${stage} run of "${tag}" for mad-debug. Run from the MAD repo root. One command per call:
1. ${DBG} curve --log .mad-runs/${id}/log${probe ? ` --probe ${MDIR}/probe.jsonl` : ''} --out ${MDIR}/curve.json
2. ${DBG} score --curve ${MDIR}/curve.json --log .mad-runs/${id}/log${monitorFlag}${probeFlag} --out ${out}
Read ${out}. Return status "ok", ranked (copy the "ranked" list exactly), causes (one entry per cause, copied exactly: cause, title, status, score, numbers), dropStep and dropPct (from the curve), and reason ("not_determined" with the note when ranked is empty, else empty).
Do not interpret the numbers; the code decided them.`,
    { label: `score-${stage}`, phase: 'Slowdown', schema: SCORE_SCHEMA, agentType: 'mad-debug-runner' }
  )
}

async function verifyCause(cause, sampleId, testId, second) {
  const SMDIR = `.mad-debug/${sampleId}`
  const flags = second
    ? ` --second ${second.curve}${second.supports ? ' --second-supports' : ''}`
    : ` --intervention .mad-debug/${testId}/curve.json`
  return agent(
    `Verify the ${cause} cause for mad-debug from the curves only. One command, from the MAD repo root:
${DBG} verify --cause ${cause} --baseline ${SMDIR}/curve.json${flags} --out ${RUN}/verify_${cause}.json
Return verified (true or false, exactly as printed), method, and numbers, copied from the output.`,
    { label: `verify-${cause}`, phase: 'Slowdown', schema: VERIFY_SCHEMA, agentType: 'mad-debug-runner' }
  )
}

// Two profiled windows, before and after the drop. Each window is one dispatch
// trace; kernel-tools.py diff compares them.
async function windowsTest(cause, sampleId) {
  const SMDIR = `.mad-debug/${sampleId}`
  const timeoutSec = Math.floor(maxSec * 0.25)
  const ctx = JSON.stringify(withoutTools() || {})
  return agent(
    `Run the two profiled windows for the ${cause} test in mad-debug, run id prefix ${runId}. Run from the MAD repo root. ${RUN_HOW}
1. ${DBG} intervention --cause ${cause} --align ${RUN}/score.json --out ${RUN}/intervention_${cause}.json
   Read it. Its "windows" list has two entries (before and after the drop), each with start_s and duration_s.
2. For each window, in order (names are "before" and "after"), with start and duration converted to whole milliseconds:
   a. ${KT} context --mode dispatch --window <start_ms>:<duration_ms> --run-dir ${RUN}/k_<name> --context ${shellQuote(ctx)}
   b. ${admitCmd(gpus, timeoutSec, 0, cause + ' window ' + '<name>')}. If "admitted" is false, return status "refused" and stop.
   c. ${MAD_RUN} start ${runId}-k-<name> -- madengine run --tags ${shellQuote(tag)} --live-output -o ${RUN}/k_<name>/perf.csv --timeout ${timeoutSec} --additional-context-file ${RUN}/k_<name>/context_dispatch.json
   d. Repeat \`${MAD_RUN} wait ${runId}-k-<name>\` until its first line says MAD_RUN_STATUS=succeeded or failed.
   e. ${DBG} lease record --file ${LEASE} --id <grant id from step 2b> --measured-runtime-sec <seconds from step 2c to 2d>
   f. ${KT} rank --run-dir ${RUN}/k_<name>
3. ${KT} diff --before ${RUN}/k_before --after ${RUN}/k_after --out ${RUN}/kernel_diff_${cause}.json${cause === 'slow_rank' ? ` (or \`${KT} diff --ranks ...\` if per-rank trace directories are present)` : ''}
Return status ("ran", "error" or "refused"), diffPath, newKernels (names whose status is "new"), slowerKernels (names whose status is "slower"), idleShareDelta, and reason.
The profiled windows are evidence, not a throughput score. Do not start any other run.`,
    { label: `windows-${cause}`, phase: 'Slowdown', schema: WINDOWS_SCHEMA, agentType: 'mad-debug-runner' }
  )
}

// ---------------------------------------------------------------- plan printing

function numericPlan(scriptPath) {
  const out = []
  if (tag) {
    out.push(`madengine discover --tags ${shellQuote(tag)} --json > ${RUN}/discover.json`)
    out.push(`${MAD_RUN} start ${runId}-build -- madengine build --tags ${shellQuote(tag)} (only if build_manifest.json is missing)`)
    out.push(`${DBG} bridge --discover ${RUN}/discover.json --build-manifest build_manifest.json --tag ${shellQuote(tag)} --repo . --out ${RUN}/run.sh`)
  }
  out.push(`${admitCmd(gpusFallback, maxSec, maxUsd, 'numeric: Numeric Doctor')}`)
  out.push(`${ND} start ${runId}-nd ${scriptPath || RUN + '/run.sh'} ${shellQuote(symptom)} ${maxUsd} ${maxSec}`)
  out.push(`${ND} wait ${runId}-nd   (repeat until ND_SESSION_STATUS is succeeded or failed)`)
  out.push('Verify: a fresh agent runs the reproducer from the Numeric Doctor artifact and, when present, its fix validate.sh')
  return out
}

function slowdownPlan() {
  const sampleSec = Math.floor(maxSec * 0.5)
  const out = [
    `${MONITOR} start ${runId}-sample 5   (host monitor, no profiler, no GPU lock)`,
    `${MAD_RUN} start ${runId}-sample -- madengine run --tags ${shellQuote(tag)} --live-output -o ${RUN}/... --timeout ${sampleSec}${probe ? ' --additional-context-file <probe context>' : ''}`,
    `${MONITOR} stop ${runId}-sample`,
    `${DBG} curve --log .mad-runs/${runId}-sample/log${probe ? ' --probe .mad-debug/' + runId + '-sample/probe.jsonl' : ''} --out .mad-debug/${runId}-sample/curve.json`,
    `${DBG} score --curve .mad-debug/${runId}-sample/curve.json --log .mad-runs/${runId}-sample/log --monitor .mad-debug/${runId}-sample/monitor.csv${probe ? ' --probe .mad-debug/' + runId + '-sample/probe.jsonl' : ''} --out ${RUN}/score.json`,
    'For the top two supported causes, the targeted test:',
  ]
  for (const c of CAUSES) out.push(`  ${c}: ${causeNote(c)}`)
  out.push(`Sample run timeout ${sampleSec}s; each test ${Math.floor(maxSec * 0.25)}s; the lease caps the total at ${maxSec}s.`)
  return out
}

// ---------------------------------------------------------------- run

log(`mad-debug "${tag || script}". symptom "${symptom}". run ${runId}. execute=${execute}. lease ${maxHours} h, ${maxGpus} GPUs, $${maxUsd}.`)
if (!execute) log('Plan mode: resolve and triage only read. Pass --execute to run the route.')

phase('Resolve')
let model = null
if (tag) {
  const resolved = await agent(
    `Resolve one MAD model for mad-debug. Run from the MAD repo root.
1. Run \`${PREFLIGHT}\` exactly as written, as its own command. Append nothing. If it exits non-zero, return preflightOk false with its output and stop.
2. Run \`madengine discover --tags ${shellQuote(tag)} --json\` (read-only). Put every model "name" in resolvedModels.
3. If there is exactly one model, also return its name as model, its n_gpus as nGpus (a number; -1 means all GPUs, return null), and its dockerfile, url and args.
Do not build an image and do not start a benchmark.`,
    { label: 'resolve', phase: 'Resolve', schema: RESOLVE_SCHEMA, agentType: 'mad-debug-runner' }
  )
  if (!resolved) throw new Error('Resolve step returned no result; nothing was run.')
  if (!resolved.preflightOk) throw new Error(`Pre-flight failed; nothing was run.\n${resolved.preflightOutput || ''}`)
  const names = resolved.resolvedModels || []
  if (names.length !== 1)
    throw new Error(`mad-debug takes exactly one model, but "${tag}" resolves to ${names.length}: [${names.join(', ')}]. Pass one model name.`)
  model = { name: resolved.model || names[0], dockerfile: resolved.dockerfile || '', url: resolved.url || '', args: resolved.args || '' }
  if (resolved.nGpus && resolved.nGpus > 0) gpus = Math.min(maxGpus, Math.trunc(resolved.nGpus))
}
const modelName = model ? model.name : null

phase('Intake')
if (execute) {
  const intake = await agent(
    `Open the mad-debug run folder ${RUN} and its lease. Run one command, from the MAD repo root:
${DBG} lease init --file ${LEASE} --max-runtime-sec ${maxSec} --max-gpus ${maxGpus} --max-llm-usd ${maxUsd} --purpose ${shellQuote(symptom)}
Return status "ok" when it prints the lease, else status "error" with its message.`,
    { label: 'intake', phase: 'Intake', schema: OK_SCHEMA, agentType: 'mad-debug-runner' }
  )
  if (!intake || intake.status !== 'ok') return stop(`lease init failed: ${(intake && intake.reason) || 'no result'}`)
}

const triageCmd = `${DBG} triage${LOG ? ' --log ' + shellQuote(LOG) : ''} --symptom ${shellQuote(symptom)}${modelName ? ' --tag ' + shellQuote(modelName) : ''}${kindArg ? ' --kind ' + kindArg : ''}${execute ? ' --out ' + RUN + '/triage.json' : ''}`
const triage = await agent(
  `Triage one symptom for mad-debug. Run from the MAD repo root. One Bash call:
${triageCmd}
The command prints its JSON on stdout. Copy these fields exactly and do not judge the route yourself: route, ambiguous, routes, reasons; from curve: drop_step (as dropStep), drop_pct (as dropPct), shape, needed_steps (as neededSteps), baseline; and the length of priors (as priorsCount). Use null for a missing value.`,
  { label: 'triage', phase: 'Intake', schema: TRIAGE_SCHEMA, agentType: 'mad-debug-runner' }
)
if (!triage) throw new Error('Triage returned no result; nothing was run.')
log(`Triage: route ${triage.route}${triage.ambiguous ? ' (ambiguous)' : ''}. ${(triage.reasons || []).join('; ') || 'no reasons given'}`)

if (triage.route === 'unknown' || triage.ambiguous) {
  return stop(`The route is ambiguous (${(triage.routes || []).join(', ') || 'no route matched'}). Rerun with --kind numeric, slowdown, hang or oom.`, { triage })
}
if (triage.route === 'out_of_scope') {
  log('Out of scope: a fatal crash (segfault or HIP illegal memory access). mad-debug writes a card only.')
  return finish('out_of_scope', [], { triage })
}
if (triage.route === 'slowdown' && !tag) {
  return stop('The slowdown route needs --tag, because it samples a madengine run. Pass --tag <model>.', { triage })
}

if (triage.route === 'hang') {
  if (!LOG && !tag) {
    return stop('The hang route needs --log or --tag (to capture a monitored sample).', { triage })
  }
  const plan = LOG
    ? [`${DBG} diagnose-hang --log ${shellQuote(LOG)} --out ${RUN}/hang.json`, `${DBG} card --run-dir ${RUN} --route hang ...`]
    : [`${MONITOR} start ${runId}-hang 5`,
       `${MAD_RUN} start ${runId}-hang -- madengine run --tags ${shellQuote(tag || '')} --live-output --timeout ${Math.min(1800, maxSec)} (with PYTHONFAULTHANDLER=1, TORCH_DISTRIBUTED_DEBUG=DETAIL)`,
       `${MONITOR} stop ${runId}-hang`,
       `${DBG} diagnose-hang --log .mad-runs/${runId}-hang/log --monitor .mad-debug/${runId}-hang/monitor.csv --out ${RUN}/hang.json`]
  if (!execute) {
    for (const c of plan) log(`Hang: ${c}`)
    return { execute: false, status: 'planned', route: 'hang', runId, runDir: RUN, plan }
  }
  phase('Hang')
  let logPath = LOG
  let monFlag = ''
  if (!logPath && tag) {
    const hangTimeout = Math.min(1800, maxSec)
    const sample = await measure('hang-sample', {
      id: `${runId}-hang`, timeoutSec: hangTimeout, monitor: true,
      extraEnv: {
        PYTHONFAULTHANDLER: '1',
        TORCH_DISTRIBUTED_DEBUG: 'DETAIL',
        TORCH_FR_BUFFER_SIZE: '1000',
        TORCH_FR_DUMP_ON_TIMEOUT: '1',
        TORCH_NCCL_DUMP_ON_TIMEOUT: '1',
        TORCH_FR_DUMP_TEMP_FILE: '/mad_debug/fr_trace_',
        // Periodic dumps: the last one before the kill is near the stop, whatever the setup time.
        MAD_DEBUG_HANG_DUMP_SEC: String(Math.max(30, Math.floor(hangTimeout / 4))),
        MAD_DEBUG_HANG_STACK_DIR: '/mad_debug/stacks',
      },
      purpose: 'hang: monitored sample',
    })
    logPath = sample && sample.log ? sample.log : `.mad-runs/${runId}-hang/log`
    monFlag = ` --monitor .mad-debug/${runId}-hang/monitor.csv`
  }
  const hangDir = `.mad-debug/${runId}-hang`
  const diag = await agent(
    `Classify the hang for ${modelName || script || 'run'} using mad-debug. Run from the MAD repo root. Two commands, one per call, in this order:
1. ${DBG} diagnose-hang${logPath ? ' --log ' + shellQuote(logPath) : ''}${monFlag} --out ${RUN}/hang.json
2. ${HANG_DIGEST}${logPath ? ' --log ' + shellQuote(logPath) : ''} --fr-dir ${hangDir} --stacks ${hangDir}/stacks${monFlag} --out ${RUN}/hang_digest.json
Read ${RUN}/hang.json and return status "ok", cause, title, owner, action, numbers and evidenceLines (from evidence_lines, copied verbatim). Read ${RUN}/hang_digest.json and copy its "classification" into numbers.digest_classification.`,
    { label: 'diagnose-hang', phase: 'Hang', schema: DIAGNOSE_SCHEMA, agentType: 'mad-debug-runner' }
  )
  const findings = diag && diag.status === 'ok' ? [findingFor(diag.cause || 'hang', { title: diag.title || 'Hang' }, {
    owner: diag.owner, note: diag.action || '', selfCheck: diag.cause !== 'unknown_hang', reproduced: false,
    numbers: diag.numbers || {},
  })] : []
  return finish('hang', findings, { triage })
}

if (triage.route === 'oom') {
  if (!LOG && !tag) {
    return stop('The oom route needs --log or --tag (to capture a monitored sample).', { triage })
  }
  const plan = LOG
    ? [`${DBG} diagnose-oom --log ${shellQuote(LOG)} --out ${RUN}/oom.json`,
       'If gpu_fragmentation and --tag is given: re-run with PYTORCH_HIP_ALLOC_CONF=expandable_segments:True to verify.',
       `${DBG} card --run-dir ${RUN} --route oom ...`]
    : [`${MONITOR} start ${runId}-oom 5`,
       `${MAD_RUN} start ${runId}-oom -- madengine run --tags ${shellQuote(tag || '')} --live-output --timeout ${Math.min(1800, maxSec)}`,
       `${MONITOR} stop ${runId}-oom`,
       `${DBG} diagnose-oom --log .mad-runs/${runId}-oom/log --monitor .mad-debug/${runId}-oom/monitor.csv --out ${RUN}/oom.json`]
  if (!execute) {
    for (const c of plan) log(`OOM: ${c}`)
    return { execute: false, status: 'planned', route: 'oom', runId, runDir: RUN, plan }
  }
  phase('OOM')
  let logPath = LOG
  let monFlag = ''
  if (!logPath && tag) {
    const sample = await measure('oom-sample', {
      id: `${runId}-oom`, timeoutSec: Math.min(1800, maxSec), monitor: true,
      extraEnv: { MAD_DEBUG_OOM_SNAPSHOT: '/mad_debug/oom_snapshot.pickle' },
      purpose: 'oom: monitored sample',
    })
    logPath = sample && sample.log ? sample.log : `.mad-runs/${runId}-oom/log`
    monFlag = ` --monitor .mad-debug/${runId}-oom/monitor.csv`
  }
  const oomDir = `.mad-debug/${runId}-oom`
  const diag = await agent(
    `Classify the OOM for ${modelName || script || 'run'} using mad-debug. Run from the MAD repo root. Two commands, one per call, in this order:
1. ${DBG} diagnose-oom${logPath ? ' --log ' + shellQuote(logPath) : ''}${monFlag} --out ${RUN}/oom.json
2. ${OOM_DIGEST}${logPath ? ' --log ' + shellQuote(logPath) : ''}${monFlag} --snapshot ${oomDir}/oom_snapshot.pickle --out ${RUN}/oom_digest.json
Read ${RUN}/oom.json and return status "ok", cause, title, owner, action, canTestExpandable (from can_test_expandable), numbers and evidenceLines (from evidence_lines). The digest is for the investigator; do not copy it into numbers.`,
    { label: 'diagnose-oom', phase: 'OOM', schema: DIAGNOSE_SCHEMA, agentType: 'mad-debug-runner' }
  )
  let reproduced = false
  let extraNote = (diag && diag.action) || ''
  if (diag && diag.status === 'ok' && diag.canTestExpandable && tag) {
    const test = await measure('test-oom-expandable', {
      id: `${runId}-test-oom`, timeoutSec: Math.min(1800, maxSec), monitor: false,
      intervention: 'memory', purpose: 'oom: test expandable_segments:True',
    })
    if (test && test.status === 'succeeded') {
      reproduced = true
      extraNote = 'PYTORCH_HIP_ALLOC_CONF=expandable_segments:True cleared the OOM.'
    } else {
      extraNote = `${extraNote} (expandable_segments test did not succeed: ${(test && (test.reason || test.status)) || 'no result'})`
    }
  }
  const findings = diag && diag.status === 'ok' ? [findingFor(diag.cause || 'oom', { title: diag.title || 'OOM' }, {
    owner: diag.owner, note: extraNote, selfCheck: diag.cause !== 'unknown_oom', reproduced,
    numbers: diag.numbers || {},
  })] : []
  return finish('oom', findings, { triage })
}

if (triage.route === 'numeric') {
  if (!execute) {
    for (const c of numericPlan(script)) log(`Numeric: ${c}`)
    return { execute: false, status: 'planned', route: 'numeric', runId, runDir: RUN, plan: numericPlan(script) }
  }
  phase('Numeric')
  let scriptPath = script
  if (tag) {
    const ctxForBridge = withoutTools()
    const bridge = await agent(
      `Write a plain run script for ${modelName} so Numeric Doctor can run the model as one docker run. Run from the MAD repo root. ${RUN_HOW}
1. madengine discover --tags ${shellQuote(modelName)} --json > ${RUN}/discover.json
2. If build_manifest.json is not in the repo root, build the image through the run helper: ${MAD_RUN} start ${runId}-build -- madengine build --tags ${shellQuote(modelName)}, then repeat ${MAD_RUN} wait ${runId}-build until its first line says MAD_RUN_STATUS=succeeded or failed. If it failed, return status "error".
3. ${DBG} bridge --discover ${RUN}/discover.json --build-manifest build_manifest.json --tag ${shellQuote(modelName)}${ctxForBridge ? ' --context ' + shellQuote(JSON.stringify(ctxForBridge)) : ''} --repo . --out ${RUN}/run.sh
Return status "ok" and scriptPath "${RUN}/run.sh" when step 3 printed its JSON, else status "error" and reason.`,
      { label: 'bridge', phase: 'Numeric', schema: BRIDGE_SCHEMA, agentType: 'mad-debug-runner' }
    )
    if (!bridge || bridge.status !== 'ok') return finish('numeric', [], { triage, reason: `bridge failed: ${(bridge && bridge.reason) || 'no result'}` })
    scriptPath = bridge.scriptPath || `${RUN}/run.sh`
  }

  const ndId = `${runId}-nd`
  const gpuIds = gpus > 0 ? Array.from({ length: gpus }, (_, i) => i).join(',') : ''
  const nd = await agent(
    `Run Numeric Doctor on the run script ${scriptPath} for mad-debug, headlessly. Run from the MAD repo root. ${RUN_HOW}
1. ${admitCmd(gpus, maxSec, maxUsd, 'numeric: Numeric Doctor')}. If "admitted" is false, return status "refused" with its reason and stop.
2. ${ND} start ${ndId} ${scriptPath} ${shellQuote(symptom)} ${maxUsd} ${maxSec}${gpuIds ? ' ' + gpuIds : ''}
3. Repeat \`${ND} wait ${ndId}\` until its first line says ND_SESSION_STATUS=succeeded or failed. A call ends after 10 minutes, so keep calling.
4. ${DBG} lease record --file ${LEASE} --id <grant id from step 1> --measured-runtime-sec <seconds from step 2 to the end> --measured-llm-usd <the spend the artifact reports, else 0>
5. On succeeded, read result.json and report.md in the artifact directory named in the status line. Return status "succeeded", artifact, title (the operation or value that went non-finite, one line), and claim (two sentences on what went non-finite and where, from those files only). On failed, return status "failed" and reason (the status line and the most telling lines of the log tail).
Do not edit files outside tools/numeric-doctor/artifacts/ and ${RUN}.`,
    { label: 'nd', phase: 'Numeric', schema: ND_SCHEMA, agentType: 'mad-debug-runner' }
  )
  if (!nd || nd.status !== 'succeeded') {
    return finish('numeric', [], { triage, reason: `Numeric Doctor ${nd && nd.status === 'refused' ? 'was refused by the lease' : 'did not finish'}: ${(nd && nd.reason) || 'no result'}` })
  }

  const verifyN = await agent(
    `Verify the Numeric Doctor finding for ${modelName || scriptPath} in a fresh context. You have no notes from the session that found it. Run from the MAD repo root. ${RUN_HOW}
Artifact directory: ${nd.artifact}
1. Find the reproducer under that directory: a tarball or folder with its own run script (report.md names it). If there is none, return reproduced null and say so in notes.
2. Unpack it in a fresh directory under the run folder (\`mkdir -p ${RUN}/verify-numeric\`) and run its run script exactly as its README says. One command per call.
3. reproduced is true only if it prints the same non-finite or wrong value again.
4. If the artifact has a fix package with validate.sh, run validate.sh; fixValidated is true when it exits 0, false when it does not, null when there is no fix package.
5. If the artifact has a fix.patch file, copy it to ${RUN}/fix.patch (Read it and Write it with the Write tool) so pr_draft.md includes it.
Return reproduced, fixValidated, and notes (what you ran and what you saw).`,
    { label: 'verify-numeric', phase: 'Numeric', schema: VERIFY_N_SCHEMA, agentType: 'mad-debug-runner' }
  )
  const findings = [findingFor('numeric', {
    title: nd.title || 'Non-finite value (see the Numeric Doctor report)',
  }, {
    note: nd.claim || '',
    owner: 'model owner (the operation or model code)',
    selfCheck: true,
    reproduced: verifyN && verifyN.reproduced === true,
    numbers: { artifact: nd.artifact, fixValidated: verifyN ? verifyN.fixValidated : null, verifyNotes: verifyN ? verifyN.notes : '' },
  })]
  return finish('numeric', findings, { triage })
}

// ---------------------------------------------------------------- slowdown

if (!execute) {
  const plan = slowdownPlan()
  for (const c of plan) log(`Slowdown: ${c}`)
  return { execute: false, status: 'planned', route: 'slowdown', runId, runDir: RUN, triage, plan }
}

phase('Slowdown')
const SAMPLE = `${runId}-sample`
const sample = await measure('sample', {
  id: SAMPLE, timeoutSec: Math.floor(maxSec * 0.5), monitor: true, purpose: 'slowdown: sample run',
})
if (!sample || sample.status !== 'succeeded')
  return finish('slowdown', [], { triage, reason: `the sample run did not finish: ${(sample && (sample.reason || sample.status)) || 'no result'}` })

const scored = await scoreRun('sample', SAMPLE, true, `${RUN}/score.json`)
if (!scored || scored.status !== 'ok')
  return finish('slowdown', [], { triage, reason: `scoring failed: ${(scored && scored.reason) || 'no result'}` })
const sampleCurve = `.mad-debug/${SAMPLE}/curve.json`
const ranked = scored.ranked || []
log(`Score: drop at step ${scored.dropStep == null ? 'none' : scored.dropStep}. Supported: ${ranked.join(', ') || 'none'}.`)
if (!ranked.length) {
  return finish('slowdown', [], {
    triage, sampleCurve, scoreFile: `${RUN}/score.json`,
    reason: scored.reason || 'not determined: no cause is supported by the evidence (see the causes table)',
  })
}

const top = ranked.slice(0, 2)
const findings = []
for (const cause of ranked) {
  const scoreCause = (scored.causes || []).find(c => c.cause === cause) || { cause, title: cause }
  let reproduced = false
  let tested = false
  let numbers = {}
  let note = 'Not tested: outside the top two causes, so it stays self_checked.'
  if (top.includes(cause)) {
    tested = true
    if (cause === 'workload' || cause === 'slow_rank') {
      const w = await windowsTest(cause, SAMPLE)
      numbers = { windows: w && w.status, newKernels: w && w.newKernels, slowerKernels: w && w.slowerKernels, idleShareDelta: w && w.idleShareDelta, diff: w && w.diffPath }
      note = w && w.status === 'ran'
        ? `Profiled windows ran; ${(w.newKernels || []).length} new kernels after the drop. Not verified by a second run.`
        : `Windows did not run: ${(w && w.reason) || 'no result'}.`
    } else if (cause === 'throttle') {
      const second = await measure('second-throttle', {
        id: `${runId}-second-throttle`, timeoutSec: Math.floor(maxSec * 0.5), monitor: true,
        cooldownSec: 600, purpose: 'slowdown: throttle, second run after a cool-down',
      })
      if (second && second.status === 'succeeded') {
        const secondScore = await scoreRun('second-throttle', `${runId}-second-throttle`, true, `${RUN}/score_second.json`)
        const supports = !!(secondScore && (secondScore.causes || []).find(c => c.cause === 'throttle' && c.status === 'supported'))
        const v = await verifyCause('throttle', SAMPLE, null, {
          curve: `.mad-debug/${runId}-second-throttle/curve.json`, supports,
        })
        reproduced = !!(v && v.verified)
        numbers = { secondRunSupports: supports, method: v && v.method }
        note = reproduced ? 'The drop came back after a cool-down with the same clock signature.' : 'The second run did not confirm the drop.'
      } else {
        note = `The second run did not finish: ${(second && (second.reason || second.status)) || 'no result'}.`
      }
    } else {
      const test = await measure(`test-${cause}`, {
        id: `${runId}-test-${cause}`, timeoutSec: Math.floor(maxSec * 0.25), monitor: false,
        intervention: cause, arg: cfg.arg || null, purpose: `slowdown: test ${cause}`,
      })
      if (test && test.status === 'succeeded') {
        const v = await verifyCause(cause, SAMPLE, `${runId}-test-${cause}`)
        reproduced = !!(v && v.verified)
        numbers = { method: v && v.method, verify: v && v.numbers }
        note = reproduced ? `The intervention removed or shrank the drop (${v.method}).` : `The intervention did not remove the drop: ${(v && v.method) || 'not verified'}.`
      } else {
        note = `Not tested: ${(test && (test.reason || test.status)) || 'no result'}.`
      }
    }
  }
  findings.push(findingFor(cause, scoreCause, {
    note, reproduced, tested, numbers, multiNode: cause === 'slow_rank' && nodes > 1,
  }))
}

return finish('slowdown', findings, { triage, sampleCurve, scoreFile: `${RUN}/score.json` })
