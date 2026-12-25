// Unit tests for the Claude Code workflows in .claude/workflows/.
//
// A workflow is a script body that runs with injected globals (args, agent,
// parallel, phase, log). Each test runs the real script with a scripted mock
// agent(), so argument parsing, plan/execute behavior, context threading and
// the tune-search statistics are checked without Claude or a GPU.
//
//   node --test tools/tests/*.test.mjs

import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..')
const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor

// Helpers each workflow defines before it validates its arguments, exposed to
// the tests through a hook injected at the top of the body (function
// declarations are hoisted, so they exist before the script throws).
const HELPERS = {
  'mad-benchmark-sweep.js': ['tokenize', 'parseCli', 'pyLiteralToJson', 'normalizeContext'],
  'mad-tune-search.js': ['tokenize', 'parseCli', 'pyLiteralToJson', 'normalizeContext', 'stats', 'gate', 'leverFits', 'regexEscape'],
  'mad-optimize.js': ['tokenize', 'parseCli', 'pyLiteralToJson', 'normalizeContext', 'stats', 'gate', 'geakTaskFor', 'kernelGroupFor'],
  'mad-debug.js': ['tokenize', 'parseCli', 'pyLiteralToJson', 'normalizeContext', 'shellQuote', 'findingFor', 'ownerFor'],
}

function load(name) {
  const source = readFileSync(path.join(ROOT, '.claude', 'workflows', name), 'utf8')
  assert.match(source, /^export const meta = /)
  const body = source.replace(/^export const meta = /, 'const meta = ')
  const expose = `__expose(() => ({ ${HELPERS[name].join(', ')} }));\n`
  return new AsyncFunction('args', 'agent', 'parallel', 'phase', 'log', '__expose', expose + body)
}

// Run a workflow. `respond(prompt, opts)` plays every agent() call.
async function run(name, args, respond = () => null) {
  const calls = []
  const logs = []
  let helpers = null
  let parallelUsed = false
  const agent = async (prompt, opts = {}) => {
    calls.push({ prompt, opts })
    return respond(prompt, opts)
  }
  const parallel = async thunks => {
    parallelUsed = true
    return Promise.all(thunks.map(t => t().catch(() => null)))
  }
  let result, error
  try {
    result = await load(name)(args, agent, parallel, () => {}, m => logs.push(m), f => { helpers = f })
  } catch (e) {
    error = e
  }
  return { result, error, calls, logs, parallelUsed, helpers: () => helpers() }
}

const helpersOf = async name => (await run(name, undefined)).helpers()

// ── shared parsing helpers ────────────────────────────────────────────────

for (const name of Object.keys(HELPERS)) {
  test(`${name}: tokenize keeps quoted text together`, async () => {
    const { tokenize } = await helpersOf(name)
    assert.deepEqual(tokenize(`--tag x -c '{"a": "b c"}' --plan`), ['--tag', 'x', '-c', '{"a": "b c"}', '--plan'])
    assert.deepEqual(tokenize(`a "b 'c'" d`), ['a', "b 'c'", 'd'])
  })

  test(`${name}: a Python dict context becomes JSON`, async () => {
    const { normalizeContext } = await helpersOf(name)
    assert.deepEqual(
      normalizeContext(`{'docker_env_vars': {'HF_TOKEN': 'it\\'s'}, 'debug': True, 'x': None, 'n': [1, 2,],}`),
      { docker_env_vars: { HF_TOKEN: "it's" }, debug: true, x: null, n: [1, 2] })
    assert.deepEqual(normalizeContext('{"a": 1}'), { a: 1 })
    assert.equal(normalizeContext(''), null)
  })

  test(`${name}: an unparseable context fails loudly`, async () => {
    const { normalizeContext } = await helpersOf(name)
    assert.throws(() => normalizeContext("{'a': "), /additional-context/)
    assert.throws(() => normalizeContext('[1, 2]'), /must be an object/)
  })
}

// ── mad-benchmark-sweep ───────────────────────────────────────────────────

const SWEEP = 'mad-benchmark-sweep.js'

function sweepAgent(models = { dummy_multi: ['dummy/dummy_multi'] }) {
  return (prompt, opts) => {
    if (opts.label === 'resolve') {
      const tags = JSON.parse(prompt.match(/Tags: (\[.*\])/)[1])
      return {
        preflightOk: true,
        tags: tags.map(tag => ({ tag, models: models[tag] || [], error: models[tag] ? null : 'no match' })),
      }
    }
    if (opts.phase === 'Run') {
      const command = prompt.match(/Command: (.*)/)[1]
      const planned = prompt.includes('Do NOT execute')
      return { cell: opts.label, command, status: planned ? 'planned' : 'ran', performance: planned ? null : 1, metric: null }
    }
    return 'report'
  }
}

test('sweep: a tag is required', async () => {
  const { error, calls } = await run(SWEEP, '--plan')
  assert.match(error.message, /at least one tag/)
  assert.equal(calls.length, 0)
})

test('sweep: parseCli reads tags, gpu counts and options', async () => {
  const { parseCli } = await helpersOf(SWEEP)
  const cfg = parseCli(`--tags a,b c --ngpus 1,8 --timeout 60 -o out.csv -c "{'k': 1}"`)
  assert.deepEqual(cfg.tags, ['a', 'b', 'c'])
  assert.deepEqual(cfg.nGpus, ['1', '8'])
  assert.equal(cfg.timeout, '60')
  assert.equal(cfg.output, 'out.csv')
  assert.equal(cfg.additionalContext, "{'k': 1}")
  assert.equal(cfg.execute, false)
  assert.equal(parseCli('--tags a --execute').execute, true)
  assert.equal(parseCli('--tags a --execute --plan').execute, false)
})

test('sweep: plans by default and runs nothing', async () => {
  const { result, calls, parallelUsed } = await run(SWEEP, '--tags dummy_multi', sweepAgent())
  assert.equal(result.execute, false)
  assert.equal(parallelUsed, true)
  const cells = calls.filter(c => c.opts.phase === 'Run')
  assert.equal(cells.length, 1)
  assert.match(cells[0].prompt, /Do NOT execute/)
  assert.doesNotMatch(cells[0].prompt, /mad-run\.sh start/)
  assert.equal(result.cells[0].status, 'planned')
})

test('sweep: structured args also plan unless execute is true', async () => {
  const planned = await run(SWEEP, { tags: 'dummy_multi' }, sweepAgent())
  assert.equal(planned.result.execute, false)
  const executed = await run(SWEEP, { tags: ['dummy_multi'], execute: true }, sweepAgent())
  assert.equal(executed.result.execute, true)
})

test('sweep: --execute runs each cell through mad-run.sh, one at a time', async () => {
  const { result, calls, parallelUsed } = await run(SWEEP, '--tags dummy_multi --ngpus 1,2 --execute', sweepAgent())
  assert.equal(result.execute, true)
  assert.equal(parallelUsed, false)
  const cells = calls.filter(c => c.opts.phase === 'Run')
  assert.equal(cells.length, 2)
  for (const c of cells) {
    assert.match(c.prompt, /bash \.claude\/skills\/mad-common\/mad-run\.sh start sweep_/)
    assert.equal(c.opts.agentType, 'mad-benchmark-runner')
  }
})

test('sweep: the context and n_gpus reach every cell command as JSON', async () => {
  const { result } = await run(SWEEP, `--tags dummy_multi --ngpus 8 -c "{'docker_env_vars': {'HF': 'x'}}"`, sweepAgent())
  assert.match(result.cells[0].command, /--additional-context '\{"docker_env_vars":\{"HF":"x"\},"n_gpus":"8"\}'/)
})

test('sweep: an unresolved tag becomes an error cell and is not run', async () => {
  const { result, calls } = await run(SWEEP, '--tags dummy_multi,nope --execute', sweepAgent())
  const cells = calls.filter(c => c.opts.phase === 'Run')
  assert.equal(cells.length, 1)
  const bad = result.cells.find(c => c.cell === 'nope')
  assert.equal(bad.status, 'error')
  assert.match(bad.notes, /did not resolve/)
})

test('sweep: a group tag fans out per model and shared models run once', async () => {
  const models = { dummies: ['dummy/a', 'dummy/b'], dummy_a: ['dummy/a'] }
  const { result, calls } = await run(SWEEP, '--tags dummies,dummy_a --execute', sweepAgent(models))
  const cells = calls.filter(c => c.opts.phase === 'Run')
  assert.equal(cells.length, 2)
  assert.match(cells[0].prompt, /--tags 'dummy\/a'/)
  assert.match(cells[1].prompt, /--tags 'dummy\/b'/)
  assert.deepEqual(result.cells.map(c => c._viaTags), [['dummies', 'dummy_a'], ['dummies']])
})

test('sweep: a failed pre-flight stops before any cell', async () => {
  const { error, calls } = await run(SWEEP, '--tags dummy_multi --execute',
    (p, o) => o.label === 'resolve' ? { preflightOk: false, preflightOutput: 'no madengine', tags: [] } : null)
  assert.match(error.message, /Pre-flight failed/)
  assert.equal(calls.length, 1)
})

// ── mad-tune-search ───────────────────────────────────────────────────────

const TUNE = 'mad-tune-search.js'

test('tune-search: stats and the noise gate', async () => {
  const { stats, gate } = await helpersOf(TUNE)
  const base = stats([100, 102, 98])
  assert.equal(base.median, 100)
  assert.equal(base.spreadPct, 4)
  assert.equal(stats([1, 'x', NaN]).n, 1)

  assert.equal(gate(base, stats([110, 111, 109]), 'tok/s', 'tok/s', true).pass, true)
  assert.equal(gate(base, stats([103, 103, 103]), 'tok/s', 'tok/s', true).pass, false, 'inside the spread')
  assert.equal(gate(base, stats([110]), 'tok/s', 'tok/s', true).pass, false, 'one sample')
  assert.equal(gate(base, stats([110, 111]), 'tok/s', 'ms', true).pass, false, 'metric differs')
  assert.equal(gate(base, stats([90, 91, 89]), 'ms', 'ms', false).pass, true, 'latency: lower wins')
})

test('tune-search: parseCli defaults to plan mode', async () => {
  const { parseCli } = await helpersOf(TUNE)
  const cfg = parseCli('--tag a,b --repeats 2 --expect')
  assert.equal(cfg.tag, 'a')
  assert.deepEqual(cfg._extraTags, ['b'])
  assert.equal(cfg.repeats, 2)
  assert.equal(cfg.expect, true)
  assert.equal(cfg.execute, false)
  assert.equal(parseCli('--tag a --execute').execute, true)
})

test('tune-search: a tag is required', async () => {
  const { error, calls } = await run(TUNE, '--execute')
  assert.match(error.message, /needs one model tag/)
  assert.equal(calls.length, 0)
})

function tuneAgent({ models = ['dummy/dummy_multi'], tree = () => '', base = [100, 101, 99], cand = [110, 111, 109], trustworthy = true, card = null, proposals = null } = {}) {
  return (prompt, opts) => {
    const label = opts.label || ''
    if (label === 'resolve') return {
      resolvedModels: models, model: models[0], scriptPath: 'run.sh', baselineSummary: 'dummy',
      family: 'inference', pytorch: true, multipleResults: null, levers: ['max-num-seqs'],
    }
    if (label === 'baseline') return { status: 'ran', samples: base, metric: 'tok/s' }
    if (label.startsWith('tree:')) return { porcelain: tree(label) }
    if (label.startsWith('eval:')) {
      const planned = prompt.includes('Do NOT execute')
      return { status: planned ? 'planned' : 'ran', samples: planned ? [] : cand, metric: 'tok/s', commands: [] }
    }
    if (label.startsWith('verify:')) return { id: label.slice(7), trustworthy }
    if (opts.phase === 'Propose') return {
      candidates: proposals || [
        { id: 'c1', change: 'max-num-seqs=512', hypothesis: 'h', evidence: 'e', depth: 'dispatch', leverKind: 'arg' },
        { id: 'c2', change: 'HIP graphs', hypothesis: 'h', evidence: 'e', depth: 'dispatch', leverKind: 'env' },
      ],
    }
    if (opts.phase === 'Dispatch') return { status: 'ran', evidence: 'ev', bottleneck: 'compute', hotspots: [{ name: 'triton_mm', pct: 66 }] }
    if (opts.phase === 'Kernel') return { status: 'ran', evidence: 'ev', bottleneck: 'compute', card }
    if (['Operator', 'Assembly'].includes(opts.phase)) return { status: 'ran', evidence: 'ev', bottleneck: 'compute' }
    return 'report'
  }
}

test('tune-search: a tag must resolve to exactly one model', async () => {
  const { error } = await run(TUNE, '--tag vllm --execute', tuneAgent({ models: ['vllm/a', 'vllm/b'] }))
  assert.match(error.message, /exactly one model.*resolves to 2/)
})

test('tune-search: plan mode measures nothing and never reads git status', async () => {
  const { result, calls } = await run(TUNE, '--tag dummy_multi --candidates 2', tuneAgent())
  assert.equal(result.execute, false)
  assert.equal(calls.some(c => c.opts.label === 'baseline'), false)
  assert.equal(calls.some(c => (c.opts.label || '').startsWith('tree:')), false)
  assert.deepEqual(result.candidates.map(c => c.status), ['planned', 'planned'])
  assert.equal(result.candidates.some(c => c.verdict.trustworthy), false)
})

test('tune-search: a clean measured improvement is trustworthy', async () => {
  const { result, calls } = await run(TUNE, '--tag dummy_multi --candidates 2 --execute', tuneAgent())
  assert.equal(result.baseline.median, 100)
  assert.deepEqual(result.candidates.map(c => c.verdict.trustworthy), [true, true])
  const evals = calls.filter(c => (c.opts.label || '').startsWith('eval:'))
  assert.ok(evals.every(c => c.opts.agentType === 'mad-tuner'))
  assert.match(evals[0].prompt, /mad-run\.sh start/)
})

test('tune-search: the verifier can veto a passing gate', async () => {
  const { result } = await run(TUNE, '--tag dummy_multi --candidates 1 --execute', tuneAgent({ trustworthy: false }))
  assert.equal(result.candidates[0].gate.pass, true)
  assert.equal(result.candidates[0].verdict.trustworthy, false)
})

test('tune-search: a leaked edit discards the candidate and stops the search', async () => {
  const tree = label => (label === 'tree:c1' ? ' M scripts/vllm/configs/default.yaml' : '')
  const { result, calls, logs } = await run(TUNE, '--tag dummy_multi --candidates 2 --execute', tuneAgent({ tree }))
  assert.equal(result.candidates.length, 1)
  assert.equal(result.candidates[0].status, 'error')
  assert.deepEqual(result.candidates[0].samples, [])
  assert.equal(result.candidates[0].verdict.trustworthy, false)
  assert.match(result.candidates[0].notes, /default\.yaml/)
  assert.equal(calls.some(c => c.opts.label === 'eval:c2'), false)
  assert.ok(logs.some(m => /Not evaluated: c2/.test(m)))
})

test('tune-search: a Python-dict context reaches the clean baseline commands', async () => {
  const { calls } = await run(TUNE,
    `--tag dummy_multi --candidates 1 --execute -c "{'docker_env_vars': {'HF': 'x'}, 'tools': [{'name': 'rpd'}]}"`,
    tuneAgent())
  const baseline = calls.find(c => c.opts.label === 'baseline').prompt
  assert.match(baseline, /--additional-context '\{"docker_env_vars":\{"HF":"x"\}\}'/)
  assert.doesNotMatch(baseline, /"tools"/)
})

test('tune-search: plan mode prints all four rungs and never stacks rocm_trace_lite with rocprofv3', async () => {
  const { result, calls } = await run(TUNE, '--tag dummy_multi --candidates 1', tuneAgent())
  const phases = calls.map(c => c.opts.phase)
  for (const rung of ['Operator', 'Dispatch', 'Kernel', 'Assembly']) assert.ok(phases.includes(rung), rung)
  const dispatchPrompt = calls.find(c => c.opts.phase === 'Dispatch').prompt
  assert.match(dispatchPrompt, /context --mode warm --run-dir \/var\/tmp\/mad-kernel\/tune_dummy_multi_kernel[\s\S]*context --mode dispatch --run-dir \/var\/tmp\/mad-kernel\/tune_dummy_multi_kernel[\s\S]*kernel-tools\.py rank --run-dir \/var\/tmp\/mad-kernel\/tune_dummy_multi_kernel/)
  assert.match(dispatchPrompt, /kernel_rank\.json/)
  const kernel = calls.find(c => c.opts.phase === 'Kernel').prompt
  assert.doesNotMatch(kernel, /--mode warm/)
  assert.match(kernel, /kernel-tools\.py context --mode counters --group compute --kernel 'triton_mm'/)
  assert.match(kernel, /--additional-context-file \/var\/tmp\/mad-kernel\/tune_dummy_multi_kernel\/context\.json/)
  assert.doesNotMatch(kernel, /\$\(/)
  assert.match(kernel, /kernel-tools\.py card --run-dir \/var\/tmp\/mad-kernel\/tune_dummy_multi_kernel/)
  assert.match(calls.find(c => c.opts.phase === 'Assembly').prompt, /kernel-tools\.py asm --run-dir \/var\/tmp\/mad-kernel\/tune_dummy_multi_kernel --kernel 'triton_mm'/)
  for (const c of calls) {
    const tools = c.prompt.match(/"tools":\[[^\]]*\]/g) || []
    for (const t of tools) assert.ok(!(t.includes('rocm_trace_lite') && t.includes('rocprof')), t)
  }
  assert.equal(result.assembly.status, 'ran')
})

test('tune-search: a launch-bound dispatch skips the kernel and assembly rungs', async () => {
  const respond = tuneAgent()
  const { result } = await run(TUNE, '--tag dummy_multi --candidates 1',
    (p, o) => o.phase === 'Dispatch' ? { status: 'ran', evidence: 'gaps', bottleneck: 'launch', hotspots: [] } : respond(p, o))
  assert.equal(result.kernel.status, 'skipped')
  assert.equal(result.assembly.status, 'skipped')
})

test('tune-search: a kernel lever that does not match the card bound is dropped before measuring', async () => {
  const { leverFits } = await helpersOf(TUNE)
  assert.equal(leverFits({ depth: 'kernel', leverBound: 'bandwidth' }, 'latency'), false)
  assert.equal(leverFits({ depth: 'kernel', leverBound: 'any' }, 'latency'), true)
  assert.equal(leverFits({ depth: 'assembly', leverBound: 'latency' }, 'latency'), true)
  assert.equal(leverFits({ depth: 'dispatch' }, 'latency'), true, 'only kernel and assembly levers are filtered')
  assert.equal(leverFits({ depth: 'kernel', leverBound: 'bandwidth' }, 'unknown'), true, 'an unknown bound filters nothing')

  const card = { kernel: 'triton_mm', bound: 'latency', line: 'triton_mm: latency' }
  const proposals = [
    { id: 'vec', change: 'vectorize loads', hypothesis: 'h', evidence: 'e', depth: 'kernel', leverKind: 'env', leverBound: 'bandwidth' },
    { id: 'occ', change: 'num_warps=4', hypothesis: 'h', evidence: 'e', depth: 'kernel', leverKind: 'env', leverBound: 'latency' },
  ]
  const { result, calls, logs } = await run(TUNE, '--tag dummy_multi --candidates 2 --execute', tuneAgent({ card, proposals }))
  assert.deepEqual(result.candidates.map(c => c.id), ['occ'])
  assert.deepEqual(result.dropped.map(c => c.id), ['vec'])
  assert.equal(calls.some(c => c.opts.label === 'eval:vec'), false)
  assert.ok(logs.some(m => /Dropped candidate vec/.test(m)))
  assert.match(calls.find(c => c.opts.phase === 'Propose').prompt, /bound is "latency"/)
})

test('tune-search: the kernel regex escapes the dispatch name', async () => {
  const { regexEscape } = await helpersOf(TUNE)
  assert.equal(regexEscape('void at::native::f<4>(int)'), 'void at::native::f<4>\\(int\\)')
})

// The rule a counter run is held to, up to where its retry commands start.
const STALL_RULE = /Stall rule\.[\s\S]*?using these commands/

test('tune-search: a stalled counter run is stopped and retried once with --serialize', async () => {
  const { calls } = await run(TUNE, '--tag dummy_multi --candidates 1 --execute', tuneAgent())
  const kernel = calls.find(c => c.opts.phase === 'Kernel').prompt
  assert.match(kernel, STALL_RULE)
  assert.match(kernel, /status line says running \(not queued\) and `rocm-smi --showuse` reports 0% GPU use at every check for 10 minutes/)
  assert.match(kernel, /mad-run\.sh stop <run-id>/)
  assert.match(kernel, /Do not run the card command on the stopped run's output/)
  assert.match(kernel, /retry ONCE/)
  assert.match(kernel, /Never retry more than once/)
  assert.match(kernel, /return status "error"/)
  assert.match(kernel, /context --mode counters --group compute --kernel 'triton_mm' --serialize --run-dir \/var\/tmp\/mad-kernel\/tune_dummy_multi_kernel/)
  assert.match(kernel, /-o perf_tune_kernel_serial\.csv --additional-context-file \/var\/tmp\/mad-kernel\/tune_dummy_multi_kernel\/context\.json/)
  assert.doesNotMatch(kernel, /\$\(/)
  const [firstAttempt] = kernel.split('Stall rule.')
  assert.doesNotMatch(firstAttempt, /--serialize/, 'the first attempt is not serialized')
})

test('tune-search: plan mode prints the retry commands and runs no stall check', async () => {
  const { calls } = await run(TUNE, '--tag dummy_multi --candidates 1', tuneAgent())
  const kernel = calls.find(c => c.opts.phase === 'Kernel').prompt
  assert.match(kernel, /retry commands for a stalled counter run \(.*--serialize/)
  assert.doesNotMatch(kernel, /Stall rule\./)
})

test('tune-search: a preset run without a kernel card has no stall retry', async () => {
  const respond = tuneAgent()
  const { calls } = await run(TUNE, '--tag dummy_multi --candidates 1 --execute',
    (p, o) => o.phase === 'Dispatch' ? { status: 'ran', evidence: 'rccl', bottleneck: 'communication', hotspots: [] } : respond(p, o))
  const kernel = calls.find(c => c.opts.phase === 'Kernel').prompt
  assert.doesNotMatch(kernel, /Stall rule\./)
  assert.doesNotMatch(kernel, /--serialize/)
})

test('tune-search: a card from the serialized retry says so in the evidence', async () => {
  const card = { kernel: 'triton_mm', bound: 'latency', line: 'triton_mm: latency' }
  const respond = tuneAgent({ card })
  const kernelResult = serialized => ({ status: 'ran', evidence: 'ev', bottleneck: 'compute', card, ...(serialized ? { serialized } : {}) })
  const serial = await run(TUNE, '--tag dummy_multi --candidates 1 --execute',
    (p, o) => o.phase === 'Kernel' ? kernelResult(true) : respond(p, o))
  assert.equal(serial.result.kernel.serialized, true)
  assert.match(serial.result.kernel.evidence, /AMD_SERIALIZE_KERNEL=3 after the first counter run stalled: read them as ratios, not as a latency score/)
  assert.ok(serial.logs.some(m => /Kernel: ran \(serialized retry\)/.test(m)))
  assert.match(serial.calls.find(c => c.opts.phase === 'Propose').prompt, /AMD_SERIALIZE_KERNEL=3/)

  const plain = await run(TUNE, '--tag dummy_multi --candidates 1 --execute',
    (p, o) => o.phase === 'Kernel' ? kernelResult(false) : respond(p, o))
  assert.doesNotMatch(plain.result.kernel.evidence, /SERIALIZE/)
  assert.ok(plain.logs.every(m => !/serialized retry/.test(m)))
})

test('tune-search: a counter run that stalls twice leaves the search going without a bound', async () => {
  const respond = tuneAgent()
  const { result, calls } = await run(TUNE, '--tag dummy_multi --candidates 1 --execute',
    (p, o) => o.phase === 'Kernel' ? { status: 'error', evidence: 'stalled twice, stopped both', reason: 'GPU idle for 10 minutes on the retry' } : respond(p, o))
  assert.equal(result.kernel.status, 'error')
  assert.ok(calls.some(c => c.opts.phase === 'Assembly'), 'the code objects from the warm-up are still summarized')
  assert.match(calls.find(c => c.opts.phase === 'Propose').prompt, /bound is "unknown"/)
  assert.ok(result.candidates.length > 0)
})

// ── mad-optimize ──────────────────────────────────────────────────────────

const OPT = 'mad-optimize.js'

function optAgent(over = {}) {
  return (prompt, opts) => {
    const label = opts.label || ''
    if (label === 'resolve') return {
      preflightOk: true,
      resolvedModels: ['pyt_fam/pyt_fam_fastwam_geak'],
      model: 'pyt_fam/pyt_fam_fastwam_geak',
      dockerfile: '../../docker/pyt_fam',
      url: '',
      args: '--mode arm --arm geak',
      ...(over.resolve || {}),
    }
    if (label === 'setup') return over.setup || { status: 'ok', kernelWorkflowPresent: true, sha: 'fa86fd1e9bec56dadf27d6575a0c8f8ab7875c57' }
    if (label === 'source') return over.source || {
      status: 'ok', hasSource: true, suffixes: ['.py'],
      hostPath: '/tmp/fastwam-geak', containerPath: '/opt/faster-action-models/src/fastwam-geak',
    }
    if (label === 'baseline') return { status: 'ran', samples: [24.56, 24.70], metric: 'ms' }
    if (label === 'profile') return over.profile || { status: 'ran', topKernel: 'triton_mm 65.9%', performance: 25.2, metric: 'ms' }
    if (label === 'geak') return over.geak || { status: 'ok', expDir: '/home/me/GEAK/kernel_workflow/exp/team_1', geomean: 0.8 }
    if (label === 'patched') return over.patched || { status: 'ran', samples: [20.1, 20.2], metric: 'ms' }
    if (label === 'smoke') return { status: 'ran', performance: 1, metric: 'success_rate', baselineRate: null }
    return 'report'
  }
}

test('optimize: the latency gate matches tune-search', async () => {
  const { stats, gate } = await helpersOf(OPT)
  const narrow = stats([99.15, 100.85])
  const better = stats([97.65, 97.75])
  assert.ok(Math.abs(narrow.spreadPct - 1.7) < 1e-9)
  assert.equal(gate(narrow, better, 'ms', 'ms', false).pass, true, '2.3% improvement beats a 1.7% spread')
  const wide = stats([98.85, 101.15])
  const mild = stats([98.25, 98.35])
  assert.ok(Math.abs(wide.spreadPct - 2.3) < 1e-9)
  assert.equal(gate(wide, mild, 'ms', 'ms', false).pass, false, '1.7% improvement loses to a 2.3% spread')
})

test('optimize: plan mode prints the GEAK handoff and does not clone or run', async () => {
  const { result, calls, logs } = await run(OPT, '--tag pyt_fam_fastwam_geak --smoke-tag pyt_fam_fastwam_geak2_smoke', optAgent())
  assert.equal(result.status, 'planned')
  assert.equal(result.execute, false)
  const printed = logs.join('\n') + JSON.stringify(result)
  assert.match(printed, /kernel_workflow\.js/)
  assert.match(printed, /workflow_dir/)
  assert.match(printed, /"budget":1/)
  assert.match(printed, /git clone https:\/\/github.com\/AMD-AGI\/GEAK\.git "\$HOME\/GEAK"/)
  assert.equal(result.containerPath, '/opt/faster-action-models/src/fastwam-geak')
  assert.match(result.hostPath, /\$HOME\/\.mad-optimize\/pyt_fam_pyt_fam_fastwam_geak\/src/)
  assert.equal(calls.length, 1)
  assert.equal(calls[0].opts.label, 'resolve')
  for (const c of calls) {
    assert.doesNotMatch(c.prompt, /git clone/)
    assert.doesNotMatch(c.prompt, /madengine run/)
  }
})

test('optimize: a missing kernel_workflow.js stops before profile and GEAK', async () => {
  const { result, calls } = await run(OPT, '--tag pyt_fam_fastwam_geak --execute', optAgent({
    setup: { status: 'error', kernelWorkflowPresent: false, reason: 'kernel_workflow.js missing after clone' },
  }))
  assert.equal(result.status, 'error')
  assert.match(result.reason, /kernel_workflow\.js missing/)
  assert.equal(calls.some(c => c.opts.label === 'profile'), false)
  assert.equal(calls.some(c => c.opts.label === 'geak'), false)
})

test('optimize: no editable source stops before GEAK', async () => {
  const { result, calls } = await run(OPT, '--tag pyt_fam_fastwam_geak --execute', optAgent({
    source: { status: 'error', hasSource: false, reason: 'this image has no kernel source; pass --kernel-path' },
  }))
  assert.equal(result.status, 'error')
  assert.match(result.reason, /no kernel source/)
  assert.equal(calls.some(c => c.opts.label === 'geak'), false)
  assert.equal(calls.some(c => c.opts.label === 'baseline'), false)
})

test('optimize: an empty GEAK exp dir skips the patched score', async () => {
  const { result, calls } = await run(OPT, '--tag pyt_fam_fastwam_geak --execute', optAgent({
    geak: { status: 'error', expDir: '', geomean: 0.5, reason: 'GEAK_RUN_STATUS=failed final_patch=missing' },
  }))
  assert.equal(result.status, 'error')
  assert.match(result.reason, /GEAK failed: GEAK_RUN_STATUS=failed/, 'the GEAK agent reason is passed through')
  assert.equal(calls.some(c => c.opts.label === 'patched'), false)
  assert.equal(calls.some(c => c.opts.label === 'baseline'), true)
})

test('optimize: GEAK is launched through geak-run.sh, not the Workflow tool', async () => {
  const { calls } = await run(OPT, '--tag pyt_fam_fastwam_geak --execute', optAgent({
    profile: { status: 'ran', topKernel: 'triton_mm - 64.8%', kernelName: 'triton_mm', inSourceTree: false, performance: 25, metric: 'ms' },
    geak: { status: 'error', expDir: null, reason: 'x' },
  }))
  const g = calls.find(c => c.opts.label === 'geak')
  assert.ok(g, 'the geak agent ran')
  assert.match(g.prompt, /geak-run\.sh start opt_geak/)
  assert.match(g.prompt, /must not try to use one/)
  assert.doesNotMatch(g.prompt, /Invoke the Workflow tool/)
  assert.match(g.prompt, /eval_dir: /)
  assert.match(g.prompt, /Optimize the hottest GPU kernel "triton_mm"/)
  assert.match(g.prompt, /not defined in that tree/)
})

test('optimize: plan mode prints the kernel-card commands', async () => {
  const { result } = await run(OPT, '--tag pyt_fam_fastwam_geak', optAgent())
  assert.equal(result.kernelCommands.length, 4)
  assert.match(result.profileCommand, /--mode warm[\s\S]*-o perf_opt_warm\.csv[\s\S]*--mode dispatch[\s\S]*-o perf_opt_profile\.csv[\s\S]*kernel-tools\.py rank/)
  assert.match(result.kernelCommands[0], /kernel-tools\.py context --mode counters --group '<compute\|memory>' --kernel '<top dispatch kernel>'/)
  assert.match(result.kernelCommands[1], /madengine run .*-o perf_opt_kernel\.csv --additional-context-file \/var\/tmp\/mad-kernel\/opt_\S+_kernel\/context\.json/)
  assert.doesNotMatch(result.profileCommand, /\$\(/)
  assert.doesNotMatch(result.kernelCommands[1], /rocm_trace_lite/)
  assert.match(result.kernelCommands[3], /kernel-tools\.py asm/)
})

test('optimize: the GEAK task names the bound from the kernel card', async () => {
  const { geakTaskFor, kernelGroupFor } = await helpersOf(OPT)
  const profile = { kernelName: 'triton_mm', topKernel: 'triton_mm 66%', inSourceTree: false }
  const task = geakTaskFor(profile, { bound: 'latency', line: 'triton_mm: latency, occupancy 2 (registers)' })
  assert.match(task, /Optimize the hottest GPU kernel "triton_mm"/)
  assert.match(task, /It is latency-bound, so raise occupancy/)
  assert.match(task, /occupancy 2 \(registers\)/)
  assert.doesNotMatch(geakTaskFor(profile, { bound: 'unknown' }), /-bound, so/)
  assert.doesNotMatch(geakTaskFor(profile, null), /Kernel card/)
  assert.equal(kernelGroupFor('triton_mm'), 'compute')
  assert.equal(kernelGroupFor('triton_red_fused_add_mean'), 'memory')

  const { calls } = await run(OPT, '--tag pyt_fam_fastwam_geak --execute', optAgent({
    profile: { status: 'ran', topKernel: 'triton_mm 66%', kernelName: 'triton_mm', inSourceTree: false, performance: 25, metric: 'ms' },
    geak: { status: 'error', expDir: null, reason: 'x' },
  }))
  const k = calls.find(c => c.opts.label === 'kernel')
  assert.ok(k, 'the kernel-card agent ran')
  assert.match(k.prompt, /--group compute --kernel 'triton_mm'/)
})

test('optimize: plan mode gives GEAK a fixed eval_dir', async () => {
  const { result } = await run(OPT, '--tag pyt_fam_fastwam_geak', optAgent())
  assert.equal(result.status, 'planned')
  assert.match(result.geakInvocation.args.eval_dir, /geak_eval$/)
})

const OPT_PROFILE = { status: 'ran', topKernel: 'triton_mm 66%', kernelName: 'triton_mm', inSourceTree: false, performance: 25, metric: 'ms' }
const OPT_CARD = { kernel: 'triton_mm', bound: 'latency', line: 'triton_mm: latency' }

function optKernelAgent(kernelResult, over = {}) {
  const base = optAgent({ profile: OPT_PROFILE, geak: { status: 'error', expDir: null, reason: 'x' }, ...over })
  return (prompt, opts) => opts.label === 'kernel' ? kernelResult : base(prompt, opts)
}

test('optimize: plan mode prints the serialize retry beside the counter commands', async () => {
  const { result, logs } = await run(OPT, '--tag pyt_fam_fastwam_geak', optAgent())
  assert.equal(result.kernelCommands.length, 4)
  assert.doesNotMatch(result.kernelCommands.join('\n'), /--serialize/)
  assert.equal(result.kernelRetryCommands.length, 4)
  assert.match(result.kernelRetryCommands[0], /kernel-tools\.py context --mode counters --group '<compute\|memory>' --kernel '<top dispatch kernel>' --serialize --run-dir/)
  assert.match(result.kernelRetryCommands[1], /-o perf_opt_kernel_serial\.csv --additional-context-file \/var\/tmp\/mad-kernel\/opt_\S+_kernel\/context\.json/)
  assert.match(result.kernelRetryCommands[2], /kernel-tools\.py card/)
  assert.ok(logs.some(m => /Kernel card retry, only if the counter run stalls: .*--serialize/.test(m)))
})

test('optimize: a stalled counter run is stopped and retried once with --serialize', async () => {
  const { calls } = await run(OPT, '--tag pyt_fam_fastwam_geak --execute', optKernelAgent('report'))
  const kernel = calls.find(c => c.opts.label === 'kernel').prompt
  assert.match(kernel, STALL_RULE)
  assert.match(kernel, /status line says running \(not queued\) and `rocm-smi --showuse` reports 0% GPU use at every check for 10 minutes/)
  assert.match(kernel, /mad-run\.sh stop <run-id>/)
  assert.match(kernel, /retry ONCE/)
  assert.match(kernel, /fresh run id such as opt_kernel_serial/)
  assert.match(kernel, /--group compute --kernel 'triton_mm' --serialize --run-dir/)
  assert.match(kernel, /-o perf_opt_kernel_serial\.csv/)
  assert.match(kernel, /Never take a card from a stalled run you stopped/)
  assert.doesNotMatch(kernel, /\$\(/)
  const [firstAttempt] = kernel.split('Stall rule.')
  assert.doesNotMatch(firstAttempt, /--serialize/, 'the first attempt is not serialized')
})

test('optimize: a card from the serialized retry carries the note into the GEAK task', async () => {
  const { calls, logs } = await run(OPT, '--tag pyt_fam_fastwam_geak --execute',
    optKernelAgent({ status: 'ran', serialized: true, card: OPT_CARD }))
  const geak = calls.find(c => c.opts.label === 'geak').prompt
  assert.match(geak, /Kernel card: triton_mm: latency \(counters from the retry with AMD_SERIALIZE_KERNEL=3 after a stall: ratios, not a latency score\)/)
  assert.ok(logs.some(m => /Kernel card: triton_mm: latency \(counters from the retry/.test(m)))

  const plain = await run(OPT, '--tag pyt_fam_fastwam_geak --execute',
    optKernelAgent({ status: 'ran', card: OPT_CARD }))
  assert.doesNotMatch(plain.calls.find(c => c.opts.label === 'geak').prompt, /SERIALIZE/)
})

test('optimize: a counter run that stalls twice leaves GEAK without a kernel card', async () => {
  const { calls, logs } = await run(OPT, '--tag pyt_fam_fastwam_geak --execute',
    optKernelAgent({ status: 'error', notes: 'stalled on both attempts' }))
  assert.ok(logs.some(m => /Kernel card: none \(stalled on both attempts\)/.test(m)))
  assert.doesNotMatch(calls.find(c => c.opts.label === 'geak').prompt, /Kernel card:/)
})

test('both workflows hold a counter run to the same stall rule', async () => {
  const [tune, opt] = await Promise.all([
    run(TUNE, '--tag dummy_multi --candidates 1 --execute', tuneAgent()),
    run(OPT, '--tag pyt_fam_fastwam_geak --execute', optKernelAgent('report')),
  ])
  const rule = r => r.calls.find(c => c.opts.phase === 'Kernel' || c.opts.label === 'kernel').prompt.match(STALL_RULE)[0]
  assert.equal(rule(tune).replace(/such as \S+,/, ''), rule(opt).replace(/such as \S+,/, ''))
})

// ── mad-debug ─────────────────────────────────────────────────────────────

const DEBUG = 'mad-debug.js'
const DEBUG_TRIAGE_SLOW = {
  route: 'slowdown', ambiguous: false, routes: ['slowdown'], reasons: ['log shows a lasting drop of -20% from step 120'],
  dropStep: 120, dropPct: -20, shape: 'step', neededSteps: 156, baseline: 1000, priorsCount: 0,
}
const DEBUG_SCORE = {
  status: 'ok', ranked: ['memory', 'periodic'], dropStep: 120, dropPct: -20,
  causes: [
    { cause: 'memory', title: 'Memory growth or fragmentation', status: 'supported', score: 0.8, numbers: {} },
    { cause: 'periodic', title: 'Periodic work that gets more expensive', status: 'supported', score: 0.67, numbers: {} },
    { cause: 'throttle', title: 'Thermal or power throttling', status: 'contradicted', score: 0.2, numbers: {} },
    { cause: 'data', title: 'Data loading stalls', status: 'no_data', score: 0, numbers: {} },
    { cause: 'workload', title: 'Changes in the workload', status: 'contradicted', score: 0.1, numbers: {} },
    { cause: 'slow_rank', title: 'Communication or synchronization with one slow rank', status: 'no_data', score: 0, numbers: {} },
  ],
}

// A mock for mad-debug: `over` replaces any stage's answer by label.
function debugAgent(over = {}) {
  return (prompt, opts) => {
    const label = opts.label || ''
    if (label === 'resolve') return over.resolve || {
      preflightOk: true, resolvedModels: ['vllm/pyt_vllm_qwen3-8b'], model: 'vllm/pyt_vllm_qwen3-8b', nGpus: 8,
      dockerfile: '../../docker/pyt_vllm', url: '', args: '',
    }
    if (label === 'triage') return over.triage || DEBUG_TRIAGE_SLOW
    if (label === 'intake') return { status: 'ok' }
    if (label === 'bridge') return over.bridge || { status: 'ok', scriptPath: '.mad-debug/x/run.sh', reason: '' }
    if (label === 'nd') return over.nd || { status: 'succeeded', artifact: 'tools/numeric-doctor/artifacts/x', title: 'NaN in the loss', claim: 'The loss went NaN at step 150.' }
    if (label === 'verify-numeric') return over.verifyNumeric || { reproduced: true, fixValidated: null, notes: 'ran the reproducer' }
    if (label === 'sample') return over.sample || { status: 'succeeded', tagName: 'vllm/pyt_vllm_qwen3-8b', log: '.mad-runs/x/log', curve: '.mad-debug/x/curve.json', reason: '' }
    if (label === 'score-sample') return over.score || DEBUG_SCORE
    if (label.startsWith('score-second')) return over.secondScore || { ...DEBUG_SCORE, ranked: ['throttle'], causes: [{ cause: 'throttle', title: 'Thermal or power throttling', status: 'supported', score: 1, numbers: {} }] }
    if (label.startsWith('test-') || label === 'second-throttle') return over[label] || over.test || { status: 'succeeded', tagName: 'x', log: '.mad-runs/x/log', curve: 'c.json', reason: '' }
    if (label.startsWith('verify-')) return over.verify || { verified: true, method: 'intervention removes or shrinks the drop', numbers: {} }
    if (label.startsWith('windows-')) return over.windows || { status: 'ran', diffPath: 'k.json', newKernels: ['triton_new'], slowerKernels: [], idleShareDelta: 0.1, reason: '' }
    if (label === 'diagnose-hang') return over.hang || { status: 'ok', cause: 'collective_hang', title: 'Distributed collective / RCCL watchdog hang', owner: 'cluster or model owner', action: 'Run with NCCL_DEBUG=INFO' }
    if (label === 'diagnose-oom') return over.oom || { status: 'ok', cause: 'gpu_fragmentation', title: 'GPU OOM from allocator fragmentation', owner: 'model owner', action: 'Set PYTORCH_HIP_ALLOC_CONF=expandable_segments:True', canTestExpandable: true }
    if (label === 'card') return { status: 'ok', summary: 'Confirmed: memory' }
    return null
  }
}

const labelsOf = calls => calls.map(c => c.opts.label)

test('debug: a target or a script is required, and a symptom too', async () => {
  const none = await run(DEBUG, '--symptom "loss NaN"', debugAgent())
  assert.match(none.error.message, /needs --tag <model>/)
  const both = await run(DEBUG, '--tag a --script b.sh --symptom x', debugAgent())
  assert.match(both.error.message, /not both/)
  const nosym = await run(DEBUG, '--tag a', debugAgent())
  assert.match(nosym.error.message, /needs --symptom/)
  assert.equal(none.calls.length + both.calls.length + nosym.calls.length, 0)
})

test('debug: parseCli reads the flags and defaults to plan mode', async () => {
  const { parseCli } = await helpersOf(DEBUG)
  const cfg = parseCli(`--tag vllm/x --symptom "loss NaN at step 3k" --log t.log --max-hours 2 --max-gpus 4 --max-usd 5 --probe --arg num_workers=8 -c "{'k': 1}"`)
  assert.equal(cfg.tag, 'vllm/x')
  assert.equal(cfg.symptom, 'loss NaN at step 3k')
  assert.equal(cfg.maxHours, '2')
  assert.equal(cfg.probe, true)
  assert.equal(cfg.arg, 'num_workers=8')
  assert.equal(cfg.additionalContext, "{'k': 1}")
  assert.equal(cfg.execute, false)
  assert.equal(parseCli('--tag a --symptom s --execute').execute, true)
})

test('debug: the owner of a throttling cause is the node, of the rest the model', async () => {
  const { ownerFor } = await helpersOf(DEBUG)
  assert.match(ownerFor('throttle'), /node owner/)
  assert.match(ownerFor('slow_rank'), /cluster or node owner/)
  assert.equal(ownerFor('memory'), 'model owner')
})

test('debug: a finding records the score as a percentage and starts unverified', async () => {
  const { findingFor } = await helpersOf(DEBUG)
  const f = findingFor('memory', { title: 'Memory growth or fragmentation', score: 0.8 })
  assert.match(f.claim, /80% of its checks passed/)
  assert.equal(f.self_check, true)
  assert.equal(f.verification.reproduced, false)
  assert.equal(f.owner, 'model owner')
  assert.equal(findingFor('x', null, { reproduced: true, multiNode: true }).multi_node, true)
})

test('debug: plan mode resolves and triages, then prints the numeric route and runs nothing else', async () => {
  const { result, calls, logs } = await run(DEBUG, '--tag vllm/pyt_vllm_qwen3-8b --symptom "loss NaN at step 3k"',
    debugAgent({ triage: { route: 'numeric', ambiguous: false, routes: ['numeric'], reasons: ['log lines show NaN'], priorsCount: 0 } }))
  assert.equal(result.status, 'planned')
  assert.equal(result.route, 'numeric')
  assert.deepEqual(labelsOf(calls), ['resolve', 'triage'])
  assert.match(logs.join('\n'), /nd-session\.sh start dbg-/)
  assert.match(result.plan.join('\n'), /bridge --discover/)
})

test('debug: plan mode prints the slowdown plan with all six causes', async () => {
  const { result, calls } = await run(DEBUG, '--tag vllm/pyt_vllm_qwen3-8b --symptom "slows after 2k steps" --log t.log', debugAgent())
  assert.equal(result.status, 'planned')
  assert.equal(result.route, 'slowdown')
  assert.deepEqual(labelsOf(calls), ['resolve', 'triage'])
  const text = result.plan.join('\n')
  for (const c of ['memory:', 'throttle:', 'data:', 'periodic:', 'workload:', 'slow_rank:']) assert.match(text, new RegExp(c))
  assert.match(text, /gpu-monitor\.sh start/)
})

test('debug: an ambiguous route stops and asks for --kind, with no GPU step', async () => {
  const { result, calls } = await run(DEBUG, '--tag a --symptom "weird" --execute', debugAgent({
    triage: { route: 'unknown', ambiguous: true, routes: ['numeric', 'slowdown'], reasons: [] },
  }))
  assert.equal(result.status, 'stopped')
  assert.match(result.reason, /--kind numeric, slowdown, hang or oom/)
  assert.equal(calls.some(c => ['nd', 'sample', 'bridge'].includes(c.opts.label)), false)
})

test('debug: a hang or a crash is out of scope and gets a card, not a run', async () => {
  const { result, calls } = await run(DEBUG, '--tag a --symptom "hangs at step 10" --execute', debugAgent({
    triage: { route: 'out_of_scope', ambiguous: false, routes: ['out_of_scope'], reasons: ['hang evidence'] },
  }))
  assert.equal(result.status, 'reported')
  assert.equal(result.route, 'out_of_scope')
  assert.deepEqual(labelsOf(calls).filter(l => l !== 'resolve' && l !== 'triage' && l !== 'intake'), ['card'])
  assert.match(calls.find(c => c.opts.label === 'card').prompt, /--route out_of_scope/)
})

test('debug: numeric with a script runs Numeric Doctor, verifies it and writes a card', async () => {
  const { result, calls } = await run(DEBUG, { script: 'repro/run.sh', symptom: 'loss NaN at step 150', execute: true },
    debugAgent({ triage: { route: 'numeric', ambiguous: false, routes: ['numeric'], reasons: ['NaN'] } }))
  assert.equal(result.status, 'reported')
  const labels = labelsOf(calls)
  assert.ok(labels.includes('nd') && labels.includes('verify-numeric') && labels.includes('card'))
  assert.equal(labels.includes('bridge'), false, 'a script skips the bridge')
  assert.match(calls.find(c => c.opts.label === 'nd').prompt, /nd-session\.sh start dbg-script-\S+-nd repro\/run\.sh/)
  const card = calls.find(c => c.opts.label === 'card').prompt
  assert.match(card, /"id": "numeric"/)
  assert.match(card, /"self_check": true/)
  assert.match(card, /"reproduced": true/)
})

test('debug: numeric with a tag bridges the model and passes the bridge script to Numeric Doctor', async () => {
  const { calls } = await run(DEBUG, '--tag vllm/pyt_vllm_qwen3-8b --symptom "loss NaN" --execute',
    debugAgent({ triage: { route: 'numeric', ambiguous: false, routes: ['numeric'], reasons: [] },
      bridge: { status: 'ok', scriptPath: '.mad-debug/RUN/run.sh', reason: '' } }))
  assert.ok(labelsOf(calls).includes('bridge'))
  assert.match(calls.find(c => c.opts.label === 'bridge').prompt, /bridge --discover .* --tag 'vllm\/pyt_vllm_qwen3-8b'/)
  assert.match(calls.find(c => c.opts.label === 'nd').prompt, /nd-session\.sh start \S+-nd \.mad-debug\/RUN\/run\.sh/)
})

test('debug: a refused Numeric Doctor lease ends the route with the reason on the card', async () => {
  const { result, calls } = await run(DEBUG, { script: 'run.sh', symptom: 'NaN', execute: true },
    debugAgent({ triage: { route: 'numeric', ambiguous: false, routes: ['numeric'], reasons: [] },
      nd: { status: 'refused', artifact: null, reason: 'runtime budget exhausted' } }))
  assert.equal(result.status, 'reported')
  assert.match(result.reason, /refused by the lease/)
  assert.equal(labelsOf(calls).includes('verify-numeric'), false)
  assert.match(calls.find(c => c.opts.label === 'card').prompt, /exactly this content:\n\[\]\n/)
})

test('debug: a slowdown runs a monitored sample, scores it and tests the top two causes', async () => {
  const { result, calls } = await run(DEBUG, '--tag vllm/pyt_vllm_qwen3-8b --symptom "slows after 2k steps" --log t.log --execute',
    debugAgent())
  assert.equal(result.status, 'reported')
  const labels = labelsOf(calls)
  for (const l of ['sample', 'score-sample', 'test-memory', 'verify-memory', 'test-periodic', 'verify-periodic', 'card']) assert.ok(labels.includes(l), l)
  assert.equal(labels.includes('test-throttle'), false, 'only the top two are tested')
  const sample = calls.find(c => c.opts.label === 'sample').prompt
  assert.match(sample, /gpu-monitor\.sh start dbg-\S+-sample 5/)
  assert.match(sample, /mad-run\.sh start dbg-\S+-sample -- madengine run/)
  assert.match(sample, /lease admit/)
  assert.doesNotMatch(sample, /PYTHONPATH/, 'no probe unless asked')
  const card = calls.find(c => c.opts.label === 'card').prompt
  assert.match(card, /"cause": "memory"/)
  assert.match(card, /"reproduced": true/)
  assert.match(card, /--score .*score\.json/)
})

test('debug: with the probe on, every curve command can fall back to the probe', async () => {
  const { calls } = await run(DEBUG, '--tag vllm/x --symptom "slows" --probe --execute', debugAgent())
  const sample = calls.find(c => c.opts.label === 'sample').prompt
  assert.match(sample, /debug-tools\.py curve --log \.mad-runs\/\S+-sample\/log --probe \.mad-debug\/\S+-sample\/probe\.jsonl --out/)
  const score = calls.find(c => c.opts.label === 'score-sample').prompt
  assert.match(score, /curve --log \S+ --probe \S+\/probe\.jsonl --out/)
  const off = await run(DEBUG, '--tag vllm/x --symptom "slows" --execute', debugAgent())
  assert.doesNotMatch(off.calls.find(c => c.opts.label === 'sample').prompt, /--probe/)
})

test('debug: hang route diagnoses from log and writes a card', async () => {
  const { result, calls } = await run(DEBUG, '--tag vllm/x --symptom "hangs on all_reduce" --log h.log --execute',
    debugAgent({ triage: { route: 'hang', ambiguous: false, routes: ['hang'], reasons: ['hang evidence'] } }))
  assert.equal(result.status, 'reported')
  assert.equal(result.route, 'hang')
  assert.ok(labelsOf(calls).includes('diagnose-hang'))
  assert.ok(labelsOf(calls).includes('card'))
})

test('debug: oom route diagnoses fragmentation and tests expandable_segments', async () => {
  const { result, calls } = await run(DEBUG, '--tag vllm/x --symptom "HIP out of memory" --log o.log --execute',
    debugAgent({ triage: { route: 'oom', ambiguous: false, routes: ['oom'], reasons: ['OOM evidence'] } }))
  assert.equal(result.status, 'reported')
  assert.equal(result.route, 'oom')
  assert.ok(labelsOf(calls).includes('diagnose-oom'))
  assert.ok(labelsOf(calls).includes('test-oom-expandable'))
  assert.ok(labelsOf(calls).includes('card'))
})

test('debug: serving slowdown passes --log to score and tests kv_cache intervention', async () => {
  const servingAgent = debugAgent({
    score: {
      status: 'ok',
      ranked: ['kv_cache'],
      causes: [{ cause: 'kv_cache', title: 'KV cache saturation, preemption or swapping', status: 'supported', score: 1.0, numbers: { kv_cache_post_pct: 96.5 } }],
      dropStep: 30, dropPct: -60, reason: '',
    },
  })
  const { result, calls } = await run(DEBUG, '--tag vllm/pyt_vllm_qwen3-8b --symptom "vllm TTFT degrades" --arg max_num_seqs=16 --execute', servingAgent)
  assert.equal(result.status, 'reported')
  const scorePrompt = calls.find(c => c.opts.label === 'score-sample').prompt
  assert.match(scorePrompt, /debug-tools\.py score --curve \S+ --log \.mad-runs\/\S+-sample\/log/)
  const testPrompt = calls.find(c => c.opts.label === 'test-kv_cache').prompt
  assert.match(testPrompt, /intervention --cause kv_cache/)
  assert.match(testPrompt, /--arg 'max_num_seqs=16'/)
})

test('debug: --gpus pins docker_gpus in local context unless already set', async () => {
  const anyGpu = debugAgent({ resolve: { preflightOk: true, resolvedModels: ['vllm/x'], model: 'vllm/x', nGpus: null, dockerfile: '', url: '', args: '' } })
  const { calls } = await run(DEBUG, '--tag vllm/x --symptom "slows" --gpus 1 --execute', anyGpu)
  const sample = calls.find(c => c.opts.label === 'sample').prompt
  assert.match(sample, /"docker_gpus":"0"/)
  const explicit = await run(DEBUG, `--tag vllm/x --symptom "slows" --gpus 1 -c '{"docker_gpus":"2,3"}' --execute`, anyGpu)
  const sample2 = explicit.calls.find(c => c.opts.label === 'sample').prompt
  assert.match(sample2, /"docker_gpus":"2,3"/)
})

test('debug: the probe context is written with the repo path and the probe mounts', async () => {
  const { calls } = await run(DEBUG, '--tag vllm/x --symptom "slows" --probe --tokens-per-step 4096 --execute', debugAgent())
  const sample = calls.find(c => c.opts.label === 'sample').prompt
  assert.match(sample, /MAD_DEBUG_PROBE/)
  assert.match(sample, /"PYTHONPATH":"\/mad_debug_probe"/)
  assert.match(sample, /__REPO__\/\.claude\/skills\/mad-common\/debug-probe/)
  assert.match(sample, /"MAD_DEBUG_TOKENS_PER_STEP":"4096"/)
})

// The mock agent does not enforce tool lists, so a prompt can ask for a tool its agent type lacks
// (a real run did: "With the Write tool" sent to an agent that had no Write). Check every step.
function agentTools(type) {
  const text = readFileSync(path.join(ROOT, '.claude', 'agents', `${type}.md`), 'utf8')
  const m = text.match(/^tools:\s*(.+)$/m)
  assert.ok(m, `${type} has a tools line`)
  return m[1].split(',').map(t => t.trim())
}

test('debug: every agent step uses an agent type that has the tools its prompt asks for', async () => {
  const runs = [
    [{ tag: 'vllm/pyt_vllm_qwen3-8b', symptom: 'slows after 2k steps', log: 't.log', execute: true, probe: true }, debugAgent(), 'sample'],
    [{ script: 'repro/run.sh', symptom: 'loss NaN at step 150', execute: true },
      debugAgent({ triage: { route: 'numeric', ambiguous: false, routes: ['numeric'], reasons: ['NaN'] } }), 'nd'],
  ]
  for (const [args, agentFn, reached] of runs) {
    const { calls } = await run(DEBUG, args, agentFn)
    assert.ok(labelsOf(calls).includes(reached), `the run reached ${reached}: ${labelsOf(calls)}`)
    for (const c of calls) {
      const tools = agentTools(c.opts.agentType)
      if (/Write tool/.test(c.prompt)) assert.ok(tools.includes('Write'), `${c.opts.label}: prompt asks for Write, ${c.opts.agentType} has ${tools}`)
      assert.ok(tools.includes('Bash'), c.opts.label)
    }
  }
})

test('debug: a slowdown with no supported cause stops at not determined, with a card', async () => {
  const { result, calls } = await run(DEBUG, '--tag vllm/x --symptom "slows" --execute', debugAgent({
    score: { ...DEBUG_SCORE, ranked: [], reason: 'not_determined' },
  }))
  assert.equal(result.status, 'reported')
  assert.match(result.reason, /not_determined|not determined/)
  assert.equal(labelsOf(calls).some(l => l.startsWith('test-')), false)
})

test('debug: a sample run that the lease refuses ends the slowdown with the reason', async () => {
  const { result, calls } = await run(DEBUG, '--tag vllm/x --symptom "slows" --execute', debugAgent({
    sample: { status: 'refused', reason: 'runtime budget exhausted' },
  }))
  assert.match(result.reason, /sample run did not finish: runtime budget exhausted/)
  assert.equal(labelsOf(calls).includes('score-sample'), false)
  assert.equal(labelsOf(calls).includes('card'), true)
})

test('debug: a workload change is tested with two profiled windows, not a madengine intervention', async () => {
  const { calls } = await run(DEBUG, '--tag vllm/x --symptom "slows" --execute', debugAgent({
    score: { ...DEBUG_SCORE, ranked: ['workload'], causes: [{ cause: 'workload', title: 'Changes in the workload', status: 'supported', score: 0.75, numbers: {} }] },
  }))
  const windows = calls.find(c => c.opts.label === 'windows-workload').prompt
  assert.match(windows, /kernel-tools\.py context --mode dispatch --window <start_ms>:<duration_ms>/)
  assert.match(windows, /kernel-tools\.py diff --before/)
  assert.equal(labelsOf(calls).includes('test-workload'), false)
  const card = calls.find(c => c.opts.label === 'card').prompt
  assert.match(card, /"newKernels": \[\n\s+"triton_new"/)
})

test('debug: throttling is tested by a second run after a cool-down, and verified with --second-supports', async () => {
  const { calls } = await run(DEBUG, '--tag vllm/x --symptom "slows" --execute', debugAgent({
    score: { ...DEBUG_SCORE, ranked: ['throttle'], causes: [{ cause: 'throttle', title: 'Thermal or power throttling', status: 'supported', score: 1, numbers: {} }] },
  }))
  const second = calls.find(c => c.opts.label === 'second-throttle').prompt
  assert.match(second, /sleep 600/)
  assert.match(second, /gpu-monitor\.sh start dbg-\S+-second-throttle/)
  const verify = calls.find(c => c.opts.label === 'verify-throttle').prompt
  assert.match(verify, /--second \.mad-debug\/dbg-\S+-second-throttle\/curve\.json --second-supports/)
  assert.doesNotMatch(verify, /--intervention/)
})

test('debug: a data test without --arg is reported as needs_arg, not verified', async () => {
  const { result, calls } = await run(DEBUG, '--tag vllm/x --symptom "slows" --execute', debugAgent({
    score: { ...DEBUG_SCORE, ranked: ['data', 'memory'], causes: [{ cause: 'data', title: 'Data loading stalls', status: 'supported', score: 1, numbers: {} }, { cause: 'memory', title: 'Memory growth or fragmentation', status: 'supported', score: 0.5, numbers: {} }] },
    'test-data': { status: 'needs_arg', reason: 'pass --arg num_workers=<n>' },
  }))
  assert.equal(labelsOf(calls).includes('verify-data'), false)
  const card = calls.find(c => c.opts.label === 'card').prompt
  assert.match(card, /Not tested: pass --arg num_workers=<n>/)
  assert.equal(result.status, 'reported')
})

test('debug: a slow rank on several nodes is a multi-node finding and stays claimed', async () => {
  const { calls } = await run(DEBUG, '--tag vllm/x --symptom "slows" --nodes 2 --execute', debugAgent({
    score: { ...DEBUG_SCORE, ranked: ['slow_rank'], causes: [{ cause: 'slow_rank', title: 'Communication or synchronization with one slow rank', status: 'supported', score: 0.6, numbers: {} }] },
  }))
  const card = calls.find(c => c.opts.label === 'card').prompt
  assert.match(card, /"multi_node": true/)
})

test('debug: every intervention runs under the lease, and nothing runs with the profiler on the sample', async () => {
  const { calls } = await run(DEBUG, '--tag vllm/x --symptom "slows" --execute', debugAgent())
  for (const c of calls.filter(c => ['sample', 'test-memory', 'test-periodic'].includes(c.opts.label))) {
    assert.match(c.prompt, /lease admit/)
    assert.doesNotMatch(c.prompt, /rocprofv3|kernel-tools\.py context/)
  }
})

test('debug: hang without --log injects PYTHONFAULTHANDLER and TORCH_DISTRIBUTED_DEBUG, and schema accepts hang/oom', async () => {
  const { calls } = await run(DEBUG, '--tag vllm/x --symptom "hung" --execute', debugAgent({
    triage: { route: 'hang', ambiguous: false, routes: ['hang'], reasons: ['hang evidence'] },
    'hang-sample': { status: 'succeeded', tagName: 'vllm/x', log: '.mad-runs/h/log', curve: '.mad-debug/h/curve.json' },
    'diagnose-hang': { status: 'ok', cause: 'collective_hang', title: 'Collective hang', owner: 'cluster', action: 'debug', numbers: { collective_lines: 2 } },
  }))
  const triageCall = calls.find(c => c.opts.label === 'triage')
  assert.ok(triageCall.opts.schema.properties.route.enum.includes('hang'))
  assert.ok(triageCall.opts.schema.properties.route.enum.includes('oom'))
  const hangSample = calls.find(c => c.opts.label === 'hang-sample')
  assert.match(hangSample.prompt, /PYTHONFAULTHANDLER/)
  assert.match(hangSample.prompt, /TORCH_DISTRIBUTED_DEBUG/)
})

test('debug: hang and OOM hooks get the mounts and PYTHONPATH even with the probe off, and no probe variable', async () => {
  const { calls } = await run(DEBUG, '--tag vllm/x --symptom "hung" --execute', debugAgent({
    triage: { route: 'hang', ambiguous: false, routes: ['hang'], reasons: ['hang evidence'] },
    'hang-sample': { status: 'succeeded', tagName: 'vllm/x', log: '.mad-runs/h/log', curve: '.mad-debug/h/curve.json' },
    'diagnose-hang': { status: 'ok', cause: 'host_deadlock', title: 'x', owner: 'y', action: 'z', numbers: {} },
  }))
  const hangSample = calls.find(c => c.opts.label === 'hang-sample').prompt
  assert.match(hangSample, /"PYTHONPATH":"\/mad_debug_probe"/)
  assert.match(hangSample, /"\/mad_debug":"__REPO__\/\.mad-debug\/dbg-[^"]*-hang"/)
  assert.match(hangSample, /"MAD_DEBUG_HANG_STACK_DIR":"\/mad_debug\/stacks"/)
  assert.doesNotMatch(hangSample, /MAD_DEBUG_PROBE/)

  // Preserve an existing PYTHONPATH from -c instead of overwriting it.
  const withPy = await run(DEBUG, `--tag vllm/x --symptom "hung" -c '{"docker_env_vars": {"PYTHONPATH": "/workspace/src"}}' --execute`, debugAgent({
    triage: { route: 'hang', ambiguous: false, routes: ['hang'], reasons: ['hang evidence'] },
    'hang-sample': { status: 'succeeded', tagName: 'vllm/x', log: '.mad-runs/h/log', curve: '.mad-debug/h/curve.json' },
    'diagnose-hang': { status: 'ok', cause: 'host_deadlock', title: 'x', owner: 'y', action: 'z', numbers: {} },
  }))
  const hangSamplePy = withPy.calls.find(c => c.opts.label === 'hang-sample').prompt
  assert.match(hangSamplePy, /"PYTHONPATH":"\/mad_debug_probe:\/workspace\/src"/)
})

test('debug: the hang and OOM diagnose steps run their digest commands after the classifier', async () => {
  const hang = await run(DEBUG, '--tag vllm/x --symptom "hung" --execute', debugAgent({
    triage: { route: 'hang', ambiguous: false, routes: ['hang'], reasons: ['hang evidence'] },
    'hang-sample': { status: 'succeeded', tagName: 'vllm/x', log: '.mad-runs/h/log', curve: '.mad-debug/h/curve.json' },
    'diagnose-hang': { status: 'ok', cause: 'collective_hang', title: 'x', owner: 'y', action: 'z', numbers: {} },
  }))
  const hangDiag = hang.calls.find(c => c.opts.label === 'diagnose-hang').prompt
  assert.match(hangDiag, /hang_digest\.py/)
  assert.match(hangDiag, /--fr-dir \.mad-debug\/dbg-[^ ]*-hang --stacks \.mad-debug\/dbg-[^ ]*-hang\/stacks/)

  const oom = await run(DEBUG, '--tag vllm/x --symptom "oom" --execute', debugAgent({
    triage: { route: 'oom', ambiguous: false, routes: ['oom'], reasons: ['oom evidence'] },
    'oom-sample': { status: 'succeeded', tagName: 'vllm/x', log: '.mad-runs/o/log', curve: '.mad-debug/o/curve.json' },
    'diagnose-oom': { status: 'ok', cause: 'gpu_capacity', title: 'x', owner: 'y', action: 'z', numbers: {} },
  }))
  const oomSample = oom.calls.find(c => c.opts.label === 'oom-sample').prompt
  assert.match(oomSample, /"MAD_DEBUG_OOM_SNAPSHOT":"\/mad_debug\/oom_snapshot\.pickle"/)
  const oomDiag = oom.calls.find(c => c.opts.label === 'diagnose-oom').prompt
  assert.match(oomDiag, /oom_digest\.py/)
  assert.match(oomDiag, /--snapshot \.mad-debug\/dbg-[^ ]*-oom\/oom_snapshot\.pickle/)
})

test('debug: hang or oom with --script and no --log stops cleanly', async () => {
  const { result } = await run(DEBUG, '--script repro/run.sh --symptom "hung" --kind hang --execute', debugAgent({
    triage: { route: 'hang', ambiguous: false, routes: ['hang'], reasons: ['hang'] },
  }))
  assert.equal(result.status, 'stopped')
  assert.match(result.reason, /needs --log or --tag/)
})
