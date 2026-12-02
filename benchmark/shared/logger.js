'use strict';
/**
 * JavaScript counterpart of shared/logger.py for the frontend benchmarks.
 *
 * Writes the SAME result schema (JSON per run + a row in results/all_results.csv) so that
 * shared/report_generator.py can aggregate Python and Node results together.
 * Zero dependencies (Node >= 18).
 */
const fs = require('fs');
const path = require('path');
const http = require('http');
const https = require('https');

const BENCH_ROOT = path.resolve(__dirname, '..');
const DEFAULT_RESULTS_DIR = path.join(BENCH_ROOT, 'results');
const CSV_COLUMNS = ['timestamp', 'domain', 'test_name', 'mode', 'p50_ms', 'p95_ms', 'p99_ms',
  'throughput', 'throughput_unit', 'status', 'checks_passed', 'checks_total', 'file'];

// ---------------------------------------------------------------- env / CLI
function loadEnv(file) {
  const p = file || path.join(BENCH_ROOT, '.env');
  if (!fs.existsSync(p)) return;
  for (let line of fs.readFileSync(p, 'utf8').split(/\r?\n/)) {
    line = line.trim();
    if (!line || line.startsWith('#') || !line.includes('=')) continue;
    const i = line.indexOf('=');
    const key = line.slice(0, i).trim();
    let val = line.slice(i + 1).trim();
    if (/^(['"]).*\1$/.test(val)) val = val.slice(1, -1);
    else if (val.includes(' #')) val = val.split(' #')[0].trim();
    if (!(key in process.env)) process.env[key] = val;
  }
}

/**
 * Tiny argv parser. spec: { name: { type: 'string'|'number'|'boolean', default, help } }
 * Supports --flag value, --flag=value, and boolean --flag / --no-flag.
 */
function parseArgs(spec, argv = process.argv.slice(2), description = '') {
  const envFileIdx = argv.findIndex((a) => a === '--env-file' || a.startsWith('--env-file='));
  if (envFileIdx >= 0) {
    const a = argv[envFileIdx];
    loadEnv(a.includes('=') ? a.split('=')[1] : argv[envFileIdx + 1]);
  } else loadEnv();
  const full = {
    output: { type: 'string', default: process.env.RESULTS_DIR || DEFAULT_RESULTS_DIR, help: 'Directory for JSON results' },
    mock: { type: 'boolean', default: false, help: 'Force mock mode (synthetic numbers / built-in demo target)' },
    live: { type: 'boolean', default: false, help: 'Force live mode (fail instead of falling back to mock)' },
    quiet: { type: 'boolean', default: false, help: 'Suppress the console summary table' },
    seed: { type: 'number', default: Number(process.env.BENCH_SEED || 1234), help: 'Random seed for mock data' },
    'env-file': { type: 'string', default: null, help: 'Alternative .env file' },
    help: { type: 'boolean', default: false, help: 'Show this help' },
    ...spec,
  };
  const out = {};
  for (const [k, v] of Object.entries(full)) out[k] = v.default;
  for (let i = 0; i < argv.length; i++) {
    let a = argv[i];
    if (!a.startsWith('--')) throw new Error(`Unexpected argument: ${a}`);
    let name = a.slice(2);
    let val = null;
    if (name.includes('=')) [name, val] = [name.split('=')[0], name.split('=').slice(1).join('=')];
    let negate = false;
    if (!(name in full) && name.startsWith('no-') && full[name.slice(3)]?.type === 'boolean') { negate = true; name = name.slice(3); }
    const def = full[name];
    if (!def) throw new Error(`Unknown option --${name} (try --help)`);
    if (def.type === 'boolean') out[name] = val === null ? !negate : val !== 'false';
    else {
      if (val === null) val = argv[++i];
      if (val === undefined) throw new Error(`Option --${name} needs a value`);
      out[name] = def.type === 'number' ? Number(val) : val;
      if (def.type === 'number' && Number.isNaN(out[name])) throw new Error(`--${name} must be a number`);
    }
  }
  if (out.help) {
    console.log(`${description}\n\nOptions:`);
    for (const [k, v] of Object.entries(full)) console.log(`  --${k.padEnd(22)} ${v.help || ''}${v.default !== null && v.default !== undefined && v.default !== false ? `  (default: ${v.default})` : ''}`);
    process.exit(0);
  }
  return out;
}

function httpProbe(url, timeoutMs = 1500) {
  return new Promise((resolve) => {
    if (!url) return resolve(false);
    let u;
    try { u = new URL(url); } catch { return resolve(false); }
    const lib = u.protocol === 'https:' ? https : http;
    const req = lib.get(u, { timeout: timeoutMs }, (res) => { res.resume(); resolve(true); });
    req.on('timeout', () => { req.destroy(); resolve(false); });
    req.on('error', () => resolve(false));
  });
}

// ---------------------------------------------------------------- statistics
function percentile(values, pct) {
  const v = values.filter((x) => Number.isFinite(x)).sort((a, b) => a - b);
  if (!v.length) return NaN;
  if (v.length === 1) return v[0];
  const k = ((v.length - 1) * pct) / 100;
  const lo = Math.floor(k), hi = Math.ceil(k);
  return lo === hi ? v[k] : v[lo] + (v[hi] - v[lo]) * (k - lo);
}
const round = (x, d = 3) => (typeof x === 'number' ? (Number.isFinite(x) ? Math.round(x * 10 ** d) / 10 ** d : null) : x);

function latencyStats(values) {
  const v = (values || []).filter((x) => Number.isFinite(x));
  if (!v.length) return { count: 0, min: null, mean: null, p50: null, p95: null, p99: null, max: null };
  return {
    count: v.length, min: round(Math.min(...v)), mean: round(v.reduce((a, b) => a + b, 0) / v.length),
    p50: round(percentile(v, 50)), p95: round(percentile(v, 95)), p99: round(percentile(v, 99)), max: round(Math.max(...v)),
  };
}

const OPS = { '<=': (a, b) => a <= b, '>=': (a, b) => a >= b, '<': (a, b) => a < b, '>': (a, b) => a > b, '==': (a, b) => a === b };
function check(name, value, op, threshold, unit = '') {
  const ok = typeof value === 'number' && Number.isFinite(value) && OPS[op](value, threshold);
  return { name, value: round(value, 4), op, threshold, unit, passed: !!ok };
}

// ---------------------------------------------------------------- results
function clean(o) {
  if (Array.isArray(o)) return o.map(clean);
  if (o && typeof o === 'object') return Object.fromEntries(Object.entries(o).map(([k, v]) => [k, clean(v)]));
  if (typeof o === 'number') return round(o, 4);
  return o === undefined ? null : o;
}

function makeResult(domain, testName, { latenciesMs, latency, throughput = null, throughputUnit = 'req/s', metrics = {},
  checks = [], mode = 'live', params = {}, notes = [], status } = {}) {
  const lat = latency || latencyStats(latenciesMs);
  return {
    timestamp: new Date().toISOString().replace(/\.\d+Z$/, '+00:00'),
    domain, test_name: testName, mode,
    p50_ms: lat.p50, p95_ms: lat.p95, p99_ms: lat.p99,
    throughput: round(throughput), throughput_unit: throughputUnit,
    status: status || (checks.every((c) => c.passed) ? 'pass' : 'fail'),
    latency: lat, checks, metrics: clean(metrics), params: clean(params), notes,
  };
}

function saveResult(result, outputDir) {
  const out = outputDir || DEFAULT_RESULTS_DIR;
  fs.mkdirSync(out, { recursive: true });
  const stamp = new Date().toISOString().replace(/[-:]/g, '').replace('.', '_').replace('Z', '');
  const file = path.join(out, `${result.domain}_${result.test_name}_${stamp}${String(process.hrtime.bigint() % 1000n).padStart(3, '0')}.json`);
  fs.writeFileSync(file, JSON.stringify(result, null, 2));
  const csv = path.join(out, 'all_results.csv');
  const fresh = !fs.existsSync(csv);
  const q = (x) => (x === null || x === undefined ? '' : /[",\n]/.test(String(x)) ? `"${String(x).replace(/"/g, '""')}"` : String(x));
  const row = [result.timestamp, result.domain, result.test_name, result.mode, result.p50_ms, result.p95_ms, result.p99_ms,
    result.throughput, result.throughput_unit, result.status, result.checks.filter((c) => c.passed).length, result.checks.length,
    path.basename(file)];
  fs.appendFileSync(csv, (fresh ? CSV_COLUMNS.join(',') + '\n' : '') + row.map(q).join(',') + '\n');
  return file;
}

// ---------------------------------------------------------------- console
function formatTable(headers, rows) {
  rows = rows.map((r) => r.map((c) => (c === null || c === undefined ? '-' : String(c))));
  const w = headers.map((h, i) => Math.max(h.length, ...rows.map((r) => r[i].length)));
  const sep = '+-' + w.map((n) => '-'.repeat(n)).join('-+-') + '-+';
  const line = (r) => '| ' + r.map((c, i) => c.padEnd(w[i])).join(' | ') + ' |';
  return [sep, line(headers), sep, ...rows.map(line), sep].join('\n');
}
const fmt = (v) => (v === null || v === undefined ? '-' : typeof v === 'number' && !Number.isInteger(v) ? v.toLocaleString('en-US', { maximumFractionDigits: 2, minimumFractionDigits: 2 }) : String(v));

function printSummary(r) {
  const badge = { pass: 'PASS', fail: 'FAIL', error: 'ERROR' }[r.status] || r.status;
  const title = ` ${r.domain} / ${r.test_name}  [${r.mode}]  -> ${badge} `;
  const bar = '='.repeat(Math.max(title.length, 60));
  console.log(`\n${bar}\n${title}\n${bar}`);
  const l = r.latency || {};
  if (l.count) {
    console.log(formatTable(['samples', 'min', 'mean', 'p50', 'p95', 'p99', 'max'],
      [[l.count, fmt(l.min), fmt(l.mean), fmt(l.p50), fmt(l.p95), fmt(l.p99), fmt(l.max)]]));
    console.log('(latency in ms)');
  }
  if (r.throughput !== null && r.throughput !== undefined) console.log(`Throughput: ${fmt(r.throughput)} ${r.throughput_unit}`);
  if (r.checks.length) {
    console.log(formatTable(['check', 'value', 'threshold', 'result'],
      r.checks.map((c) => [c.name, `${fmt(c.value)} ${c.unit}`.trim(), `${c.op} ${c.threshold} ${c.unit}`.trim(), c.passed ? 'PASS' : 'FAIL'])));
  }
  const flat = Object.entries(r.metrics).filter(([, v]) => v === null || typeof v !== 'object');
  if (flat.length) console.log(formatTable(['metric', 'value'], flat.map(([k, v]) => [k, fmt(v)])));
  for (const [k, v] of Object.entries(r.metrics)) {
    if (v && typeof v === 'object' && !Array.isArray(v) && Object.values(v).every((x) => x === null || typeof x !== 'object')) {
      console.log(`${k}: ` + Object.entries(v).map(([a, b]) => `${a}=${fmt(b)}`).join(', '));
    }
  }
  for (const n of r.notes || []) console.log(`note: ${n}`);
}

function report(result, outputDir, quiet = false) {
  if (!quiet) printSummary(result);
  const file = saveResult(result, outputDir);
  console.log(`\nSaved: ${path.relative(process.cwd(), file) || file}`);
  return { ...result, _file: file };
}

const exitCode = (r) => (r.status === 'pass' ? 0 : 1);

// deterministic RNG for mock data (mulberry32) + gaussian helper
function rng(seed) {
  let a = seed >>> 0;
  const next = () => { a += 0x6d2b79f5; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  next.gauss = (mu, sd) => { const u = 1 - next(), v = next(); return mu + sd * Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };
  return next;
}

/** Try to load Playwright; returns null when it is not installed. */
function tryPlaywright() {
  if (process.env.BENCH_NO_PLAYWRIGHT) return null; // test hook: force the "Playwright not installed" fallback
  try { return require('playwright'); } catch { /* fall through */ }
  try { return require('@playwright/test'); } catch { return null; }
}

module.exports = {
  BENCH_ROOT, DEFAULT_RESULTS_DIR, loadEnv, parseArgs, httpProbe, percentile, latencyStats, check, makeResult,
  saveResult, formatTable, printSummary, report, exitCode, rng, tryPlaywright, fmt,
};
