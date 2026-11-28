import { readFile, mkdir, unlink, writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { dirname, join, resolve, sep } from 'node:path';
import Ajv2020 from 'ajv/dist/2020.js';
import addFormats from 'ajv-formats';
import sharp from 'sharp';

if (process.env.APEX_SITE_DATA_PATH && process.env.APEX_ALLOW_TEST_FIXTURE !== '1') throw new Error('Test fixture override requires APEX_ALLOW_TEST_FIXTURE=1');
const source = process.env.APEX_SITE_DATA_PATH ? fileURLToPath(new URL(`../${process.env.APEX_SITE_DATA_PATH}`, import.meta.url)) : fileURLToPath(new URL('../../site-data/site.json', import.meta.url));
const publicDir = resolve(fileURLToPath(new URL('../public/', import.meta.url)));
const manifest = fileURLToPath(new URL('../.apex-generated-assets.json', import.meta.url));
const site = JSON.parse(await readFile(source, 'utf8'));
await mkdir(join(publicDir, 'og'), { recursive: true });
await mkdir(join(publicDir, 'telemetry'), { recursive: true });
await mkdir(join(publicDir, 'evaluation-reports'), { recursive: true });

let previous = [];
try { previous = JSON.parse(await readFile(manifest, 'utf8')); } catch { /* First build has no manifest. */ }
for (const relative of previous) {
  if (!/^((og\/[a-zA-Z0-9_-]+\.(svg|png))|(telemetry\/[a-zA-Z0-9_-]+\.json)|(evaluation-reports\/(qualifying|race)\.json))$/.test(relative)) throw new Error(`Unsafe generated asset path: ${relative}`);
  const path = resolve(publicDir, relative);
  if (!path.startsWith(`${publicDir}${sep}`)) throw new Error(`Generated asset escaped public/: ${relative}`);
  try { await unlink(path); } catch (error) { if (error.code !== 'ENOENT') throw error; }
}

const escape = (value) => String(value).replace(/[&<>"']/g, (character) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[character]);

function pathFromPoints(raw, boxX, boxY, boxW, boxH) {
  const points = (raw ?? []).filter((point) => Array.isArray(point) && point.length === 2 && point.every((value) => typeof value === 'number' && Number.isFinite(value)));
  if (new Set(points.map(([x, y]) => `${x},${y}`)).size < 3) return null;
  const xs = points.map(([x]) => x);
  const ys = points.map(([, y]) => y);
  const minX = Math.min(...xs);
  const minY = Math.min(...ys);
  const spanX = Math.max(...xs) - minX;
  const spanY = Math.max(...ys) - minY;
  if (spanX <= 0 || spanY <= 0) return null;
  const scale = Math.min(boxW / spanX, boxH / spanY);
  const dx = boxX + (boxW - spanX * scale) / 2;
  const dy = boxY + (boxH - spanY * scale) / 2;
  return `${points.map(([x, y], index) => `${index === 0 ? 'M' : 'L'}${(dx + (x - minX) * scale).toFixed(1)},${(dy + (y - minY) * scale).toFixed(1)}`).join(' ')} Z`;
}

const analysesByEvent = new Map(site.analyses.map((analysis) => [analysis.event_id, analysis]));
function outlineForEvent(event) {
  const earlier = site.events
    .filter((item) => item.circuit === event.circuit && (item.season < event.season || (item.season === event.season && item.round < event.round)))
    .sort((a, b) => b.season - a.season || b.round - a.round);
  for (const candidate of [event, ...earlier]) {
    const historical = candidate.id !== event.id;
    const analysis = analysesByEvent.get(candidate.id);
    if (!analysis || (historical && analysis.kind !== 'observed')) continue;
    const path = pathFromPoints(analysis.circuit_points, 760, 165, 360, 320);
    if (path) return path;
  }
  return null;
}

async function runPool(items, concurrency, worker) {
  let cursor = 0;
  const workers = Array.from({ length: Math.min(concurrency, items.length) }, async () => {
    while (cursor < items.length) {
      const current = cursor++;
      await worker(items[current]);
    }
  });
  await Promise.all(workers);
}

const generated = [];
const CONCURRENCY = 12;

await runPool(site.events, CONCURRENCY, async (event) => {
  const label = escape(event.name);
  const subline = escape(`${event.season} · ROUND ${String(event.round).padStart(2, '0')} / ${event.circuit}`);
  const titleSize = event.name.length > 26 ? 46 : event.name.length > 20 ? 54 : 64;
  const outlinePath = outlineForEvent(event);
  const circuitLayer = outlinePath
    ? `<path d="${outlinePath}" fill="none" stroke="#d9ff56" stroke-opacity="0.16" stroke-width="18" stroke-linejoin="round" stroke-linecap="round"/><path d="${outlinePath}" fill="none" stroke="#d9ff56" stroke-width="4.5" stroke-linejoin="round" stroke-linecap="round"/>`
    : '';
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="630" viewBox="0 0 1200 630"><rect width="1200" height="630" fill="#10120f"/><path d="M60 130H1140M60 520H1140" stroke="#3a3f36"/>${circuitLayer}<text x="60" y="82" fill="#d9ff56" font-family="Arial,sans-serif" font-size="30" font-weight="700" letter-spacing="5">APEX FORECAST</text><text x="60" y="290" fill="#f3f5ef" font-family="Arial,sans-serif" font-size="${titleSize}" font-weight="700">${label}</text><text x="60" y="365" fill="#aeb5a6" font-family="Arial,sans-serif" font-size="30">${subline}</text><text x="60" y="580" fill="#d9ff56" font-family="Arial,sans-serif" font-size="22" letter-spacing="3">QUALIFYING / RACE FORECAST</text></svg>`;
  await writeFile(join(publicDir, 'og', `${event.season}-${event.id}.png`), await sharp(Buffer.from(svg)).png().toBuffer());
  generated.push(`og/${event.season}-${event.id}.png`);
});

// Traces live beside site.json, one validated file per event; split them per driver for on-demand loading.
const ajv = new Ajv2020({ allErrors: true, strict: false });
addFormats(ajv);
const validateTelemetry = ajv.compile(JSON.parse(await readFile(fileURLToPath(new URL('../../schemas/telemetry.schema.json', import.meta.url)), 'utf8')));

const telemetryWrites = [];
for (const analysis of site.analyses) {
  let traces = new Map();
  try {
    const telemetry = JSON.parse(await readFile(join(dirname(source), 'telemetry', `${analysis.event_id}.json`), 'utf8'));
    if (!validateTelemetry(telemetry)) throw new Error(`Invalid telemetry for ${analysis.event_id}: ${ajv.errorsText(validateTelemetry.errors)}`);
    if (telemetry.event_id !== analysis.event_id) throw new Error(`Telemetry file names another event: ${analysis.event_id}`);
    traces = new Map(telemetry.traces.map((trace) => [trace.driver_id, trace.points]));
  } catch (error) {
    if (error.code !== 'ENOENT') throw error;
  }
  for (const driver of analysis.drivers) {
    const relative = `telemetry/${analysis.event_id}-${driver.driver_id}.json`;
    telemetryWrites.push({ relative, payload: JSON.stringify(traces.get(driver.driver_id) ?? []) });
    generated.push(relative);
  }
}
await runPool(telemetryWrites, CONCURRENCY, async ({ relative, payload }) => {
  await writeFile(join(publicDir, relative), payload);
});

if (site.evaluation.status === 'evaluated') {
  for (const target of new Set(site.evaluation.seasons.map((season) => season.target))) {
    const report = await readFile(fileURLToPath(new URL(`../../site-data/evaluation-reports/${target}.json`, import.meta.url)), 'utf8');
    JSON.parse(report);
    await writeFile(join(publicDir, 'evaluation-reports', `${target}.json`), report);
    generated.push(`evaluation-reports/${target}.json`);
  }
}
generated.sort();
await writeFile(manifest, JSON.stringify(generated, null, 2));
console.log(`Generated ${site.events.length} event previews and on-demand telemetry files`);
