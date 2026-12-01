import type { CatalogName } from '../../metrics/index.ts';
import { drawMarks } from './marks.ts';
import { createScaleUpdater, viewGeometry } from './scales.ts';
import { loadSpacetime } from './scene.ts';
import { parseScene, sceneToSettings, type SceneFile } from './scene-file.ts';
import { defaultSettings, SPACETIMES, type Background } from './settings.ts';
import type { DiskEdgeMark, ShadowEdge } from './shadow.ts';
import type { TraceRequest } from './shadow.worker.ts';
import { Viewer } from './viewer.ts';
import { createWorksheet, metricFromHash } from './worksheet.ts';

const $ = <T extends Element = HTMLElement>(id: string) => document.getElementById(id) as unknown as T;

const field = $('field');
const canvas = $<HTMLCanvasElement>('view');
const marks = $<SVGSVGElement>('marks');
const sweep = $('sweep');
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;

let fps = 0;
const viewer = new Viewer(canvas, defaultSettings(), { onFrame: f => (fps = f) });
viewer.animate = !reducedMotion;
const s = viewer.settings;

// --- Scene files -------------------------------------------------------------
// ?scene=<name> loads scenes/<name>.json, ?sceneJson=<json> an inline scene and
// ?debugFate=1 colours pixels by ray fate. Applied before the controls bind.

const sceneFiles = import.meta.glob('../../scenes/*.json', { eager: true, import: 'default' }) as Record<string, unknown>;
const query = new URLSearchParams(location.search);
let loadedScene: SceneFile | null = null;
try {
  const named = query.get('scene');
  const inline = query.get('sceneJson');
  const source = inline ? JSON.parse(inline) : named ? sceneFiles[`../../scenes/${named}.json`] : null;
  if (named && !inline && !source) throw new Error(`No scene named '${named}' in scenes/`);
  if (source) {
    loadedScene = parseScene(source);
    Object.assign(s, sceneToSettings(loadedScene, s));
    viewer.freezeTime(loadedScene.time);
  }
} catch (e) {
  console.error(e);
}
if (query.get('debugFate') === '1') s.debugFate = true;

const fmt = (v: number, digits = 2) => v.toFixed(digits);

// --- Chart list and generated parameters ----------------------------------

const worksheet = createWorksheet(viewer, field, canvas, () => {
  buildParams();
  updateTitle();
});

function buildCharts() {
  const list = $('charts');
  SPACETIMES.forEach((name, i) => {
    const { metric } = loadSpacetime(name);
    const li = document.createElement('li');
    li.innerHTML = `<label><input type="radio" name="chart" value="${name}"><span class="num">${i + 1}</span><span class="mark"></span><span class="name"></span></label>`;
    li.querySelector('.name')!.textContent = metric.name;
    const input = li.querySelector('input')!;
    input.checked = name === s.spacetime;
    input.addEventListener('change', () => selectChart(name));
    list.append(li);
  });

  const li = document.createElement('li');
  li.innerHTML = `<label><input type="radio" name="chart" value="custom"><span class="num">${SPACETIMES.length + 1}</span><span class="mark"></span><span class="name">Your own metric</span></label>`;
  const input = li.querySelector('input')!;
  input.checked = s.spacetime === 'custom';
  input.addEventListener('change', () => worksheet.open());
  li.querySelector('label')!.addEventListener('click', () => {
    if (input.checked && worksheet.isHidden) worksheet.open();
  });
  list.append(li);
}

async function selectChart(name: CatalogName) {
  worksheet.close();
  await viewer.setSpacetime(name);
  buildParams();
  updateTitle();
}

function buildParams() {
  const box = $('params');
  box.replaceChildren();
  const { metric } = viewer.spacetime;
  metric.params.forEach((p, i) => {
    const label = document.createElement('label');
    label.className = 'slider';
    label.innerHTML = `<span class="slider-label"><span></span><output></output></span><input type="range">`;
    label.querySelector('.slider-label span')!.textContent = p.label;
    const input = label.querySelector('input')!;
    const output = label.querySelector('output')!;
    Object.assign(input, { min: p.min, max: p.max, step: (p.max - p.min) / 400, value: viewer.params()[i] });
    graduate(input);
    output.textContent = fmt(viewer.params()[i]);
    input.addEventListener('input', () => {
      const v = parseFloat(input.value);
      viewer.setParam(i, v);
      output.textContent = fmt(v);
      updateTitle();
    });
    box.append(label);
  });
}

function updateTitle() {
  const { metric, name } = viewer.spacetime;
  $('plate-no').textContent = name === 'custom' ? 'Worksheet' : `Plate ${SPACETIMES.indexOf(name) + 1}`;
  $('chart-name').textContent = metric.name;
  $('chart-desc').textContent = metric.description;
  const params = viewer.params();
  $('chart-params').textContent = metric.params.map((p, i) => `${p.label} ${fmt(params[i])}`).join('   ·   ');
}

// --- Controls bound to settings -------------------------------------------

const ROUND_STEPS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 5, 10, 15, 20, 25, 50, 100, 250, 500, 1000, 2000, 5000];

function graduate(input: HTMLInputElement, unit?: number) {
  const min = parseFloat(input.min), max = parseFloat(input.max);
  const span = max - min;
  const step = unit ?? ROUND_STEPS.find(u => span / u <= 10) ?? span;
  const positions = new Set<number>([0, 1]);
  for (let v = Math.ceil(min / step - 1e-9) * step; v <= max + 1e-9; v += step) positions.add((v - min) / span);
  const tick = (f: number) => `linear-gradient(var(--scale), var(--scale)) calc((100% - 1px) * ${f.toFixed(4)}) 13px / 1px 5px no-repeat`;
  input.style.background = [...positions].map(tick).join(', ') + ', linear-gradient(var(--scale), var(--scale)) 0 50% / 100% 1px no-repeat';
}

function bindSlider(id: string, get: () => number, set: (v: number) => void, show: (v: number) => string, unit?: number) {
  const input = $<HTMLInputElement>(id);
  graduate(input, unit);
  const out = $(`${id}-out`);
  input.value = String(get());
  out.textContent = show(get());
  input.addEventListener('input', () => {
    set(parseFloat(input.value));
    out.textContent = show(get());
    viewer.touch();
  });
  return () => {
    if (document.activeElement !== input) input.value = String(get());
    out.textContent = show(get());
  };
}

const syncDistance = bindSlider('distance', () => s.camRadius, v => (s.camRadius = v), v => `${fmt(v, 1)} M`, 10);
bindSlider('fov', () => s.fovDegrees, v => (s.fovDegrees = v), v => `${v.toFixed(0)}°`, 15);
bindSlider('disk-temp', () => s.diskTemp, v => (s.diskTemp = v), v => `${v.toFixed(0)} K`, 1000);
bindSlider('render-scale', () => s.renderScale, v => (s.renderScale = v), v => `${Math.round(v * 100)}%`, 0.25);

for (const radio of document.querySelectorAll<HTMLInputElement>('input[name="sky"]')) {
  radio.checked = radio.value === s.background;
  radio.addEventListener('change', () => (s.background = radio.value as Background));
}

const diskBox = $<HTMLInputElement>('disk');
diskBox.checked = s.disk;
diskBox.addEventListener('change', () => (s.disk = diskBox.checked));

const redshiftBox = $<HTMLInputElement>('redshift');
redshiftBox.checked = s.redshift;
redshiftBox.addEventListener('change', () => {
  s.redshift = redshiftBox.checked;
  $('gscale').hidden = !s.redshift;
});

const orbitBox = $<HTMLInputElement>('orbit');
orbitBox.addEventListener('change', () => (viewer.autoRotate = orbitBox.checked ? 0.08 : 0));

canvas.addEventListener('keydown', e => {
  const step = e.shiftKey ? 0.15 : 0.05;
  const moves: Record<string, () => void> = {
    ArrowLeft: () => (s.camYaw += step),
    ArrowRight: () => (s.camYaw -= step),
    ArrowUp: () => (s.camPitch = Math.min(1.45, s.camPitch + step)),
    ArrowDown: () => (s.camPitch = Math.max(-1.45, s.camPitch - step)),
    '+': () => (s.camRadius = Math.max(4, s.camRadius / 1.1)),
    '=': () => (s.camRadius = Math.max(4, s.camRadius / 1.1)),
    '-': () => (s.camRadius = Math.min(80, s.camRadius * 1.1)),
  };
  const move = moves[e.key];
  if (move) {
    e.preventDefault();
    move();
    viewer.touch();
  }
});

// --- Margin scales & CPU shadow/throat overlay ----------------------------

const updateScales = createScaleUpdater(field, $<SVGSVGElement>('az-scale'), $<SVGSVGElement>('el-scale'), s);

let traceKey = '';
let traced: { key: string; edge: ShadowEdge | null; diskEdge: DiskEdgeMark | null } | null = null;
let tracingId = 0;
let traceProgress = '';
let pendingKey = '';
const worker = new Worker(new URL('./shadow.worker.ts', import.meta.url), { type: 'module' });

worker.onmessage = (e: MessageEvent<{ id: number; type: 'progress' | 'done'; done?: number; total?: number; edge?: ShadowEdge | null; diskEdge?: DiskEdgeMark | null }>) => {
  const msg = e.data;
  if (msg.id !== tracingId) return;
  if (msg.type === 'progress') {
    traceProgress = `tracing ${msg.done}/${msg.total}`;
    return;
  }
  tracingId = 0;
  traceProgress = '';
  traced = { key: pendingKey, edge: msg.edge ?? null, diskEdge: msg.diskEdge ?? null };
  if (pendingKey === traceKey) {
    drawMarks(marks, viewGeometry(field, s), s, viewer.params(), traced.edge, traced.diskEdge);
    marks.classList.remove('stale');
  }
};

function currentTraceKey(): string {
  return [s.spacetime, s.spacetime === 'custom' ? s.customSource : '', s.disk, viewer.params().join(','), s.camYaw.toFixed(4), s.camPitch.toFixed(4), s.camRadius.toFixed(3), s.fovDegrees, field.clientWidth, field.clientHeight].join('|');
}

function maybeTrace() {
  const key = currentTraceKey();
  if (key !== traceKey) {
    traceKey = key;
    tracingId = 0;
    marks.classList.add('stale');
  }
  if (traced?.key === key || tracingId || viewer.idleFor() < 400 || viewer.autoRotate) return;

  const g = viewGeometry(field, s);
  tracingId = Math.floor(Math.random() * 1e9) + 1;
  pendingKey = key;
  const request: TraceRequest = {
    id: tracingId,
    source: viewer.spacetime.source,
    params: viewer.params(),
    camera: viewer.camera(),
    maxTan: g.tanV * Math.hypot(g.width / g.height, 1),
    disk: s.disk,
  };
  worker.postMessage(request);
}

// --- Readout ---------------------------------------------------------------

function updateReadout() {
  $('ro-frame').textContent = `${fps} fps · ${viewer.previewing ? 'preview' : 'full'}`;
  $('ro-image').textContent = `${canvas.width} × ${canvas.height}`;
  let shadow: string;
  if (!viewer.spacetime.js.horizon && viewer.spacetime.js.exits.length === 0) shadow = 'no horizon';
  else if (tracingId) shadow = traceProgress || 'tracing';
  else if (traced && traced.key === traceKey) shadow = traced.edge ? `${traced.edge.meanRadiusDeg.toFixed(2)}° mean` : 'not in view';
  else shadow = 'waiting';
  $('ro-shadow').textContent = shadow;
  sweep.hidden = !(viewer.previewing || tracingId);
}

// --- Start -----------------------------------------------------------------

async function start() {
  if (!(await viewer.init())) {
    $('notice').hidden = false;
    return;
  }
  buildCharts();
  buildParams();
  updateTitle();
  const shared = metricFromHash();
  if (shared) worksheet.open(shared);
  viewer.start();
  const tick = () => {
    updateScales();
    syncDistance();
    maybeTrace();
    updateReadout();
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

start().catch(e => {
  $('notice').hidden = false;
  $('notice').querySelector('p')!.textContent = e instanceof Error ? e.message : String(e);
});

// Development only: console handle, scene export, and capture hook for validation/capture-web.ts.
if (import.meta.env.DEV) {
  const exportButton = document.createElement('button');
  exportButton.type = 'button';
  exportButton.className = 'dev-export';
  exportButton.textContent = 'Export scene (dev)';
  exportButton.addEventListener('click', () => {
    const scene = viewer.currentScene(`${viewer.spacetime.name}-export`);
    const link = document.createElement('a');
    link.href = URL.createObjectURL(new Blob([JSON.stringify(scene, null, 2) + '\n'], { type: 'application/json' }));
    link.download = `${scene.name}.json`;
    link.click();
    URL.revokeObjectURL(link.href);
  });
  document.querySelector('.readout')?.append(exportButton);

  const base64 = (bytes: Uint8Array) => {
    let out = '';
    for (let i = 0; i < bytes.length; i += 0x8000) out += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
    return btoa(out);
  };
  const raymarcherCapture = async (raw: unknown) => {
    const scene = parseScene(raw);
    viewer.stop();
    const { rgba, gpuMs } = await viewer.capture(scene);
    const n = scene.resolution[0] * scene.resolution[1];
    const rgb = new Float32Array(n * 3);
    const fate = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      rgb[3 * i] = rgba[4 * i];
      rgb[3 * i + 1] = rgba[4 * i + 1];
      rgb[3 * i + 2] = rgba[4 * i + 2];
      fate[i] = rgba[4 * i + 3];
    }
    const adapter = await navigator.gpu.requestAdapter();
    return {
      width: scene.resolution[0],
      height: scene.resolution[1],
      gpuMs,
      adapter: adapter ? { vendor: adapter.info.vendor, architecture: adapter.info.architecture, description: adapter.info.description } : null,
      userAgent: navigator.userAgent,
      hdr: base64(new Uint8Array(rgb.buffer)),
      fate: base64(fate),
    };
  };
  const raymarcherTime = async (raw: unknown, frames = 10) => {
    const scene = parseScene(raw);
    viewer.stop();
    return viewer.timeScene(scene, frames);
  };
  Object.assign(window, { viewer, raymarcherCapture, raymarcherTime });
}
