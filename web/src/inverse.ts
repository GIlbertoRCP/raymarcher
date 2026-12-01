import type { InverseStepResult } from '../../compiler/src/inverse.ts';
import type { InverseWorkerMessage, InverseWorkerRequest } from './inverse.worker.ts';

const DEG = Math.PI / 180;
const SVG = 'http://www.w3.org/2000/svg';
const $ = <T extends Element = HTMLElement>(id: string) => document.getElementById(id) as unknown as T;

const trueAInput = $<HTMLInputElement>('true-a');
const trueIInput = $<HTMLInputElement>('true-i');
const startAInput = $<HTMLInputElement>('start-a');
const startIInput = $<HTMLInputElement>('start-i');
const btnRun = $<HTMLButtonElement>('btn-run');
const btnStep = $<HTMLButtonElement>('btn-step');
const btnStop = $<HTMLButtonElement>('btn-stop');
const btnReset = $<HTMLButtonElement>('btn-reset');
const statusNote = $('status-note');
const ledgerBody = $('ledger-body');

const cvTarget = $<HTMLCanvasElement>('cv-target');
const cvCurrent = $<HTMLCanvasElement>('cv-current');
const cvResidual = $<HTMLCanvasElement>('cv-residual');
const plotLoss = $<SVGSVGElement>('plot-loss');
const plotTraj = $<SVGSVGElement>('plot-traj');

const worker = new Worker(new URL('./inverse.worker.ts', import.meta.url), { type: 'module' });

let reqId = 0;
let running = false;
let gridN = 24;
let targetImg: Float64Array | null = null;
let targetPeak = 1;
let history: InverseStepResult[] = [];

function getParams() {
  return {
    trueA: parseFloat(trueAInput.value),
    trueIncDeg: parseFloat(trueIInput.value),
    startA: parseFloat(startAInput.value),
    startIncDeg: parseFloat(startIInput.value),
  };
}

function syncOutputs() {
  const p = getParams();
  $('true-a-out').textContent = p.trueA.toFixed(2);
  $('true-i-out').textContent = `${p.trueIncDeg.toFixed(0)}°`;
  $('start-a-out').textContent = p.startA.toFixed(2);
  $('start-i-out').textContent = `${p.startIncDeg.toFixed(0)}°`;
  $('cap-target').textContent = `a* = ${p.trueA.toFixed(2)}, i* = ${p.trueIncDeg.toFixed(0)}°`;
}

/** Blackbody-inspired perceptual colormap for intensity images. */
function heatColor(t: number): [number, number, number] {
  const x = Math.max(0, Math.min(1, t));
  const r = Math.min(1, Math.pow(x, 0.55) * 1.15);
  const g = Math.max(0, Math.min(1, (x - 0.18) * 1.35));
  const b = Math.max(0, Math.min(1, (x - 0.58) * 2.4));
  return [Math.round(r * 255), Math.round(g * 255), Math.round(b * 255)];
}

/** Diverging red-blue colormap for signed residuals. */
function residualColor(v: number): [number, number, number] {
  const mag = Math.min(1, Math.abs(v));
  const s = Math.pow(mag, 0.65);
  if (v >= 0) return [Math.round(235 * s), Math.round(78 * s), Math.round(62 * s)];
  return [Math.round(70 * s), Math.round(145 * s), Math.round(230 * s)];
}

function drawField(canvas: HTMLCanvasElement, data: Float64Array, n: number, mode: 'heat' | 'residual', peak: number) {
  const off = document.createElement('canvas');
  off.width = n;
  off.height = n;
  const octx = off.getContext('2d')!;
  const img = octx.createImageData(n, n);
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n; i++) {
      // Flip Y so +Y is up on screen.
      const src = (n - 1 - j) * n + i;
      const dst = 4 * (j * n + i);
      const val = data[src] / Math.max(peak, 1e-30);
      const [r, g, b] = mode === 'heat' ? heatColor(val) : residualColor(val * 3);
      img.data[dst] = r;
      img.data[dst + 1] = g;
      img.data[dst + 2] = b;
      img.data[dst + 3] = 255;
    }
  }
  octx.putImageData(img, 0, 0);
  const ctx = canvas.getContext('2d')!;
  ctx.imageSmoothingEnabled = true;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(off, 0, 0, canvas.width, canvas.height);
}

function svgEl<K extends keyof SVGElementTagNameMap>(tag: K, attrs: Record<string, string | number>, text?: string) {
  const el = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
  if (text !== undefined) el.textContent = text;
  return el;
}

function drawLossPlot() {
  plotLoss.replaceChildren();
  const W = 460, H = 240;
  const pad = { l: 48, r: 16, t: 16, b: 30 };
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;

  const logs = history.map(h => Math.log10(Math.max(h.loss, 1e-13)));
  const maxIter = Math.max(12, history.length - 1);
  const yMax = Math.ceil(Math.max(0, ...logs));
  const yMin = Math.floor(Math.min(-8, ...logs));

  const tx = (it: number) => pad.l + (it / maxIter) * pw;
  const ty = (lv: number) => pad.t + ((yMax - lv) / Math.max(yMax - yMin, 1)) * ph;

  // Grid lines
  for (let lv = yMin; lv <= yMax; lv += 2) {
    const y = ty(lv);
    plotLoss.append(svgEl('line', { x1: pad.l, x2: W - pad.r, y1: y, y2: y, stroke: '#1c293d', 'stroke-width': 1 }));
    plotLoss.append(svgEl('text', { x: pad.l - 6, y: y + 4, 'text-anchor': 'end', fill: '#93a1b6', 'font-size': 11 }, `1e${lv}`));
  }
  plotLoss.append(svgEl('rect', { x: pad.l, y: pad.t, width: pw, height: ph, fill: 'none', stroke: '#34465f' }));
  plotLoss.append(svgEl('text', { x: pad.l + pw / 2, y: H - 6, 'text-anchor': 'middle', fill: '#93a1b6', 'font-size': 11 }, 'Iteration'));

  if (history.length > 0) {
    const d = history.map((h, idx) => `${idx === 0 ? 'M' : 'L'}${tx(h.iteration).toFixed(1)} ${ty(logs[idx]).toFixed(1)}`).join(' ');
    plotLoss.append(svgEl('path', { d, fill: 'none', stroke: '#e4503f', 'stroke-width': 2 }));
    history.forEach((h, idx) => {
      plotLoss.append(svgEl('circle', { cx: tx(h.iteration), cy: ty(logs[idx]), r: 3, fill: '#ff7a68' }));
    });
  }
}

function drawTrajPlot() {
  plotTraj.replaceChildren();
  const W = 460, H = 240;
  const pad = { l: 48, r: 16, t: 16, b: 30 };
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;

  const p = getParams();
  const tx = (a: number) => pad.l + a * pw; // a in [0, 1]
  const ty = (incDeg: number) => pad.t + ((90 - incDeg) / 75) * ph; // i in [15, 90]

  for (const a of [0.2, 0.4, 0.6, 0.8]) {
    const x = tx(a);
    plotTraj.append(svgEl('line', { x1: x, x2: x, y1: pad.t, y2: H - pad.b, stroke: '#1c293d' }));
    plotTraj.append(svgEl('text', { x, y: H - pad.b + 14, 'text-anchor': 'middle', fill: '#93a1b6', 'font-size': 11 }, a.toFixed(1)));
  }
  for (const deg of [30, 45, 60, 75]) {
    const y = ty(deg);
    plotTraj.append(svgEl('line', { x1: pad.l, x2: W - pad.r, y1: y, y2: y, stroke: '#1c293d' }));
    plotTraj.append(svgEl('text', { x: pad.l - 6, y: y + 4, 'text-anchor': 'end', fill: '#93a1b6', 'font-size': 11 }, `${deg}°`));
  }
  plotTraj.append(svgEl('rect', { x: pad.l, y: pad.t, width: pw, height: ph, fill: 'none', stroke: '#34465f' }));
  plotTraj.append(svgEl('text', { x: pad.l + pw / 2, y: H - 4, 'text-anchor': 'middle', fill: '#93a1b6', 'font-size': 11 }, 'Dimensionless spin a'));

  // True target star
  const sx = tx(p.trueA);
  const sy = ty(p.trueIncDeg);
  plotTraj.append(svgEl('circle', { cx: sx, cy: sy, r: 7, fill: 'none', stroke: '#e4503f', 'stroke-width': 1.5 }));
  plotTraj.append(svgEl('line', { x1: sx - 10, x2: sx + 10, y1: sy, y2: sy, stroke: '#e4503f', 'stroke-width': 1 }));
  plotTraj.append(svgEl('line', { x1: sx, x2: sx, y1: sy - 10, y2: sy + 10, stroke: '#e4503f', 'stroke-width': 1 }));

  if (history.length > 0) {
    const d = history.map((h, idx) => `${idx === 0 ? 'M' : 'L'}${tx(h.a).toFixed(1)} ${ty(h.inc / DEG).toFixed(1)}`).join(' ');
    plotTraj.append(svgEl('path', { d, fill: 'none', stroke: '#4f8ad0', 'stroke-width': 2 }));
    history.forEach((h, idx) => {
      const isLast = idx === history.length - 1;
      plotTraj.append(svgEl('circle', {
        cx: tx(h.a),
        cy: ty(h.inc / DEG),
        r: isLast ? 4 : 2.5,
        fill: isLast ? '#ff7a68' : '#4f8ad0',
      }));
    });
  }
}

function appendRow(step: InverseStepResult) {
  const p = getParams();
  const incDeg = step.inc / DEG;
  const tr = document.createElement('tr');
  if (step.loss < 1e-10) tr.className = 'converged';
  const cells = [
    String(step.iteration),
    step.a.toFixed(5),
    Math.abs(step.a - p.trueA).toExponential(2),
    `${incDeg.toFixed(3)}°`,
    `${Math.abs(incDeg - p.trueIncDeg).toFixed(3)}°`,
    step.loss.toExponential(2),
    step.gradA.toExponential(2),
    step.gradInc.toExponential(2),
    step.damping.toExponential(1),
    `${step.ms.toFixed(0)} ms`,
  ];
  for (const text of cells) {
    const td = document.createElement('td');
    td.textContent = text;
    tr.append(td);
  }
  ledgerBody.append(tr);
}

function updateCurrentView(step: InverseStepResult) {
  if (!targetImg) return;
  drawField(cvCurrent, step.image, gridN, 'heat', targetPeak);
  const diff = new Float64Array(targetImg.length);
  let maxAbs = 0;
  for (let i = 0; i < targetImg.length; i++) {
    diff[i] = step.image[i] - targetImg[i];
    maxAbs = Math.max(maxAbs, Math.abs(diff[i]));
  }
  drawField(cvResidual, diff, gridN, 'residual', targetPeak);
  $('cap-current').textContent = `â = ${step.a.toFixed(4)}, î = ${(step.inc / DEG).toFixed(2)}°`;
  $('cap-residual').textContent = `max ${(100 * maxAbs / Math.max(targetPeak, 1e-30)).toFixed(2)}% of peak`;
  drawLossPlot();
  drawTrajPlot();
}

function setRunning(state: boolean) {
  running = state;
  btnRun.disabled = state;
  btnStep.disabled = state;
  btnStop.disabled = !state;
}

function post(req: InverseWorkerRequest) {
  worker.postMessage(req);
}

function initProblem() {
  setRunning(false);
  reqId++;
  history = [];
  ledgerBody.replaceChildren();
  syncOutputs();
  const p = getParams();
  statusNote.textContent = 'Computing target observation and initial AD Jacobian…';
  post({
    type: 'init',
    id: reqId,
    trueA: p.trueA,
    trueInc: p.trueIncDeg * DEG,
    startA: p.startA,
    startInc: p.startIncDeg * DEG,
  });
}

worker.onmessage = (e: MessageEvent<InverseWorkerMessage>) => {
  const msg = e.data;
  if (msg.id !== reqId) return;

  if (msg.type === 'initialized') {
    gridN = msg.n;
    targetImg = msg.target;
    targetPeak = 0;
    for (let i = 0; i < targetImg.length; i++) targetPeak = Math.max(targetPeak, targetImg[i]);
    drawField(cvTarget, targetImg, gridN, 'heat', targetPeak);
    history = [msg.initial];
    ledgerBody.replaceChildren();
    appendRow(msg.initial);
    updateCurrentView(msg.initial);
    statusNote.textContent = `Ready · initial loss ${msg.initial.loss.toExponential(2)} (${msg.initial.ms.toFixed(0)} ms)`;
    return;
  }

  if (msg.type === 'step') {
    history.push(msg.result);
    appendRow(msg.result);
    updateCurrentView(msg.result);
    const p = getParams();
    statusNote.textContent = `Iter ${msg.result.iteration} · loss ${msg.result.loss.toExponential(2)} · |Δa| = ${Math.abs(msg.result.a - p.trueA).toExponential(2)} · |Δi| = ${Math.abs(msg.result.inc / DEG - p.trueIncDeg).toFixed(3)}°`;
    return;
  }

  if (msg.type === 'done') {
    setRunning(false);
    const last = history.at(-1);
    if (last && msg.reason === 'converged') {
      const p = getParams();
      statusNote.textContent = `Converged in ${last.iteration} iterations · â = ${last.a.toFixed(5)} (err ${Math.abs(last.a - p.trueA).toExponential(1)}), î = ${(last.inc / DEG).toFixed(3)}°`;
    } else if (msg.reason === 'stopped') {
      statusNote.textContent = 'Stopped.';
    }
  }
};

btnRun.addEventListener('click', () => {
  if (running) return;
  setRunning(true);
  statusNote.textContent = 'Running Levenberg–Marquardt with exact forward-mode AD gradients…';
  post({ type: 'run', id: reqId, maxIterations: 20 });
});

btnStep.addEventListener('click', () => {
  if (running) return;
  post({ type: 'step', id: reqId });
});

btnStop.addEventListener('click', () => {
  post({ type: 'stop', id: reqId });
});

btnReset.addEventListener('click', () => initProblem());

for (const input of [trueAInput, trueIInput, startAInput, startIInput]) {
  input.addEventListener('input', syncOutputs);
  input.addEventListener('change', () => initProblem());
}

$('presets').addEventListener('click', (e) => {
  const btn = (e.target as HTMLElement).closest<HTMLButtonElement>('button[data-ta]');
  if (!btn) return;
  trueAInput.value = btn.dataset.ta!;
  trueIInput.value = btn.dataset.ti!;
  startAInput.value = btn.dataset.sa!;
  startIInput.value = btn.dataset.si!;
  initProblem();
});

initProblem();
