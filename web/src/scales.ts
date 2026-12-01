// Margin scales: azimuth and elevation of the view, measured at every pixel.

import { orbitCamera, type Vec3 } from './camera.ts';
import type { Settings } from './settings.ts';
import { verticalTan } from './uniforms.ts';

const SVG = 'http://www.w3.org/2000/svg';
const DEG = 180 / Math.PI;
const NICE_STEPS = [1, 2, 5, 10, 15, 30, 45, 90];

export function svgEl<K extends keyof SVGElementTagNameMap>(tag: K, attrs: Record<string, string | number>, text?: string) {
  const el = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
  if (text !== undefined) el.textContent = text;
  return el;
}

export interface ViewGeometry {
  width: number;
  height: number;
  tanV: number;
  forward: Vec3;
  right: Vec3;
  up: Vec3;
}

export function viewGeometry(field: HTMLElement, s: Settings): ViewGeometry {
  const cam = orbitCamera(1, s.camYaw, s.camPitch);
  return {
    width: field.clientWidth,
    height: field.clientHeight,
    tanV: verticalTan(s.fovDegrees, field.clientWidth / Math.max(1, field.clientHeight)),
    forward: cam.dir,
    right: cam.right,
    up: cam.up,
  };
}

function direction(g: ViewGeometry, x: number, y: number): Vec3 {
  const d = [0, 1, 2].map(i => g.forward[i] + x * g.right[i] + y * g.up[i]) as Vec3;
  const len = Math.hypot(...d);
  return [d[0] / len, d[1] / len, d[2] / len];
}

/** Draws ticks where `angleAt(pixel)` crosses round values. */
function drawScale(el: SVGSVGElement, length: number, angleAt: (px: number) => number, horizontal: boolean, axisName: string) {
  el.replaceChildren();
  if (length < 20) return;
  const samples: number[] = [];
  for (let px = 0; px <= length; px++) samples.push(angleAt(px));
  // Unwrap so the angle is continuous across the 0/360 seam.
  for (let i = 1; i < samples.length; i++) {
    while (samples[i] - samples[i - 1] > 180) samples[i] -= 360;
    while (samples[i] - samples[i - 1] < -180) samples[i] += 360;
  }
  const degPerPx = Math.abs(samples[samples.length - 1] - samples[0]) / length;
  // Labelled ticks at least ~80px apart, minor ticks at least 6px apart.
  const major = NICE_STEPS.find(step => step / degPerPx >= 80) ?? 90;
  const minor = major / 5 / degPerPx >= 6 ? major / 5 : major / 2;
  const lo = Math.min(...samples), hi = Math.max(...samples);
  const size = horizontal ? el.clientHeight : el.clientWidth;

  for (let k = Math.ceil(lo / minor); k * minor <= hi; k++) {
    const v = k * minor;
    let px = -1;
    for (let i = 1; i < samples.length; i++) {
      const a = samples[i - 1], b = samples[i];
      if ((a <= v && v <= b) || (b <= v && v <= a)) {
        px = i - 1 + (v - a) / (b - a || 1);
        break;
      }
    }
    if (px < 0) continue;
    const isMajor = Math.abs(v / major - Math.round(v / major)) < 1e-6;
    const tick = isMajor ? 9 : 4;
    const line = horizontal
      ? { x1: px, x2: px, y1: size - tick, y2: size }
      : { y1: px, y2: px, x1: size - tick, x2: size };
    el.append(svgEl('line', line));
    if (isMajor) {
      const text = horizontal
        ? `${(((v % 360) + 360) % 360).toFixed(0)}°`
        : `${v > 0 ? '+' : ''}${v.toFixed(0)}°`;
      const attrs = horizontal
        ? { x: px, y: size - 13, 'text-anchor': 'middle' }
        : { x: size - 12, y: px + 3.5, 'text-anchor': 'end' };
      el.append(svgEl('text', attrs, text));
    }
  }
  const nameAttrs = horizontal ? { x: 0, y: 11 } : { x: 4, y: -8 };
  el.append(svgEl('text', { ...nameAttrs, class: 'axis-name' }, axisName));
}

export function createScaleUpdater(field: HTMLElement, azEl: SVGSVGElement, elEl: SVGSVGElement, s: Settings) {
  let scaleKey = '';
  return () => {
    const g = viewGeometry(field, s);
    const key = [g.width, g.height, g.tanV, s.camYaw, s.camPitch].join();
    if (key === scaleKey) return;
    scaleKey = key;
    field.style.setProperty('--field-width', `${g.width}px`);
    const half = g.height / 2;
    const azimuth = (px: number) => {
      const d = direction(g, ((px - g.width / 2) / half) * g.tanV, 0);
      return Math.atan2(d[0], d[1]) * DEG;
    };
    const elevation = (px: number) => {
      const d = direction(g, 0, ((half - px) / half) * g.tanV);
      return Math.asin(d[2]) * DEG;
    };
    drawScale(azEl, g.width, azimuth, true, 'Azimuth');
    drawScale(elEl, g.height, elevation, false, 'Elev');
  };
}
