// Measured marks overlay: draws the CPU-traced shadow or wormhole throat edge
// and lensed disk inner edge with right-angle leader notes.

import { svgEl, type ViewGeometry } from './scales.ts';
import type { Settings } from './settings.ts';
import type { DiskEdgeMark, ShadowEdge } from './shadow.ts';

const DEG = 180 / Math.PI;

export function predictedShadowDeg(s: Settings, params: number[]): number | null {
  if (s.spacetime === 'ellis-wormhole') {
    // Massless Ellis wormhole: b_c = a, areal radius R_areal = a (rho/a + a/(4 rho)).
    const rho = s.camRadius;
    if (rho <= 0.5) return null;
    return Math.asin(1 / (rho + 1 / (4 * rho))) * DEG;
  }
  // Static observer at areal radius R (the Kerr-Schild r) outside a charged,
  // non-rotating hole with f(r) = 1 - 2M/r + Q^2/r^2:
  //   sin(alpha) = b_c sqrt(f(R)) / R,  b_c = r_ph / sqrt(f(r_ph)),  r_ph = (3M + sqrt(9M^2 - 8Q^2)) / 2.
  let q: number;
  if (s.spacetime === 'schwarzschild') q = 0;
  else if (s.spacetime === 'reissner-nordstrom') q = params[1];
  else return null;
  const f = (r: number) => 1 - 2 / r + (q * q) / (r * r);
  const rPh = (3 + Math.sqrt(9 - 8 * q * q)) / 2;
  const R = s.camRadius;
  if (R <= rPh) return null;
  const bCrit = rPh / Math.sqrt(f(rPh));
  return Math.asin((bCrit * Math.sqrt(f(R))) / R) * DEG;
}

function leader(marks: SVGSVGElement, point: number[], slot: number, title: string, subs: [string, string], g: ViewGeometry) {
  const narrow = g.width < 520;
  const sub = narrow ? subs[1] : subs[0];
  const x = g.width - 16;
  const y = narrow ? g.height - 26 - slot * 40 : 36 + slot * 44;
  marks.append(svgEl('circle', { class: 'dot', cx: point[0], cy: point[1], r: 2.5 }));
  marks.append(svgEl('path', { class: 'leader', d: `M${point[0]} ${point[1]}V${y + 4}H${x}` }));
  marks.append(svgEl('text', { x, y, 'text-anchor': 'end' }, title));
  marks.append(svgEl('text', { x, y: y + 17, 'text-anchor': 'end', class: 'sub' }, sub));
}

export function drawMarks(
  marks: SVGSVGElement,
  g: ViewGeometry,
  s: Settings,
  params: number[],
  edge: ShadowEdge | null,
  diskEdge: DiskEdgeMark | null,
) {
  marks.replaceChildren();
  const half = g.height / 2;
  const toPx = (x: number, y: number) => [g.width / 2 + (x / g.tanV) * half, half - (y / g.tanV) * half];

  const [cx, cy] = toPx(0, 0);
  marks.append(svgEl('path', { class: 'centre', d: `M${cx - 6} ${cy}h12M${cx} ${cy - 6}v12` }));
  if (!edge) return;

  const pts = edge.points.map(p => toPx(p.x, p.y));
  marks.append(svgEl('path', { class: 'edge', d: `M${pts.map(p => p.join(' ')).join('L')}Z` }));
  const notes: { point: number[]; title: string; subs: [string, string] }[] = [];
  const anchor = pts.reduce((best, p) => (p[0] - p[1] > best[0] - best[1] ? p : best));
  const predicted = predictedShadowDeg(s, params);
  const isExit = edge.kind === 'exit';
  const formula = s.spacetime === 'schwarzschild' ? '√27 M' : isExit ? 'throat b = a' : 'the photon sphere';
  const shadowSub: [string, string] = predicted
    ? [`CPU trace · ${formula} predicts ${predicted.toFixed(2)}°`, `predicted ${predicted.toFixed(2)}°`]
    : s.spacetime === 'kerr'
      ? ['CPU trace · outline validated against Bardeen (1973) in tests', 'Bardeen (1973) outline, in tests']
      : [`CPU trace · ${edge.points.length} rays`, 'CPU trace'];
  const edgeTitle = isExit
    ? `Throat edge → ${edge.exitLabel ?? 'other side'}  ${edge.meanRadiusDeg.toFixed(2)}°`
    : `Shadow edge and photon ring  ${edge.meanRadiusDeg.toFixed(2)}°`;
  notes.push({ point: anchor, title: edgeTitle, subs: shadowSub });
  if (diskEdge) {
    notes.push({
      point: toPx(diskEdge.x, diskEdge.y),
      title: `Disk inner edge  r = ${diskEdge.radius.toFixed(2)} M`,
      subs: ['Innermost stable orbit, seen over the hole', 'Innermost stable orbit'],
    });
  }
  notes.sort((a, b) => a.point[0] - b.point[0]);
  notes.forEach((n, slot) => leader(marks, n.point, slot, n.title, n.subs, g));
}
