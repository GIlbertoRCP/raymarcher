// Metric worksheet drawer: compiles user-written .st metrics as they type
// and encodes them in #metric=<base64url> for link sharing.

import { MetricSyntaxError } from '../../compiler/src/index.ts';
import { catalog, type CatalogName } from '../../metrics/index.ts';
import { ShaderCompileError } from './renderer.ts';
import { loadSpacetime } from './scene.ts';
import { SPACETIMES } from './settings.ts';
import type { Viewer } from './viewer.ts';

function toBase64Url(text: string): string {
  const bytes = new TextEncoder().encode(text);
  let bin = '';
  for (const b of bytes) bin += String.fromCharCode(b);
  return btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}

function fromBase64Url(text: string): string {
  const bin = atob(text.replace(/-/g, '+').replace(/_/g, '/'));
  return new TextDecoder().decode(Uint8Array.from(bin, c => c.charCodeAt(0)));
}

export function metricFromHash(): string | null {
  const match = /(?:^#|&)metric=([A-Za-z0-9_-]+)/.exec(location.hash);
  if (!match) return null;
  try {
    return fromBase64Url(match[1]);
  } catch {
    return null;
  }
}

export interface WorksheetController {
  open(source?: string): void;
  close(): void;
  readonly isHidden: boolean;
}

export function createWorksheet(
  viewer: Viewer,
  field: HTMLElement,
  canvas: HTMLCanvasElement,
  onCompiled: () => void,
): WorksheetController {
  const $ = <T extends Element = HTMLElement>(id: string) => document.getElementById(id) as unknown as T;
  const worksheet = $('worksheet');
  const wsSource = $<HTMLTextAreaElement>('ws-source');
  const wsGutter = $('ws-gutter');
  const wsStatus = $('ws-status');
  const wsTemplate = $<HTMLSelectElement>('ws-template');
  let wsTimer = 0;
  let errorLine = 0;

  const STARTER = `${catalog.schwarzschild}`;

  function drawGutter() {
    const lines = wsSource.value.split('\n').length;
    wsGutter.replaceChildren(
      ...Array.from({ length: lines }, (_, i) => {
        const span = document.createElement('span');
        span.textContent = String(i + 1);
        if (i + 1 === errorLine) span.className = 'error';
        return span;
      }),
    );
    wsGutter.scrollTop = wsSource.scrollTop;
  }

  function setStatus(text: string, kind: 'ok' | 'error' | 'busy') {
    wsStatus.textContent = text;
    wsStatus.dataset.kind = kind;
  }

  async function applyWorksheet() {
    const source = wsSource.value;
    setStatus('Compiling…', 'busy');
    try {
      await viewer.useSource(source);
      errorLine = 0;
      const { metric } = viewer.spacetime;
      const nodes = metric.graph.topologicalOrder([...metric.g, ...metric.dg.flat()]).length;
      setStatus(`Compiled “${metric.name}”: ${metric.params.length} parameter${metric.params.length === 1 ? '' : 's'}, ${nodes} expression nodes for g and its derivatives.`, 'ok');
      history.replaceState(null, '', `#metric=${toBase64Url(source)}`);
      onCompiled();
    } catch (e) {
      if (e instanceof MetricSyntaxError) {
        errorLine = e.line;
        setStatus(`Line ${e.line}, column ${e.column}: ${e.message.replace(/^\d+:\d+: /, '')}`, 'error');
      } else if (e instanceof ShaderCompileError) {
        errorLine = 0;
        setStatus(`The GPU rejected the generated shader: ${e.message}`, 'error');
      } else {
        errorLine = 0;
        setStatus(e instanceof Error ? e.message : String(e), 'error');
      }
    }
    drawGutter();
  }

  function open(source?: string) {
    if (source !== undefined) wsSource.value = source;
    else if (!wsSource.value) wsSource.value = viewer.settings.customSource ?? STARTER;
    worksheet.hidden = false;
    field.classList.add('editing');
    drawGutter();
    applyWorksheet();
    const radio = document.querySelector<HTMLInputElement>('input[name="chart"][value="custom"]');
    if (radio) radio.checked = true;
  }

  function close() {
    worksheet.hidden = true;
    field.classList.remove('editing');
  }

  wsTemplate.append(...SPACETIMES.map(name => new Option(loadSpacetime(name).metric.name, name)));
  wsTemplate.value = 'schwarzschild';
  wsTemplate.addEventListener('change', () => {
    wsSource.value = catalog[wsTemplate.value as CatalogName];
    drawGutter();
    applyWorksheet();
  });

  wsSource.addEventListener('input', () => {
    drawGutter();
    clearTimeout(wsTimer);
    wsTimer = window.setTimeout(applyWorksheet, 450);
  });
  wsSource.addEventListener('scroll', () => (wsGutter.scrollTop = wsSource.scrollTop));
  wsSource.addEventListener('keydown', e => {
    if (e.key === 'Tab' && !e.shiftKey) {
      e.preventDefault();
      wsSource.setRangeText('  ', wsSource.selectionStart, wsSource.selectionEnd, 'end');
      wsSource.dispatchEvent(new Event('input'));
    }
  });
  $('ws-close').addEventListener('click', () => {
    close();
    canvas.focus();
  });
  $('ws-link').addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(location.href);
      setStatus('Link copied: it opens this worksheet with your metric.', 'ok');
    } catch {
      setStatus(`Copy this link: ${location.href}`, 'ok');
    }
  });

  return {
    open,
    close,
    get isHidden() {
      return worksheet.hidden;
    },
  };
}
