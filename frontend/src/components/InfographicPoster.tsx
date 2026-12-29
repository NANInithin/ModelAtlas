import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Download, FileCode, Loader2, Maximize2, Scan } from 'lucide-react';
import type { InfographicPosterProps } from './contracts';
import type { ArchitectureSpec } from '../types';
import { buildPosterSvg, inlinePosterMarkup } from '../lib/posterSvg';
import { FullScreenButton } from './ui';

/** "Qwen/Qwen3-30B-A3B" -> "qwen3-30b-a3b". */
function fileBase(spec: ArchitectureSpec): string {
  const raw = spec.source.model_id ?? spec.model_name;
  const tail = raw.split('/').filter(Boolean).pop() ?? raw;
  const slug = tail
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '');
  return slug || 'model';
}

function triggerDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 5000);
}

export function InfographicPoster({ spec, fullscreen, onFullscreen }: InfographicPosterProps) {
  const poster = useMemo(() => buildPosterSvg(spec), [spec]);
  const markup = useMemo(() => inlinePosterMarkup(poster.svg), [poster.svg]);

  const [fitWidth, setFitWidth] = useState(true);
  const [busy, setBusy] = useState<'png' | 'svg' | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [available, setAvailable] = useState(0);
  const scrollRef = useRef<HTMLDivElement>(null);
  const posterRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const element = scrollRef.current;
    if (!element) return;
    const measure = () => setAvailable(element.clientWidth - 48);
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  const scale = fitWidth && available > 0 ? available / poster.width : 1;
  const displayWidth = Math.max(240, Math.round(poster.width * scale));
  const displayHeight = Math.round(poster.height * scale);

  useEffect(() => {
    const svg = posterRef.current?.querySelector('svg');
    if (!svg) return;
    svg.setAttribute('width', String(displayWidth));
    svg.setAttribute('height', String(displayHeight));
    svg.style.display = 'block';
    svg.style.maxWidth = 'none';
  }, [displayWidth, displayHeight, markup]);

  const handleDownloadSvg = useCallback(() => {
    setError(null);
    setBusy('svg');
    try {
      const blob = new Blob([poster.svg], { type: 'image/svg+xml;charset=utf-8' });
      triggerDownload(blob, fileBase(spec) + '-architecture.svg');
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(null);
    }
  }, [poster.svg, spec]);

  const handleDownloadPng = useCallback(async () => {
    setError(null);
    setBusy('png');
    let url: string | null = null;
    try {
      const blob = new Blob([poster.svg], { type: 'image/svg+xml;charset=utf-8' });
      const blobUrl = URL.createObjectURL(blob);
      url = blobUrl;
      const image = new Image();
      await new Promise<void>((resolve, reject) => {
        image.onload = () => resolve();
        image.onerror = () => reject(new Error('The poster SVG could not be rasterised.'));
        image.src = blobUrl;
      });
      const scaleFactor = 2;
      const canvas = document.createElement('canvas');
      canvas.width = Math.round(poster.width * scaleFactor);
      canvas.height = Math.round(poster.height * scaleFactor);
      const context = canvas.getContext('2d');
      if (!context) throw new Error('This browser did not provide a 2D canvas context.');
      context.drawImage(image, 0, 0, canvas.width, canvas.height);
      const png = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, 'image/png'));
      if (!png) throw new Error('The PNG could not be encoded.');
      triggerDownload(png, fileBase(spec) + '-architecture.png');
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      if (url) URL.revokeObjectURL(url);
      setBusy(null);
    }
  }, [poster.height, poster.svg, poster.width, spec]);

  return (
    <div className="flex h-full min-h-0 flex-col">
      <div className="flex flex-wrap items-center gap-2 border-b border-atlas-line bg-atlas-panel/60 px-4 py-2">
        <span className="text-[11px] font-semibold uppercase tracking-[0.12em] text-zinc-500">Poster</span>
        <span className="font-mono text-[11px] text-zinc-600">
          {poster.width} x {poster.height}
        </span>
        {error ? <span className="text-[11px] text-rose-300">{error}</span> : null}

        <div className="ml-auto flex flex-wrap items-center gap-2">
          <div className="flex items-center rounded-lg border border-atlas-line bg-atlas-bg p-0.5" role="group" aria-label="Zoom">
            <button
              type="button"
              onClick={() => setFitWidth(true)}
              aria-pressed={fitWidth}
              className={
                'inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-medium transition ' +
                (fitWidth ? 'bg-zinc-800 text-zinc-100' : 'text-zinc-500 hover:text-zinc-300')
              }
            >
              <Scan className="h-3.5 w-3.5" />
              Fit width
            </button>
            <button
              type="button"
              onClick={() => setFitWidth(false)}
              aria-pressed={!fitWidth}
              className={
                'inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-medium transition ' +
                (fitWidth ? 'text-zinc-500 hover:text-zinc-300' : 'bg-zinc-800 text-zinc-100')
              }
            >
              <Maximize2 className="h-3.5 w-3.5" />
              100%
            </button>
          </div>

          <button
            type="button"
            onClick={handleDownloadSvg}
            disabled={busy !== null}
            className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-atlas-line bg-atlas-bg px-3 text-xs font-medium text-zinc-300 transition hover:border-zinc-600 hover:text-zinc-100 disabled:opacity-50"
          >
            {busy === 'svg' ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <FileCode className="h-3.5 w-3.5" />}
            Download SVG
          </button>

          <button
            type="button"
            onClick={() => void handleDownloadPng()}
            disabled={busy !== null}
            className="inline-flex h-8 items-center gap-1.5 rounded-lg bg-cyan-400/15 px-3 text-xs font-medium text-cyan-200 ring-1 ring-inset ring-cyan-400/30 transition hover:bg-cyan-400/25 disabled:opacity-50"
          >
            {busy === 'png' ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Download className="h-3.5 w-3.5" />}
            Download PNG (2x)
          </button>

          {onFullscreen && !fullscreen ? <FullScreenButton onClick={onFullscreen} size="md" /> : null}
        </div>
      </div>

      <div ref={scrollRef} data-poster-scroll="true" className="min-h-0 flex-1 overflow-auto bg-atlas-bg">
        <div className="mx-auto px-6 py-6" style={{ width: displayWidth + 48 }}>
          <div
            ref={posterRef}
            data-poster="true"
            className="overflow-hidden rounded-xl border border-atlas-line shadow-2xl shadow-black/40"
            dangerouslySetInnerHTML={{ __html: markup }}
          />
        </div>
      </div>
    </div>
  );
}
