import { useLayoutEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import type { TipData } from './types';

export type TipState = {
  tip: TipData;
  rect: DOMRect;
};

const MAX_WIDTH = 300;

/**
 * Hover card for the flow nodes and the layer map. It is rendered through a
 * portal into document.body so the flow viewport can never clip it, and it is
 * measured before it is placed so it always stays inside the window.
 */
export function TooltipLayer({ state }: { state: TipState | null }) {
  const cardRef = useRef<HTMLDivElement | null>(null);
  const [size, setSize] = useState({ width: MAX_WIDTH, height: 56 });

  useLayoutEffect(() => {
    const element = cardRef.current;
    if (!element) return;
    const rect = element.getBoundingClientRect();
    setSize((current) =>
      Math.abs(current.width - rect.width) < 1 && Math.abs(current.height - rect.height) < 1
        ? current
        : { width: rect.width, height: rect.height },
    );
  }, [state]);

  if (!state) return null;
  const { tip, rect } = state;
  const viewportWidth = typeof window === 'undefined' ? 1024 : window.innerWidth;
  const viewportHeight = typeof window === 'undefined' ? 768 : window.innerHeight;

  let left = rect.right + 12;
  if (left + size.width > viewportWidth - 8) left = rect.left - size.width - 12;
  left = Math.max(8, Math.min(left, viewportWidth - size.width - 8));

  let top = rect.top;
  if (top + size.height > viewportHeight - 8) top = rect.top - size.height - 12;
  top = Math.max(8, Math.min(top, viewportHeight - size.height - 8));

  return createPortal(
    <div className="pointer-events-none fixed z-[60]" style={{ left, top }}>
      <div
        ref={cardRef}
        className="rounded-lg border border-atlas-line bg-atlas-raised/95 px-2.5 py-2 shadow-2xl shadow-black/60 backdrop-blur-sm"
        style={{ width: MAX_WIDTH }}
      >
        <div className="text-[11px] font-semibold leading-tight text-zinc-100">{tip.title}</div>
        {tip.subtitle ? (
          <div className="mt-0.5 text-[10px] leading-tight text-zinc-500">{tip.subtitle}</div>
        ) : null}
        {tip.shape ? (
          <div className="mt-1.5 break-words font-mono text-[11px] leading-tight text-cyan-200">
            {tip.shape}
          </div>
        ) : null}
        {tip.notes && tip.notes.length ? (
          <ul className="mt-1 space-y-0.5 text-[10px] leading-snug text-zinc-400">
            {tip.notes.map((note, index) => (
              <li key={index}>{note}</li>
            ))}
          </ul>
        ) : null}
      </div>
    </div>,
    document.body,
  );
}
