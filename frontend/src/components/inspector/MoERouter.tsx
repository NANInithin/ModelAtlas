import { useEffect, useRef, useState } from 'react';
import { motion } from 'framer-motion';
import type { RouterPlan } from './pipeline';
import { ACCENT_HEX, accentAlpha } from '../../lib/theme';
import { Caption } from './primitives';

/**
 * The router grid: N expert squares, the top-k light up one by one, the
 * shared expert always burns. Router weights are illustrative and seeded
 * by the layer index, so the picture is stable between renders.
 */
export function MoERouter({
  plan,
  active,
  maxHeight,
}: {
  plan: RouterPlan;
  /** True while the router step is the current one. */
  active: boolean;
  /** Vertical space the stage panel has, used to size the expert grid. */
  maxHeight: number;
}) {
  const litRef = useRef(0);
  const [litCount, setLitCount] = useState(0);

  useEffect(() => {
    if (!active) {
      litRef.current = 0;
      setLitCount(0);
      return;
    }
    litRef.current = 0;
    setLitCount(0);
    const timer = window.setInterval(() => {
      litRef.current = Math.min(plan.activeExperts, litRef.current + 1);
      setLitCount(litRef.current);
    }, 220);
    return () => window.clearInterval(timer);
  }, [active, plan]);

  const violet = ACCENT_HEX.moe;
  const emerald = ACCENT_HEX.dense;
  const big = plan.numExperts <= 16;
  // Wider than tall so the grid stays inside the stage panel, and the cell
  // size is derived from the row count so 384 experts still fit.
  const cols = big ? Math.min(plan.numExperts, 4) : Math.ceil(Math.sqrt(plan.numExperts * 2.8));
  const rows = Math.ceil(plan.numExperts / cols);
  // Grid chrome (header row, shared expert row, padding) takes ~70px; the
  // rest is split between the expert rows so the grid always fits.
  const budget = Math.max(60, maxHeight - 68);
  const cellSize = big ? 54 : Math.max(5, Math.min(22, Math.floor((budget - 16 - (rows - 1) * 2) / rows)));

  const rankOf = new Map<number, number>();
  plan.topK.forEach((index, rank) => rankOf.set(index, rank));

  const sample = plan.weights.slice(0, 32);
  const gridWidth = cols * cellSize + (cols - 1) * 2 + 16;

  return (
    <div className="flex flex-col gap-2">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1 self-center">
        <span className="text-[10px] uppercase tracking-[0.14em] text-zinc-500">Router logits</span>
        <div className="flex items-end gap-[2px]" style={{ height: 16 }}>
          {sample.map((weight, index) => {
            const hot = plan.topK.includes(index);
            return (
              <div
                key={index}
                className="w-[4px] rounded-sm"
                style={{
                  height: Math.max(2, Math.round(weight * 16)),
                  backgroundColor: hot ? violet : accentAlpha('moe', 0.35),
                }}
              />
            );
          })}
        </div>
        <span className="text-[11px] text-zinc-500">
          softmax over <span className="font-mono text-zinc-300">{plan.numExperts}</span> experts, keep top-
          <span className="font-mono text-zinc-300">{plan.activeExperts}</span>
        </span>
        <span
          className="ml-auto rounded px-1.5 py-0.5 font-mono text-[11px]"
          style={{ color: violet, backgroundColor: accentAlpha('moe', 0.12) }}
        >
          top-{plan.activeExperts} of {plan.numExperts}
        </span>
      </div>

      <div
        className="grid gap-px self-center rounded-lg border border-atlas-line bg-[#0a0a0c] p-2"
        style={{
          gridTemplateColumns: 'repeat(' + cols + ', ' + cellSize + 'px)',
          width: gridWidth,
        }}
      >
        {plan.weights.map((weight, index) => {
          const rank = rankOf.get(index);
          const lit = rank !== undefined && rank < litCount;
          const pending = rank !== undefined && rank >= litCount;
          return (
            <motion.div
              key={index}
              initial={false}
              animate={{
                opacity: lit ? 1 : pending ? 0.6 : 0.34,
                scale: lit ? 1 : 0.92,
              }}
              transition={{ duration: 0.3, ease: 'easeOut' }}
              className="flex aspect-square items-center justify-center rounded-[2px]"
              style={{
                backgroundColor: lit ? accentAlpha('moe', 0.75) : 'rgba(39,39,42,0.6)',
                boxShadow: lit ? '0 0 10px ' + accentAlpha('moe', 0.6) : 'none',
                fontSize: big ? 10 : 9,
                fontFamily: 'var(--font-mono)',
                color: lit ? '#0a0a0c' : '#52525b',
              }}
              title={
                'Expert ' + index + ' - weight ' + weight.toFixed(3) + (rank !== undefined ? ' (top-' + (rank + 1) + ')' : '')
              }
            >
              {big ? 'E' + index : ''}
            </motion.div>
          );
        })}
      </div>

      <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
        {plan.sharedExperts > 0 ? (
          <div
            className="flex items-center gap-2 rounded-lg border px-2.5 py-1"
            style={{ borderColor: accentAlpha('dense', 0.5), backgroundColor: accentAlpha('dense', 0.08) }}
          >
            <span
              className="inline-block h-2.5 w-2.5 rounded-full"
              style={{ backgroundColor: emerald, boxShadow: '0 0 10px ' + accentAlpha('dense', 0.8) }}
            />
            <span className="font-mono text-[11px]" style={{ color: emerald }}>
              {plan.sharedExperts} shared expert{plan.sharedExperts > 1 ? 's' : ''}
            </span>
            <span className="text-[11px] text-zinc-500">always on</span>
          </div>
        ) : null}
        <Caption muted className="ml-auto" title="Seeded by the layer index, so the selection is stable.">
          Router weights are illustrative.
        </Caption>
      </div>
    </div>
  );
}
