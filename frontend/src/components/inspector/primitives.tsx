import type { ReactNode } from 'react';
import { ACCENT_HEX, accentAlpha, type AccentName } from '../../lib/theme';

/** Monospace chip used for every tensor shape in the inspector. */
export function ShapeChip({
  text,
  accent = 'neutral',
  subtle = false,
  title,
}: {
  text: string;
  accent?: AccentName;
  subtle?: boolean;
  title?: string;
}) {
  const hex = ACCENT_HEX[accent];
  return (
    <span
      title={title}
      className="inline-block whitespace-nowrap rounded px-1.5 py-0.5 font-mono text-[10px] leading-none"
      style={{
        color: subtle ? '#71717a' : hex,
        backgroundColor: subtle ? 'rgba(113,113,122,0.10)' : accentAlpha(accent, 0.12),
        boxShadow: 'inset 0 0 0 1px ' + (subtle ? 'rgba(63,63,70,0.6)' : accentAlpha(accent, 0.25)),
      }}
    >
      {text}
    </span>
  );
}

/** Arrow between two shapes. */
export function FlowArrow({ accent = 'neutral' }: { accent?: AccentName }) {
  return (
    <span className="select-none font-mono text-[11px]" style={{ color: ACCENT_HEX[accent] }}>
      &rarr;
    </span>
  );
}

/**
 * A row of vertical bars - used for hidden states, router logits and logits.
 * Values are in 0..1 and are purely illustrative unless they come from the spec.
 */
export function Bars({
  values,
  accent = 'neutral',
  height = 48,
  highlight = [],
  title,
}: {
  values: number[];
  accent?: AccentName;
  height?: number;
  highlight?: number[];
  title?: string;
}) {
  const hex = ACCENT_HEX[accent];
  return (
    <div className="flex items-end gap-[3px]" style={{ height }} title={title}>
      {values.map((value, index) => {
        const isHot = highlight.includes(index);
        return (
          <div
            key={index}
            className="flex-1 rounded-sm"
            style={{
              height: Math.max(3, Math.round(value * height)),
              minWidth: 3,
              backgroundColor: isHot ? hex : accentAlpha(accent, 0.42),
              boxShadow: isHot ? '0 0 8px ' + accentAlpha(accent, 0.7) : 'none',
            }}
          />
        );
      })}
    </div>
  );
}

/** A labelled sub-panel used inside the big stage panel. */
export function VizCard({
  title,
  accent = 'neutral',
  children,
  className = '',
}: {
  title: string;
  accent?: AccentName;
  children: ReactNode;
  className?: string;
}) {
  return (
    <div
      className={'rounded-lg border border-atlas-line bg-atlas-panel/70 p-3 ' + className}
      style={{ boxShadow: 'inset 0 0 0 1px ' + accentAlpha(accent, 0.06) }}
    >
      <div
        className="mb-2 text-[10px] font-medium uppercase tracking-[0.14em]"
        style={{ color: ACCENT_HEX[accent] }}
      >
        {title}
      </div>
      {children}
    </div>
  );
}

/** Small caption line under a visualisation. */
export function Caption({
  children,
  muted = false,
  className = '',
  title,
}: {
  children: ReactNode;
  muted?: boolean;
  className?: string;
  title?: string;
}) {
  return (
    <div
      title={title}
      className={'text-[11px] leading-relaxed ' + (muted ? 'text-zinc-600' : 'text-zinc-500') + ' ' + className}
    >
      {children}
    </div>
  );
}

/** The glowing token packet that travels along the rail and the flow strip. */
export function Packet({ accent = 'attention', size = 9 }: { accent?: AccentName; size?: number }) {
  const hex = ACCENT_HEX[accent];
  return (
    <span
      className="block rounded-[2px]"
      style={{
        width: size,
        height: size,
        backgroundColor: hex,
        boxShadow: '0 0 8px ' + hex + ', 0 0 20px ' + accentAlpha(accent, 0.55),
      }}
    />
  );
}

/** A token chip used to show a row of tokens. */
export function TokenChip({
  label,
  accent = 'neutral',
  active = false,
}: {
  label: string;
  accent?: AccentName;
  active?: boolean;
}) {
  const hex = ACCENT_HEX[accent];
  return (
    <span
      className="inline-flex h-5 min-w-[22px] items-center justify-center rounded px-1 font-mono text-[10px] leading-none"
      style={{
        color: active ? hex : '#a1a1aa',
        backgroundColor: active ? accentAlpha(accent, 0.18) : 'rgba(63,63,70,0.25)',
        boxShadow: active ? 'inset 0 0 0 1px ' + accentAlpha(accent, 0.5) : 'none',
      }}
    >
      {label}
    </span>
  );
}
