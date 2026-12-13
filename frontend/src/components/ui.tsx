import type { ReactNode } from 'react';
import { ACCENT_HEX, accentAlpha, type AccentName } from '../lib/theme';

export function Panel({
  children,
  className = '',
}: {
  children: ReactNode;
  className?: string;
}) {
  return (
    <div
      className={'rounded-xl border border-atlas-line bg-atlas-panel/90 ' + className}
    >
      {children}
    </div>
  );
}

export function SectionTitle({ children, right }: { children: ReactNode; right?: ReactNode }) {
  return (
    <div className="flex items-center justify-between gap-2">
      <h3 className="text-[11px] font-semibold uppercase tracking-[0.14em] text-zinc-500">{children}</h3>
      {right}
    </div>
  );
}

export function Badge({
  children,
  accent = 'neutral',
  title,
}: {
  children: ReactNode;
  accent?: AccentName;
  title?: string;
}) {
  const hex = ACCENT_HEX[accent];
  return (
    <span
      title={title}
      className="inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 text-[11px] font-medium leading-none"
      style={{
        color: hex,
        backgroundColor: accentAlpha(accent, 0.12),
        boxShadow: 'inset 0 0 0 1px ' + accentAlpha(accent, 0.28),
      }}
    >
      {children}
    </span>
  );
}

export function StatTile({
  label,
  value,
  sub,
  accent = 'neutral',
  title,
}: {
  label: string;
  value: ReactNode;
  sub?: ReactNode;
  accent?: AccentName;
  title?: string;
}) {
  return (
    <div
      title={title}
      className="min-w-0 rounded-lg border border-atlas-line bg-atlas-panel/80 px-3 py-2"
    >
      <div className="text-[10px] font-medium uppercase tracking-[0.12em] text-zinc-500">{label}</div>
      <div className="mt-0.5 truncate font-mono text-sm font-semibold" style={{ color: ACCENT_HEX[accent] }}>
        {value}
      </div>
      {sub ? <div className="mt-0.5 truncate text-[11px] text-zinc-500">{sub}</div> : null}
    </div>
  );
}

export function Muted({ children }: { children: ReactNode }) {
  return <span className="italic text-zinc-500">{children}</span>;
}
