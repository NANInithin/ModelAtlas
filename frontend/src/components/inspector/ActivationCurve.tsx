import { useEffect, useMemo, useRef } from 'react';
import { ACTIVATIONS, activationFn, type ActivationKey } from '../../lib/activations';
import { ACCENT_HEX, accentAlpha } from '../../lib/theme';

const W = 320;
const H = 150;
const PAD_L = 34;
const PAD_R = 10;
const PAD_T = 10;
const PAD_B = 20;
const DOMAIN = 6;

/** Axis bound: one decimal, or no decimals once the value reaches 10. */
function formatBound(value: number): string {
  const normalised = Math.abs(value) < 0.05 ? 0 : value;
  return Math.abs(normalised) >= 10 ? normalised.toFixed(0) : normalised.toFixed(1);
}

/**
 * SVG plot of the activation function over x in [-6, 6]. When the step is
 * active a dot traces the curve; the y range is derived from the function
 * itself so no curve is ever clipped.
 */
export function ActivationCurve({
  activation,
  active = false,
  durationMs = 1600,
  reduced = false,
}: {
  activation: ActivationKey;
  active?: boolean;
  durationMs?: number;
  reduced?: boolean;
}) {
  const info = ACTIVATIONS[activation];
  const fn = activationFn(activation);
  const dotRef = useRef<SVGCircleElement | null>(null);

  const curve = useMemo(() => {
    const points: { x: number; y: number }[] = [];
    const steps = 180;
    for (let i = 0; i <= steps; i += 1) {
      const x = -DOMAIN + (2 * DOMAIN * i) / steps;
      points.push({ x, y: fn(x) });
    }
    let min = Infinity;
    let max = -Infinity;
    for (const point of points) {
      if (point.y < min) min = point.y;
      if (point.y > max) max = point.y;
    }
    if (!Number.isFinite(min) || !Number.isFinite(max) || max - min < 1e-6) {
      min = -1;
      max = 1;
    }
    const span = max - min;
    const lo = min - span * 0.08;
    const hi = max + span * 0.08;
    const plotW = W - PAD_L - PAD_R;
    const plotH = H - PAD_T - PAD_B;
    const sx = (x: number) => PAD_L + ((x + DOMAIN) / (2 * DOMAIN)) * plotW;
    const sy = (y: number) => PAD_T + plotH - ((y - lo) / (hi - lo)) * plotH;
    const path = points
      .map((point, index) => (index === 0 ? 'M' : 'L') + sx(point.x).toFixed(2) + ' ' + sy(point.y).toFixed(2))
      .join(' ');
    return { path, sx, sy, lo, hi, points };
  }, [fn]);

  useEffect(() => {
    const dot = dotRef.current;
    if (!dot) return;
    const place = (t: number) => {
      const x = -DOMAIN + 2 * DOMAIN * t;
      dot.setAttribute('cx', curve.sx(x).toFixed(2));
      dot.setAttribute('cy', curve.sy(fn(x)).toFixed(2));
    };
    if (!active || reduced) {
      place(reduced ? 1 : 0);
      return;
    }
    place(0);
    let raf = 0;
    const start = performance.now();
    const tick = () => {
      const t = Math.min(1, (performance.now() - start) / durationMs);
      place(t);
      if (t < 1) raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [active, reduced, durationMs, curve, fn]);

  const hex = ACCENT_HEX.dense;

  // The y range comes from the function itself, so the reference line is
  // only drawn when zero actually falls inside the plotted range.
  const zeroInRange = curve.lo <= 0 && curve.hi >= 0;
  const zeroY = zeroInRange ? curve.sy(0) : 0;
  const hiCenterY = PAD_T + 4;
  const loCenterY = H - PAD_B - 6;
  const zeroCenterY = zeroY - 1;
  const showZeroLabel =
    zeroInRange &&
    Math.abs(zeroCenterY - hiCenterY) >= 10 &&
    Math.abs(zeroCenterY - loCenterY) >= 10;

  return (
    <div className="flex flex-col items-center gap-2">
      <svg
        viewBox={'0 0 ' + W + ' ' + H}
        className="w-full max-w-[340px]"
        style={{ maxHeight: 190 }}
        role="img"
        aria-label={info.name + ' activation curve'}
      >
        <rect x="0" y="0" width={W} height={H} rx="6" fill="#0a0a0c" />
        {zeroInRange ? (
          <line
            x1={PAD_L}
            y1={zeroY}
            x2={W - PAD_R}
            y2={zeroY}
            stroke="#27272a"
            strokeDasharray="3 3"
          />
        ) : null}
        <line x1={PAD_L} y1={PAD_T} x2={PAD_L} y2={H - PAD_B} stroke="#27272a" />
        <line x1={PAD_L} y1={H - PAD_B} x2={W - PAD_R} y2={H - PAD_B} stroke="#27272a" />
        <path d={curve.path} fill="none" stroke={hex} strokeWidth="1.6" strokeLinejoin="round" opacity="0.9" />
        <circle
          ref={dotRef}
          cx={PAD_L}
          cy={PAD_T}
          r="3.6"
          fill={hex}
          stroke={accentAlpha('dense', 0.9)}
          strokeWidth="1"
        />
        <text x={PAD_L - 6} y={H - PAD_B + 11} textAnchor="end" fontSize="9" fill="#52525b" fontFamily="var(--font-mono)">
          -6
        </text>
        <text x={PAD_L + (W - PAD_L - PAD_R) / 2} y={H - PAD_B + 11} textAnchor="middle" fontSize="9" fill="#52525b" fontFamily="var(--font-mono)">
          0
        </text>
        <text x={W - PAD_R} y={H - PAD_B + 11} textAnchor="end" fontSize="9" fill="#52525b" fontFamily="var(--font-mono)">
          6
        </text>
        <text x={PAD_L - 6} y={PAD_T + 8} textAnchor="end" fontSize="9" fill="#52525b" fontFamily="var(--font-mono)">
          {formatBound(curve.hi)}
        </text>
        <text x={PAD_L - 6} y={H - PAD_B - 2} textAnchor="end" fontSize="9" fill="#52525b" fontFamily="var(--font-mono)">
          {formatBound(curve.lo)}
        </text>
        {showZeroLabel ? (
          <text x={W - PAD_R} y={zeroY - 3} textAnchor="end" fontSize="9" fill="#52525b" fontFamily="var(--font-mono)">
            0
          </text>
        ) : null}
      </svg>
      <div className="text-center font-mono text-[11px]" style={{ color: hex }}>
        {info.formula}
      </div>
    </div>
  );
}
