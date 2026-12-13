import { useEffect, useRef, useState } from 'react';
import { motion } from 'framer-motion';
import type { PipelineStep } from './pipeline';
import { ACCENT_HEX, accentAlpha } from '../../lib/theme';
import { Packet } from './primitives';

/** Compact horizontal flow: Input -> Norm -> ... -> Output, with a moving packet. */
export function FlowStrip({
  steps,
  stepIndex,
  onPick,
}: {
  steps: PipelineStep[];
  stepIndex: number;
  onPick: (index: number) => void;
}) {
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const [width, setWidth] = useState(0);

  useEffect(() => {
    const element = wrapRef.current;
    if (!element) return;
    const update = () => setWidth(element.clientWidth);
    update();
    const observer = new ResizeObserver(update);
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  const count = Math.max(steps.length, 1);
  const cell = width / count;
  const current = steps[stepIndex];
  const accent = current?.accent ?? 'attention';
  const target = cell > 0 ? stepIndex * cell + cell / 2 - 4 : 0;

  return (
    <div ref={wrapRef} className="relative border-b border-atlas-line bg-atlas-bg/60 px-3 pb-2 pt-2">
      <div className="flex items-stretch gap-1">
        {steps.map((step, index) => {
          const done = index < stepIndex;
          const isCurrent = index === stepIndex;
          const hex = ACCENT_HEX[step.accent];
          return (
            <button
              key={step.id}
              type="button"
              data-step={step.id}
              onClick={() => onPick(index)}
              title={step.stage + ' - ' + step.inputShape + ' -> ' + step.outputShape}
              className="min-w-0 flex-1 truncate rounded px-1.5 py-1 text-left text-[10px] font-medium transition"
              style={{
                color: isCurrent ? hex : done ? '#a1a1aa' : '#52525b',
                backgroundColor: isCurrent ? accentAlpha(step.accent, 0.13) : 'rgba(24,24,27,0.5)',
                boxShadow: isCurrent ? 'inset 0 0 0 1px ' + accentAlpha(step.accent, 0.45) : 'none',
              }}
            >
              {step.label}
            </button>
          );
        })}
      </div>
      <div className="relative mt-1.5 h-2.5">
        <div className="absolute left-0 right-0 top-1/2 h-px -translate-y-1/2 bg-atlas-line" />
        <motion.div
          className="absolute top-1/2 -translate-y-1/2"
          initial={false}
          animate={{ x: target }}
          transition={{ type: 'spring', stiffness: 220, damping: 26 }}
        >
          <Packet accent={accent} size={8} />
        </motion.div>
      </div>
    </div>
  );
}
