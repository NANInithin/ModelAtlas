import { motion } from 'framer-motion';
import type { AttentionMask } from './pipeline';
import { ACCENT_HEX, accentAlpha } from '../../lib/theme';

const GAP = 1;
const LABEL_COL = 24;

/**
 * T x T attention matrix. Cell (i, j) is lit when query ti attends to key tj.
 * Rows are revealed one at a time while the step is active.
 */
export function AttentionGrid({
  mask,
  revealRow,
  size,
  cell,
}: {
  mask: AttentionMask;
  /** Highest row index currently revealed (-1 = nothing revealed yet). */
  revealRow: number;
  size: number;
  /** Cell edge in pixels, derived from the space the stage panel has. */
  cell: number;
}) {
  const hex = ACCENT_HEX.attention;
  const gridWidth = LABEL_COL + size * cell + (size - 1) * GAP;

  return (
    <div className="flex flex-col items-center">
      <div className="overflow-hidden rounded-lg border border-atlas-line bg-[#0a0a0c] p-2">
        <div
          className="grid"
          style={{
            gridTemplateColumns: LABEL_COL + 'px repeat(' + size + ', ' + cell + 'px)',
            gap: GAP,
            width: gridWidth,
          }}
        >
          {/* column labels */}
          <div />
          {Array.from({ length: size }, (_, j) => (
            <div
              key={'h' + j}
              className="text-center font-mono text-[9px] leading-none text-zinc-600"
              style={{ height: 10 }}
            >
              t{j}
            </div>
          ))}
          {Array.from({ length: size }, (_, i) => {
            const isCurrent = i === revealRow;
            const revealed = i <= revealRow;
            return (
              <div key={'r' + i} className="contents">
                <div
                  className="flex items-center justify-end pr-1 font-mono text-[9px] leading-[9px]"
                  style={{ color: isCurrent ? hex : '#52525b' }}
                >
                  t{i}
                </div>
                {Array.from({ length: size }, (_, j) => {
                  const lit = mask.cells[i][j];
                  const shown = lit && revealed;
                  return (
                    <motion.div
                      key={i + '-' + j}
                      initial={false}
                      animate={{
                        opacity: revealed ? (shown ? 1 : 0.12) : 0.12,
                        scale: revealed ? 1 : 0.86,
                      }}
                      transition={{ duration: 0.22, delay: (j % 5) * 0.03 }}
                      className="rounded-[2px]"
                      style={{
                        height: cell,
                        backgroundColor: shown ? accentAlpha('attention', 0.62) : 'rgba(39,39,42,0.55)',
                        boxShadow: shown
                          ? isCurrent
                            ? '0 0 9px ' + accentAlpha('attention', 0.55)
                            : 'inset 0 0 0 1px ' + accentAlpha('attention', 0.35)
                          : 'none',
                        outline: isCurrent && revealed ? '1px solid ' + accentAlpha('attention', 0.55) : 'none',
                        outlineOffset: -1,
                      }}
                    />
                  );
                })}
              </div>
            );
          })}
        </div>
      </div>
      <div className="mt-1 flex max-w-[620px] items-center justify-center gap-3 text-[10px] leading-relaxed text-zinc-600">
        <span className="flex shrink-0 items-center gap-1">
          <span className="inline-block h-2 w-2 rounded-[2px]" style={{ backgroundColor: accentAlpha('attention', 0.62) }} />
          attended
        </span>
        <span className="flex shrink-0 items-center gap-1">
          <span className="inline-block h-2 w-2 rounded-[2px]" style={{ backgroundColor: 'rgba(39,39,42,0.9)' }} />
          masked
        </span>
        <span className="font-mono">rows = queries, cols = keys</span>
      </div>
      <div className="mt-0.5 max-w-[620px] text-center text-[11px] leading-relaxed text-zinc-500">{mask.caption}</div>
    </div>
  );
}
