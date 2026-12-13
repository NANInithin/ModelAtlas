import { useEffect, useMemo, useRef, useState } from 'react';
import { motion } from 'framer-motion';
import type { LayerGroup, TensorFlowStage } from '../../types';
import type { PipelineStep } from './pipeline';
import { attentionMask, GRID_TOKENS, routerPlan } from './pipeline';
import { AttentionGrid } from './AttentionGrid';
import { MoERouter } from './MoERouter';
import { ActivationCurve } from './ActivationCurve';
import { Bars, Caption, FlowArrow, ShapeChip, TokenChip } from './primitives';
import { activationKey } from '../../lib/activations';
import { ACCENT_HEX, accentAlpha, type AccentName } from '../../lib/theme';

/* ------------------------------------------------------------------ */
/* Small shared visual pieces                                           */
/* ------------------------------------------------------------------ */

/** The residual stream drawn as a [B, S, D] block of cells. */
function StreamBlock({ accent = 'neutral', rows = 4, cols = 16 }: { accent?: AccentName; rows?: number; cols?: number }) {
  const cells: { r: number; c: number }[] = [];
  for (let r = 0; r < rows; r += 1) for (let c = 0; c < cols; c += 1) cells.push({ r, c });
  return (
    <div
      className="grid gap-[3px] rounded-lg border border-atlas-line bg-[#0a0a0c] p-2"
      style={{
        gridTemplateColumns: 'repeat(' + cols + ', minmax(0, 1fr))',
        width: 340,
      }}
    >
      {cells.map((cell) => {
        const t = (cell.r * cols + cell.c) / (rows * cols);
        return (
          <div
            key={cell.r + '-' + cell.c}
            className="aspect-square rounded-[2px]"
            style={{ backgroundColor: accentAlpha(accent, 0.12 + 0.5 * (1 - Math.abs(t - 0.45))) }}
          />
        );
      })}
    </div>
  );
}

/** Before / after normalisation bars. */
function NormVisual({ normType }: { normType: string }) {
  const raw = [1.8, 2.4, 0.6, 3.1, 1.2, 2.0, 0.9, 2.7];
  const rms = Math.sqrt(raw.reduce((sum, v) => sum + v * v, 0) / raw.length);
  const normed = raw.map((v) => v / rms);
  const max = Math.max(...raw);
  return (
    <div className="flex flex-col items-center gap-3">
      <div className="flex items-end gap-4">
        <div className="text-center">
          <div className="mb-1 text-[10px] uppercase tracking-[0.14em] text-zinc-500">before</div>
          <Bars values={raw.map((v) => v / max)} accent="norm" height={54} />
        </div>
        <div className="self-center font-mono text-[16px] text-zinc-600">&rarr;</div>
        <div className="text-center">
          <div className="mb-1 text-[10px] uppercase tracking-[0.14em] text-zinc-500">after</div>
          <Bars values={normed.map((v) => v / Math.max(...normed))} accent="dense" height={54} />
        </div>
      </div>
      <div className="text-center font-mono text-[11px] text-zinc-400">
        {normType}(x) = x / &radic;(mean(x&sup2;) + ε) ⊙ &gamma;
      </div>
      <Caption muted>Illustrative activation magnitudes for a single token vector.</Caption>
    </div>
  );
}

/** One projection: input shape -> output shape. */
function ProjectionCard({ stage, accent }: { stage: TensorFlowStage; accent: AccentName }) {
  return (
    <div
      className="rounded-lg border border-atlas-line bg-[#0a0a0c] px-2.5 py-1.5"
      style={{ boxShadow: 'inset 0 0 0 1px ' + accentAlpha(accent, 0.12) }}
    >
      <div className="mb-1 font-mono text-[11px]" style={{ color: ACCENT_HEX[accent] }}>
        {stage.stage}
      </div>
      <div className="flex flex-wrap items-center gap-1">
        <ShapeChip text={stage.input_shape} accent={accent} subtle />
        <FlowArrow accent={accent} />
        <ShapeChip text={stage.output_shape} accent={accent} />
      </div>
      {stage.note ? <div className="mt-1 text-[10px] leading-relaxed text-zinc-600">{stage.note}</div> : null}
    </div>
  );
}

/** Rotary position embedding, drawn as a rotation. */
function RopeVisual({ rope }: { rope: string | null }) {
  return (
    <div className="flex items-center gap-4">
      <svg viewBox="0 0 64 64" width="46" height="46" aria-hidden="true">
        <circle cx="32" cy="32" r="22" fill="none" stroke="#27272a" />
        <motion.circle
          cx="32"
          cy="32"
          r="4"
          fill={ACCENT_HEX.attention}
          animate={{ rotate: 360 }}
          transition={{ duration: 2.4, repeat: Infinity, ease: 'linear' }}
          style={{ transformOrigin: '32px 32px' }}
        />
        <motion.g
          animate={{ rotate: -360 }}
          transition={{ duration: 2.4, repeat: Infinity, ease: 'linear' }}
          style={{ transformOrigin: '32px 32px' }}
        >
          <line x1="32" y1="32" x2="32" y2="12" stroke={ACCENT_HEX.attention} strokeWidth="1.5" />
        </motion.g>
      </svg>
      <div className="text-[11px] text-zinc-500">
        <div className="font-mono" style={{ color: ACCENT_HEX.attention }}>
          RoPE
        </div>
        <div className="mt-0.5 max-w-[260px] leading-relaxed">{rope ?? 'Not disclosed'}</div>
      </div>
    </div>
  );
}

/** Two streams joined by a residual add. */
function ResidualVisual({
  leftLabel,
  leftShape,
  rightLabel,
  rightShape,
  outShape,
  accent,
}: {
  leftLabel: string;
  leftShape: string;
  rightLabel: string;
  rightShape: string;
  outShape: string;
  accent: AccentName;
}) {
  return (
    <div className="flex flex-col items-center gap-2">
      <div className="flex flex-wrap items-center justify-center gap-3">
        <div className="rounded-lg border border-atlas-line bg-[#0a0a0c] px-3 py-2">
          <div className="text-[10px] uppercase tracking-[0.14em] text-zinc-500">{leftLabel}</div>
          <div className="mt-1">
            <ShapeChip text={leftShape} accent={accent} />
          </div>
        </div>
        <div className="font-mono text-[18px]" style={{ color: ACCENT_HEX[accent] }}>
          &oplus;
        </div>
        <div className="rounded-lg border border-atlas-line bg-[#0a0a0c] px-3 py-2">
          <div className="text-[10px] uppercase tracking-[0.14em] text-zinc-500">{rightLabel}</div>
          <div className="mt-1">
            <ShapeChip text={rightShape} accent={accent} subtle />
          </div>
        </div>
      </div>
      <div className="font-mono text-[12px] text-zinc-600">&darr;</div>
      <div
        className="rounded-lg border px-3 py-2"
        style={{ borderColor: accentAlpha(accent, 0.45), backgroundColor: accentAlpha(accent, 0.08) }}
      >
        <ShapeChip text={outShape} accent={accent} />
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Non transformer group visuals                                        */
/* ------------------------------------------------------------------ */

function EmbedVisual({ group }: { group: LayerGroup }) {
  const ids = [11, 42, 7, 99, 3];
  const stage = group.tensor_flow.find((s) => s.key === 'embed');
  const dims = (stage?.output_shape.match(/\[B, S, (\d+)\]/) ?? [])[1] ?? '';
  return (
    <div className="flex flex-col items-center gap-3">
      <div className="flex flex-wrap items-center gap-1.5">
        {ids.map((id, index) => (
          <motion.div
            key={id + '-' + index}
            initial={{ opacity: 0, y: 6 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.3, delay: index * 0.08 }}
          >
            <TokenChip label={'#' + id} accent="norm" active={index === 1} />
          </motion.div>
        ))}
      </div>
      <div className="font-mono text-[12px] text-zinc-600">&darr; lookup</div>
      <div className="flex flex-wrap items-center gap-2">
        {ids.map((id, index) => (
          <motion.div
            key={'v' + id + '-' + index}
            initial={{ opacity: 0, scale: 0.8 }}
            animate={{ opacity: 1, scale: 1 }}
            transition={{ duration: 0.3, delay: 0.3 + index * 0.08 }}
            className="flex flex-col items-center gap-1"
          >
            <div
              className="flex h-12 w-10 items-end justify-center gap-[2px] rounded border border-atlas-line px-1 pb-1"
              style={{ backgroundColor: accentAlpha('norm', 0.06) }}
            >
              {Array.from({ length: 8 }, (_, k) => (
                <div
                  key={k}
                  className="w-[3px] rounded-sm"
                  style={{
                    height: 6 + ((k * 7 + id) % 22),
                    backgroundColor: accentAlpha('norm', 0.55),
                  }}
                />
              ))}
            </div>
            <span className="font-mono text-[9px] text-zinc-600">{'#' + id}</span>
          </motion.div>
        ))}
      </div>
      <div className="text-[11px] text-zinc-500">
        each token id becomes a dense vector of width{' '}
        <span className="font-mono text-zinc-300">{dims || 'n/a'}</span>
      </div>
      <Caption muted>Token ids are illustrative; the embedding width comes from the spec.</Caption>
    </div>
  );
}

function PatchVisual({ group }: { group: LayerGroup }) {
  const stage = group.tensor_flow.find((s) => s.key === 'patch_embed');
  const cells = 36;
  return (
    <div className="flex flex-col items-center gap-3">
      <div className="flex items-center gap-4">
        <div className="grid gap-[2px] rounded border border-atlas-line bg-[#0a0a0c] p-1" style={{ gridTemplateColumns: 'repeat(6, 18px)' }}>
          {Array.from({ length: cells }, (_, i) => (
            <div
              key={i}
              className="h-[18px] rounded-[1px]"
              style={{ backgroundColor: accentAlpha('vision', 0.15 + ((i * 13) % 9) * 0.07) }}
            />
          ))}
        </div>
        <div className="font-mono text-[14px] text-zinc-600">&rarr;</div>
        <div className="flex flex-col gap-1">
          {Array.from({ length: 4 }, (_, i) => (
            <motion.div
              key={i}
              initial={{ opacity: 0, x: -6 }}
              animate={{ opacity: 1, x: 0 }}
              transition={{ duration: 0.3, delay: i * 0.08 }}
              className="flex items-center gap-2"
            >
              <span className="font-mono text-[9px] text-zinc-600">v{i}</span>
              <span className="h-3 w-24 rounded-sm" style={{ backgroundColor: accentAlpha('vision', 0.5) }} />
            </motion.div>
          ))}
        </div>
      </div>
      <div className="text-[11px] text-zinc-500">
        <span className="font-mono">{stage?.input_shape ?? ''}</span> &rarr;{' '}
        <span className="font-mono text-zinc-300">{stage?.output_shape ?? ''}</span>
      </div>
      <Caption muted>Patch grid and tokens are illustrative.</Caption>
    </div>
  );
}

function VisionBlocksVisual({ group }: { group: LayerGroup }) {
  const count = group.repeat > 1 ? Math.min(group.repeat, 6) : 1;
  return (
    <div className="flex flex-col items-center gap-3">
      <div className="flex flex-col gap-1.5">
        {Array.from({ length: count }, (_, i) => (
          <motion.div
            key={i}
            initial={{ opacity: 0, x: -10 }}
            animate={{ opacity: 1, x: 0 }}
            transition={{ duration: 0.28, delay: i * 0.1 }}
            className="flex items-center gap-2 rounded border border-atlas-line bg-[#0a0a0c] px-2 py-1.5"
            style={{ boxShadow: 'inset 0 0 0 1px ' + accentAlpha('vision', 0.14) }}
          >
            <span className="font-mono text-[10px]" style={{ color: ACCENT_HEX.vision }}>
              block {i}
            </span>
            <span className="h-[3px] flex-1 rounded" style={{ backgroundColor: accentAlpha('vision', 0.45) }} />
          </motion.div>
        ))}
      </div>
      <div className="text-[11px] text-zinc-500">
        bidirectional self-attention &lt;-&gt; MLP, repeated{' '}
        <span className="font-mono text-zinc-300">{group.repeat}</span>x
      </div>
    </div>
  );
}

function ProjectorVisual({ group }: { group: LayerGroup }) {
  const stage = group.tensor_flow.find((s) => s.key === 'projector');
  return (
    <div className="flex flex-col items-center gap-3">
      <div className="flex items-center gap-4">
        <div className="flex flex-col gap-1">
          {Array.from({ length: 4 }, (_, i) => (
            <span key={i} className="h-3 w-16 rounded-sm" style={{ backgroundColor: accentAlpha('vision', 0.45) }} />
          ))}
        </div>
        <div className="font-mono text-[14px] text-zinc-600">&rarr;</div>
        <div
          className="rounded-lg border px-4 py-2"
          style={{ borderColor: accentAlpha('vision', 0.45), backgroundColor: accentAlpha('vision', 0.08) }}
        >
          <ShapeChip text={stage?.output_shape ?? '[B, N, D]'} accent="vision" />
        </div>
      </div>
      <Caption muted>Visual tokens are mapped into the text residual stream.</Caption>
    </div>
  );
}

function LogitsVisual({ group, softmax }: { group: LayerGroup; softmax: boolean }) {
  const stage = group.tensor_flow.find((s) => s.key === (softmax ? 'softmax' : 'lm_head'));
  const vocab = group.id === 'lm_head' ? groupBlockVocab(group) : 0;
  const values = useMemo(
    () => Array.from({ length: 24 }, (_, i) => 0.15 + ((i * 37) % 23) / 32),
    [],
  );
  const peaks = useMemo(() => {
    const order = values
      .map((value, index) => ({ value, index }))
      .sort((a, b) => b.value - a.value)
      .slice(0, 3)
      .map((entry) => entry.index);
    return order;
  }, [values]);
  return (
    <div className="flex flex-col items-center gap-3">
      <div className="flex w-full max-w-[420px] flex-col gap-2">
        <div className="flex items-end gap-[3px]" style={{ height: 90 }}>
          {values.map((value, index) => (
            <motion.div
              key={index}
              initial={{ height: 0 }}
              animate={{ height: Math.max(3, value * 90) }}
              transition={{ duration: 0.4, delay: index * 0.012 }}
              className="flex-1 rounded-sm"
              style={{
                backgroundColor: peaks.includes(index) ? ACCENT_HEX.norm : accentAlpha('norm', 0.35),
              }}
            />
          ))}
        </div>
        <div className="flex items-center gap-3 text-[11px] text-zinc-500">
          <span>
            {softmax ? 'next-token probabilities' : 'logits over the vocabulary'} &rarr;{' '}
            <span className="font-mono text-zinc-300">{vocab ? vocab.toLocaleString('en-US') : 'n/a'}</span> tokens
          </span>
        </div>
        <div className="flex items-center gap-2">
          {peaks.map((index, rank) => (
            <span
              key={index}
              className="rounded px-1.5 py-0.5 font-mono text-[10px]"
              style={{
                color: ACCENT_HEX.norm,
                backgroundColor: accentAlpha('norm', 0.12),
                boxShadow: 'inset 0 0 0 1px ' + accentAlpha('norm', 0.28),
              }}
            >
              #{index} (p{rank + 1})
            </span>
          ))}
        </div>
      </div>
      <div className="font-mono text-[11px] text-zinc-500">{stage?.note ?? ''}</div>
      <Caption muted>Logit bars are illustrative; the vocabulary size comes from the spec.</Caption>
    </div>
  );
}

function groupBlockVocab(group: LayerGroup): number {
  const match = group.tensor_flow
    .map((stage) => stage.output_shape.match(/\[B, S, ([\d,]+)\]/))
    .find((m) => m !== null);
  const value = match ? Number(match[1].replace(/,/g, '')) : NaN;
  return Number.isFinite(value) ? value : 0;
}

/** Reveals the attention matrix one query row at a time. */
function AttentionStage({
  mask,
  active,
  maxHeight,
}: {
  mask: ReturnType<typeof attentionMask>;
  active: boolean;
  maxHeight: number;
}) {
  const revealRef = useRef(0);
  const [revealRow, setRevealRow] = useState(-1);

  useEffect(() => {
    if (!active) return;
    revealRef.current = 0;
    setRevealRow(0);
    const timer = window.setInterval(() => {
      revealRef.current = Math.min(GRID_TOKENS - 1, revealRef.current + 1);
      setRevealRow(revealRef.current);
    }, 70);
    return () => window.clearInterval(timer);
  }, [active, mask]);

  // Axis labels, padding, legend and caption need ~66px on top of the grid.
  const cell = Math.max(6, Math.min(14, Math.floor((maxHeight - 88) / GRID_TOKENS)));
  return <AttentionGrid mask={mask} revealRow={revealRow} size={GRID_TOKENS} cell={cell} />;
}

/* ------------------------------------------------------------------ */
/* Dispatcher                                                           */
/* ------------------------------------------------------------------ */

export function StageView({
  group,
  step,
  layerIndex,
  active,
  durationMs,
  reduced,
  maxHeight,
}: {
  group: LayerGroup;
  step: PipelineStep;
  layerIndex: number | null;
  /** True while this step is the current one. */
  active: boolean;
  durationMs: number;
  reduced: boolean;
  /** Vertical space the stage panel has for this step. */
  maxHeight: number;
}) {
  const mask = useMemo(() => attentionMask(group), [group]);
  const plan = useMemo(() => routerPlan(group, layerIndex), [group, layerIndex]);

  switch (step.id) {
    case 'input':
      return (
        <div className="flex flex-col items-center gap-3">
          <div className="flex flex-wrap items-center justify-center gap-1.5">
            {Array.from({ length: 8 }, (_, index) => (
              <TokenChip key={index} label={'t' + index} accent="neutral" active={index === 0} />
            ))}
          </div>
          <StreamBlock accent="neutral" />
          <div className="text-[11px] text-zinc-500">
            residual stream <span className="font-mono text-zinc-300">{step.inputShape}</span>
          </div>
        </div>
      );
    case 'attn_norm':
    case 'ffn_norm':
      return <NormVisual normType={group.norm.type} />;
    case 'qkv':
      return (
        <div className="flex flex-col items-center gap-2">
          <div className="grid w-full max-w-[680px] grid-cols-1 gap-2 sm:grid-cols-3">
            {step.stages
              .filter((stage) => stage.key !== 'rope')
              .map((stage) => (
                <ProjectionCard key={stage.key} stage={stage} accent="attention" />
              ))}
          </div>
          {step.stages.some((stage) => stage.key === 'rope') ? (
            <RopeVisual rope={group.attention.rope_type} />
          ) : null}
        </div>
      );
    case 'attention':
      if (mask.kind === 'hidden') {
        return <Caption>No attention sub-layer in this block.</Caption>;
      }
      if (mask.kind === 'strip') {
        return (
          <div className="flex flex-col items-center gap-3">
            <div className="flex w-full max-w-[420px] items-center gap-1">
              {Array.from({ length: GRID_TOKENS }, (_, i) => (
                <div
                  key={i}
                  className="h-8 flex-1 rounded-sm"
                  style={{
                    backgroundColor: accentAlpha('attention', 0.14 + (i / GRID_TOKENS) * 0.5),
                  }}
                />
              ))}
            </div>
            <div className="font-mono text-[11px] text-zinc-500">state carried forward t0 &rarr; t11</div>
            <Caption>{mask.caption}</Caption>
          </div>
        );
      }
      return <AttentionStage mask={mask} active={active} maxHeight={maxHeight} />;
    case 'attn_out':
      return (
        <ResidualVisual
          leftLabel="attention out"
          leftShape={step.inputShape}
          rightLabel="residual"
          rightShape={step.inputShape}
          outShape={step.outputShape}
          accent="attention"
        />
      );
    case 'router':
      return plan ? (
        <MoERouter plan={plan} active={active} maxHeight={maxHeight} />
      ) : (
        <Caption>No MoE router in this block.</Caption>
      );
    case 'ffn_in':
      return (
        <div className="flex flex-col items-center gap-3">
          <div className="flex flex-wrap items-center gap-3">
            <div className="rounded-lg border border-atlas-line bg-[#0a0a0c] px-3 py-2">
              <div className="text-[10px] uppercase tracking-[0.14em] text-zinc-500">hidden</div>
              <div className="mt-1">
                <ShapeChip text={step.inputShape} accent="dense" subtle />
              </div>
            </div>
            <div className="font-mono text-[14px] text-zinc-600">&rarr;</div>
            <div className="rounded-lg border border-atlas-line bg-[#0a0a0c] px-3 py-2">
              <div className="text-[10px] uppercase tracking-[0.14em] text-zinc-500">gate + up</div>
              <div className="mt-1">
                <ShapeChip text={step.outputShape} accent="dense" />
              </div>
            </div>
          </div>
          <Bars values={[0.8, 0.3, 0.65, 0.15, 0.95, 0.42, 0.22, 0.71]} accent="dense" height={44} />
          <Caption muted>Gate and up projections are shown separately in the spec; the bars are illustrative.</Caption>
        </div>
      );
    case 'activation':
      return (
        <div className="flex flex-col items-center gap-2">
          <ActivationCurve
            activation={activationKey(group.ffn.activation)}
            active={active}
            durationMs={durationMs}
            reduced={reduced}
          />
          <div className="text-[11px] text-zinc-500">
            element-wise over <span className="font-mono text-zinc-300">{step.inputShape}</span>
          </div>
        </div>
      );
    case 'ffn_out':
      return (
        <ResidualVisual
          leftLabel={group.ffn.type === 'moe' ? 'expert sum' : 'ffn out'}
          leftShape={step.inputShape}
          rightLabel="residual"
          rightShape={step.inputShape}
          outShape={step.outputShape}
          accent="dense"
        />
      );
    case 'embed':
      return <EmbedVisual group={group} />;
    case 'patch_embed':
      return <PatchVisual group={group} />;
    case 'vision_blocks':
      return <VisionBlocksVisual group={group} />;
    case 'projector':
      return <ProjectorVisual group={group} />;
    case 'final_norm':
      return <NormVisual normType={group.norm.type} />;
    case 'lm_head':
      return <LogitsVisual group={group} softmax={false} />;
    case 'softmax':
      return <LogitsVisual group={group} softmax />;
    default:
      return (
        <div className="flex flex-col items-center gap-3">
          <StreamBlock accent={step.accent} />
          <Caption>{step.note}</Caption>
        </div>
      );
  }
}
