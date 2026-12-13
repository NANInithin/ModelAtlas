import { useEffect, type ReactNode } from 'react';
import { ChevronLeft, ChevronRight, X } from 'lucide-react';
import type { LayerDetailDrawerProps } from './contracts';
import type { LayerGroup } from '../types';
import { Badge, Muted, SectionTitle, StatTile } from './ui';
import { ActivationCurve } from './inspector/ActivationCurve';
import { ShapeChip } from './inspector/primitives';
import { activationKey } from '../lib/activations';
import { formatExact, formatLayerRanges, formatParams, isUndisclosed } from '../lib/format';
import { ACCENT_HEX, accentAlpha, accentForBlock, BLOCK_LABEL } from '../lib/theme';

/** A label / value row. Undisclosed values are muted, never shown as 0. */
function Field({ label, value, muted }: { label: string; value: ReactNode; muted?: boolean }) {
  return (
    <div className="flex items-start justify-between gap-3 py-[3px]">
      <span className="shrink-0 text-[11px] text-zinc-500">{label}</span>
      <span className="min-w-0 text-right font-mono text-[11px]">
        {muted ? <Muted>{value}</Muted> : <span className="text-zinc-200">{value}</span>}
      </span>
    </div>
  );
}

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="mt-4 first:mt-0">
      <SectionTitle>{title}</SectionTitle>
      <div className="mt-1.5">{children}</div>
    </section>
  );
}

/** Evidence quotes that relate to a given block type. */
const EVIDENCE_KEYS: Record<string, string[]> = {
  transformer: [
    'attention',
    'num_attention_heads',
    'num_kv_heads',
    'head_dim',
    'rope',
    'first_k_dense',
    'num_layers',
  ],
  moe: ['num_experts', 'active_experts', 'shared_experts', 'expert_intermediate_size', 'activation'],
  vision: ['vision', 'hidden_size'],
  other: ['hidden_size', 'num_layers'],
};

function evidenceKeysFor(group: LayerGroup): string[] {
  if (group.block_type === 'vision_encoder') return EVIDENCE_KEYS.vision;
  if (group.block_type === 'embedding' || group.block_type === 'lm_head') return EVIDENCE_KEYS.other;
  if (group.ffn.type === 'moe') return [...EVIDENCE_KEYS.transformer, ...EVIDENCE_KEYS.moe];
  return EVIDENCE_KEYS.transformer;
}

export function LayerDetailDrawer({
  spec,
  selection,
  open,
  onClose,
  onInspect,
  onSelect,
}: LayerDetailDrawerProps) {
  useEffect(() => {
    if (!open) return;
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  if (!open || !selection) return null;

  const group = spec.layer_groups.find((item) => item.id === selection.groupId);
  if (!group) return null;

  const accent = accentForBlock(group.block_type);
  const indices = group.layer_indices;
  const isStack = indices.length > 0;
  const position = selection.layerIndex !== null ? indices.indexOf(selection.layerIndex) : -1;
  const perLayer =
    group.repeat > 0 && group.param_count > 0 ? Math.round(group.param_count / group.repeat) : group.param_count;
  const hasAttention = group.attention.type !== 'none';
  const hasFfn = group.ffn.intermediate_size !== null || group.ffn.num_experts !== null;
  const showActivation = !isUndisclosed(group.ffn.activation) && group.ffn.activation !== 'n/a';
  const evidence = spec.source.evidence ?? {};
  const quotes = evidenceKeysFor(group)
    .filter((key) => evidence[key])
    .map((key) => ({ key, quote: evidence[key] }));

  const moveLayer = (delta: number) => {
    if (!isStack) return;
    const next = Math.min(indices.length - 1, Math.max(0, position + delta));
    const layer = indices[next];
    if (layer !== undefined) onSelect({ groupId: group.id, layerIndex: layer });
  };

  return (
    <aside
      className="absolute inset-y-0 right-0 z-30 flex w-[420px] flex-col border-l border-atlas-line bg-atlas-panel shadow-[0_0_50px_rgba(0,0,0,0.65)]"
      aria-label="Layer details"
      data-testid="layer-drawer"
    >
      {/* header */}
      <div className="flex items-start gap-2 border-b border-atlas-line px-3 py-2.5">
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-2">
            <h2 className="truncate text-sm font-semibold text-zinc-100">{group.name}</h2>
            <Badge accent={accent}>{BLOCK_LABEL[group.block_type]}</Badge>
          </div>
          <div className="mt-0.5 font-mono text-[11px] text-zinc-500">
            {isStack ? 'layers ' + formatLayerRanges(indices) : 'single block'}
          </div>
        </div>
        <button
          type="button"
          onClick={onClose}
          title="Close (Esc)"
          className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded border border-atlas-line bg-atlas-bg text-zinc-400 transition hover:text-zinc-200"
        >
          <X className="h-3.5 w-3.5" />
        </button>
      </div>

      {/* actions */}
      <div className="flex items-center gap-2 border-b border-atlas-line px-3 py-2">
        <button
          type="button"
          onClick={() => onInspect(selection)}
          className="inline-flex items-center gap-1.5 rounded-md bg-cyan-400/15 px-2.5 py-1 text-[11px] font-medium text-cyan-200 ring-1 ring-inset ring-cyan-400/30 transition hover:bg-cyan-400/25"
        >
          Inspect forward pass
        </button>
        {isStack ? (
          <div className="ml-auto flex items-center gap-1">
            <button
              type="button"
              onClick={() => moveLayer(-1)}
              disabled={position <= 0}
              title="Previous layer in this group"
              className="inline-flex h-6 w-6 items-center justify-center rounded border border-atlas-line bg-atlas-bg text-zinc-400 transition hover:text-zinc-200 disabled:opacity-30"
            >
              <ChevronLeft className="h-3.5 w-3.5" />
            </button>
            <span className="min-w-[92px] text-center font-mono text-[11px] text-zinc-300">
              {selection.layerIndex !== null ? 'Layer ' + selection.layerIndex : 'Layer -'}
            </span>
            <button
              type="button"
              onClick={() => moveLayer(1)}
              disabled={position < 0 || position >= indices.length - 1}
              title="Next layer in this group"
              className="inline-flex h-6 w-6 items-center justify-center rounded border border-atlas-line bg-atlas-bg text-zinc-400 transition hover:text-zinc-200 disabled:opacity-30"
            >
              <ChevronRight className="h-3.5 w-3.5" />
            </button>
          </div>
        ) : null}
      </div>

      {/* body */}
      <div className="min-h-0 flex-1 overflow-y-auto px-3 py-3">
        <section className="grid grid-cols-2 gap-2">
          <StatTile
            label="Group params"
            value={isUndisclosed(group.param_count) ? 'n/a' : formatParams(group.param_count)}
            sub={isUndisclosed(group.param_count) ? 'not disclosed' : formatExact(group.param_count)}
            accent="neutral"
          />
          <StatTile
            label="Active params"
            value={isUndisclosed(group.active_param_count) ? 'n/a' : formatParams(group.active_param_count)}
            sub={isUndisclosed(group.active_param_count) ? 'not disclosed' : 'per token'}
            accent="moe"
          />
          <StatTile
            label="Per layer"
            value={isUndisclosed(perLayer) ? 'n/a' : formatParams(perLayer)}
            sub={'repeat ' + group.repeat + 'x'}
            accent="dense"
          />
          <StatTile label="dtype" value={group.dtype || 'n/a'} sub={group.attention.type} accent="attention" />
        </section>

        <Section title="Attention">
          {hasAttention ? (
            <>
              <Field label="type" value={group.attention.type} muted={isUndisclosed(group.attention.type)} />
              <Field label="pattern" value={group.attention.pattern} muted={isUndisclosed(group.attention.pattern)} />
              <Field
                label="heads"
                value={group.attention.num_heads === null ? 'Not disclosed' : formatExact(group.attention.num_heads)}
                muted={group.attention.num_heads === null}
              />
              <Field
                label="kv heads"
                value={group.attention.num_kv_heads === null ? 'Not disclosed' : formatExact(group.attention.num_kv_heads)}
                muted={group.attention.num_kv_heads === null}
              />
              <Field
                label="head dim"
                value={group.attention.head_dim === null ? 'Not disclosed' : formatExact(group.attention.head_dim)}
                muted={group.attention.head_dim === null}
              />
              <Field
                label="RoPE"
                value={group.attention.rope_type ?? 'Not disclosed'}
                muted={isUndisclosed(group.attention.rope_type)}
              />
              <Field
                label="window"
                value={group.attention.window_size === null ? 'Not disclosed' : formatExact(group.attention.window_size)}
                muted={group.attention.window_size === null}
              />
              <div className="mt-2 text-[11px] leading-relaxed text-zinc-400">{group.attention.explanation}</div>
            </>
          ) : (
            <div className="text-[11px] leading-relaxed text-zinc-500">
              No attention sub-layer in this block.
            </div>
          )}
        </Section>

        <Section title="Feed-forward">
          {hasFfn ? (
            <>
              <Field label="type" value={group.ffn.type} muted={isUndisclosed(group.ffn.type)} />
              <Field
                label="activation"
                value={group.ffn.activation}
                muted={isUndisclosed(group.ffn.activation)}
              />
              <Field
                label="experts"
                value={group.ffn.num_experts === null ? 'Not applicable' : formatExact(group.ffn.num_experts)}
                muted={group.ffn.num_experts === null}
              />
              <Field
                label="active experts"
                value={group.ffn.active_experts === null ? 'Not applicable' : formatExact(group.ffn.active_experts)}
                muted={group.ffn.active_experts === null}
              />
              <Field
                label="shared experts"
                value={group.ffn.shared_experts === null ? 'Not applicable' : formatExact(group.ffn.shared_experts)}
                muted={group.ffn.shared_experts === null}
              />
              <Field
                label="intermediate"
                value={
                  group.ffn.intermediate_size === null ? 'Not disclosed' : formatExact(group.ffn.intermediate_size)
                }
                muted={group.ffn.intermediate_size === null}
              />
              <div className="mt-2 text-[11px] leading-relaxed text-zinc-400">{group.ffn.explanation}</div>
            </>
          ) : (
            <div className="text-[11px] leading-relaxed text-zinc-500">
              No feed-forward sub-layer in this block.
            </div>
          )}
        </Section>

        <Section title="Norm">
          <Field label="type" value={group.norm.type} muted={isUndisclosed(group.norm.type)} />
          <Field label="placement" value={group.norm.placement} muted={isUndisclosed(group.norm.placement)} />
        </Section>

        {showActivation ? (
          <Section title={'Activation - ' + group.ffn.activation}>
            <div className="flex justify-center">
              <ActivationCurve activation={activationKey(group.ffn.activation)} />
            </div>
          </Section>
        ) : null}

        <Section title="Equations">
          <div className="space-y-1.5">
            {group.equations.map((equation) => (
              <div
                key={equation.label}
                className="rounded-lg border border-atlas-line bg-atlas-bg/60 px-2.5 py-1.5"
                style={{ boxShadow: 'inset 0 0 0 1px ' + accentAlpha(accent, 0.06) }}
              >
                <div className="text-[10px] uppercase tracking-[0.12em] text-zinc-500">{equation.label}</div>
                <div className="mt-0.5 break-words font-mono text-[11px] leading-relaxed text-zinc-300">
                  {equation.formula}
                </div>
              </div>
            ))}
          </div>
        </Section>

        <Section title="Tensor shapes">
          <div className="overflow-hidden rounded-lg border border-atlas-line">
            <table className="w-full border-collapse text-left">
              <thead>
                <tr className="bg-atlas-bg/70">
                  <th className="px-2 py-1 text-[10px] font-medium uppercase tracking-[0.1em] text-zinc-500">stage</th>
                  <th className="px-2 py-1 text-[10px] font-medium uppercase tracking-[0.1em] text-zinc-500">shapes</th>
                </tr>
              </thead>
              <tbody>
                {group.tensor_flow.map((stage) => (
                  <tr key={stage.key} className="border-t border-atlas-line align-top">
                    <td className="px-2 py-1.5">
                      <div className="text-[11px] text-zinc-200">{stage.stage}</div>
                      {stage.note ? (
                        <div className="mt-0.5 text-[10px] leading-relaxed text-zinc-600">{stage.note}</div>
                      ) : null}
                    </td>
                    <td className="px-2 py-1.5">
                      <div className="flex flex-wrap items-center gap-1">
                        <ShapeChip text={stage.input_shape} accent="neutral" subtle />
                        <span className="text-zinc-700">&rarr;</span>
                        <ShapeChip text={stage.output_shape} accent="neutral" />
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Section>

        {quotes.length > 0 ? (
          <Section title="Source quotes">
            <div className="space-y-1.5">
              {quotes.map((entry) => (
                <div key={entry.key} className="rounded-lg border border-atlas-line bg-atlas-bg/60 px-2.5 py-1.5">
                  <div className="text-[10px] uppercase tracking-[0.12em] text-zinc-500">
                    {entry.key.replace(/_/g, ' ')}
                  </div>
                  <div className="mt-0.5 text-[11px] leading-relaxed text-zinc-400">&ldquo;{entry.quote}&rdquo;</div>
                </div>
              ))}
            </div>
          </Section>
        ) : null}

        <div className="mt-4 border-t border-atlas-line pt-2 text-[10px] leading-relaxed text-zinc-600">
          Source: {spec.source.model_id ?? spec.source.url ?? 'unknown'} &middot; generator {spec.generator}
          {spec.source.revision ? ' @ ' + spec.source.revision.slice(0, 8) : ''}
          <span style={{ color: ACCENT_HEX[accent] }}> </span>
        </div>
      </div>
    </aside>
  );
}
