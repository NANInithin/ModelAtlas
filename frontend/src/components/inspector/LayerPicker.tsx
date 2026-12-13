import { ChevronLeft, ChevronRight } from 'lucide-react';
import type { ArchitectureSpec, LayerGroup } from '../../types';
import type { Selection } from '../contracts';
import { formatLayerRanges, groupForLayer, stackLayerCount } from '../../lib/format';
import { BLOCK_LABEL, accentForBlock, accentAlpha } from '../../lib/theme';

/**
 * Layer strip: one bar per numbered transformer layer, coloured by the group
 * that owns it. Clicking a bar selects that layer through onChangeSelection.
 */
export function LayerPicker({
  spec,
  selection,
  group,
  onChangeSelection,
}: {
  spec: ArchitectureSpec;
  selection: Selection | null;
  group: LayerGroup | null;
  onChangeSelection: (selection: Selection) => void;
}) {
  const total = stackLayerCount(spec.layer_groups);
  const current = selection?.layerIndex ?? null;
  const isStack = current !== null;

  const move = (delta: number) => {
    if (current === null || total === 0) return;
    const next = Math.min(total - 1, Math.max(0, current + delta));
    const owner = groupForLayer(spec.layer_groups, next);
    if (!owner) return;
    onChangeSelection({ groupId: owner.id, layerIndex: next });
  };

  return (
    <div className="flex flex-wrap items-center gap-2 border-b border-atlas-line bg-atlas-panel/40 px-3 py-2">
      <div className="flex min-w-[260px] flex-1 items-center gap-2">
        <button
          type="button"
          onClick={() => move(-1)}
          disabled={!isStack || current === 0}
          title="Previous layer"
          className="inline-flex h-6 w-6 items-center justify-center rounded border border-atlas-line bg-atlas-bg text-zinc-400 transition hover:text-zinc-200 disabled:opacity-30"
        >
          <ChevronLeft className="h-3.5 w-3.5" />
        </button>

        <div className="flex min-w-0 flex-[2] items-end gap-[2px]">
          {Array.from({ length: total }, (_, layer) => {
            const owner = groupForLayer(spec.layer_groups, layer);
            const accent = owner ? accentForBlock(owner.block_type) : 'neutral';
            const selected = selection?.groupId === owner?.id && current === layer;
            return (
              <button
                key={layer}
                type="button"
                data-layer={layer}
                onClick={() => owner && onChangeSelection({ groupId: owner.id, layerIndex: layer })}
                title={'Layer ' + layer + (owner ? ' - ' + owner.name : '')}
                className="group relative flex-1 rounded-[2px] transition-all"
                style={{
                  height: selected ? 20 : 12,
                  minWidth: 3,
                  backgroundColor: selected ? accentAlpha(accent, 0.85) : accentAlpha(accent, 0.32),
                  boxShadow: selected ? '0 0 8px ' + accentAlpha(accent, 0.6) : 'none',
                }}
              />
            );
          })}
        </div>

        <button
          type="button"
          onClick={() => move(1)}
          disabled={!isStack || current === total - 1}
          title="Next layer"
          className="inline-flex h-6 w-6 items-center justify-center rounded border border-atlas-line bg-atlas-bg text-zinc-400 transition hover:text-zinc-200 disabled:opacity-30"
        >
          <ChevronRight className="h-3.5 w-3.5" />
        </button>

        <span className="ml-1 shrink-0 font-mono text-[11px] text-zinc-500">
          {isStack ? 'layer ' + current + ' / ' + (total - 1) : total + ' layers'}
        </span>
      </div>

      <div className="ml-auto flex flex-wrap items-center gap-1.5">
        {spec.layer_groups.map((item) => {
          const stack = item.layer_indices.length > 0;
          const selected = selection?.groupId === item.id;
          const accent = accentForBlock(item.block_type);
          const label = stack ? formatLayerRanges(item.layer_indices) : BLOCK_LABEL[item.block_type];
          return (
            <button
              key={item.id}
              type="button"
              data-group={item.id}
              title={item.name}
              onClick={() =>
                onChangeSelection({
                  groupId: item.id,
                  layerIndex: stack ? item.layer_indices[0] : null,
                })
              }
              className="rounded px-1.5 py-0.5 text-[10px] font-medium transition"
              style={{
                color: selected ? accent : '#71717a',
                backgroundColor: selected ? accentAlpha(accent, 0.14) : 'rgba(39,39,42,0.4)',
                boxShadow: selected ? 'inset 0 0 0 1px ' + accentAlpha(accent, 0.4) : 'none',
              }}
            >
              {label}
            </button>
          );
        })}
        <span className="ml-auto text-[10px] text-zinc-600">
          {group ? group.name : 'no group selected'}
        </span>
      </div>
    </div>
  );
}
