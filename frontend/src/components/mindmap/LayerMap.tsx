import type { ArchitectureSpec } from '../../types';
import type { Selection } from '../contracts';
import { formatLayerRanges } from '../../lib/format';
import { accentForBlock, accentAlpha } from '../../lib/theme';
import type { TipData } from './types';

type LayerMapProps = {
  spec: ArchitectureSpec;
  selection: Selection | null;
  onSelect: (selection: Selection) => void;
  onInspect: (selection: Selection) => void;
  onHover: (tip: TipData, rect: DOMRect) => void;
  onHoverOut: () => void;
};

/**
 * Fixed strip at the bottom of the component: every transformer layer as a
 * colour coded bar, grouped by its owning group. Always visible, independent
 * of the React Flow viewport.
 */
export function LayerMap({
  spec,
  selection,
  onSelect,
  onInspect,
  onHover,
  onHoverOut,
}: LayerMapProps) {
  const groups = spec.layer_groups.filter((group) => group.layer_indices.length > 0);
  const total = groups.reduce((sum, group) => sum + group.layer_indices.length, 0);

  return (
    <div className="shrink-0 border-t border-atlas-line bg-atlas-panel/95 px-3 py-1.5">
      <div className="flex items-end gap-4">
        <div className="shrink-0 pb-0.5">
          <div className="text-[9px] uppercase tracking-[0.12em] text-zinc-600">Layers</div>
          <div className="font-mono text-[11px] leading-tight text-zinc-300">{total}</div>
        </div>
        {groups.map((group) => {
          const accent = accentForBlock(group.block_type);
          return (
            <div
              key={group.id}
              className="min-w-0 flex-1"
              style={{ flexGrow: group.layer_indices.length }}
            >
              <div className="flex items-baseline gap-1.5 overflow-hidden">
                <span className="shrink-0 font-mono text-[10px] leading-tight text-zinc-500">
                  L{formatLayerRanges(group.layer_indices)}
                </span>
                <span className="truncate text-[10px] leading-tight text-zinc-600" title={group.name}>
                  {group.name}
                </span>
              </div>
              <div className="mt-1 flex h-4 items-stretch gap-[2px]">
                {group.layer_indices.map((index) => {
                  const selected =
                    selection !== null &&
                    selection.groupId === group.id &&
                    selection.layerIndex === index;
                  return (
                    <button
                      key={index}
                      type="button"
                      title={'Layer ' + index + ' - ' + group.name}
                      aria-label={'Layer ' + index + ' - ' + group.name}
                      className="min-w-[3px] flex-1 cursor-pointer rounded-[1px] transition"
                      style={{
                        backgroundColor: accentAlpha(accent, selected ? 1 : 0.5),
                        boxShadow: selected ? 'inset 0 0 0 1.5px #fafafa' : 'none',
                      }}
                      onMouseEnter={(event) =>
                        onHover(
                          { title: 'Layer ' + index, subtitle: group.name },
                          event.currentTarget.getBoundingClientRect(),
                        )
                      }
                      onMouseLeave={onHoverOut}
                      onClick={() => onSelect({ groupId: group.id, layerIndex: index })}
                      onDoubleClick={() => onInspect({ groupId: group.id, layerIndex: index })}
                    />
                  );
                })}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
