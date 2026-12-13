import { memo, type CSSProperties, type MouseEvent } from 'react';
import { Handle, Position, type NodeProps, type NodeTypes } from '@xyflow/react';
import { Activity, ChevronDown, ChevronRight } from 'lucide-react';
import { ACCENT_HEX, accentAlpha } from '../../lib/theme';
import { useMindmapActions } from './context';
import type { MindmapNode } from './types';

/** Invisible handles: the edges themselves carry the visual weight. */
const RAIL_HANDLE: CSSProperties = {
  left: '-20px',
  width: 8,
  height: 8,
  minWidth: 8,
  minHeight: 8,
  background: 'transparent',
  border: 'none',
  opacity: 0,
};

const SMALL_HANDLE: CSSProperties = {
  width: 6,
  height: 6,
  minWidth: 6,
  minHeight: 6,
  background: 'transparent',
  border: 'none',
  opacity: 0,
};

function useHover(tip: MindmapNode['data']['tip']) {
  const actions = useMindmapActions();
  return {
    onMouseEnter: (event: MouseEvent<HTMLDivElement>) =>
      actions.onHover(tip, event.currentTarget.getBoundingClientRect()),
    onMouseLeave: actions.onHoverOut,
  };
}

function RootNode({ data }: NodeProps<MindmapNode>) {
  const hover = useHover(data.tip);
  return (
    <div
      {...hover}
      className="flex h-full w-full flex-col rounded-xl border bg-atlas-panel/95 px-3 py-2 text-left"
      style={{
        borderColor: accentAlpha(data.accent, 0.35),
        boxShadow: '0 14px 34px rgba(0,0,0,0.45)',
      }}
    >
      <div className="truncate text-[13px] font-semibold tracking-tight text-zinc-100" title={data.modelName}>
        {data.modelName}
      </div>
      <div className="mt-2 grid grid-cols-2 gap-x-4 gap-y-1">
        {(data.stats ?? []).map((stat) => (
          <div key={stat.label} className="flex items-baseline justify-between gap-2">
            <span className="text-[9px] uppercase tracking-[0.12em] text-zinc-500">{stat.label}</span>
            <span className="font-mono text-[11px] text-zinc-200">{stat.value}</span>
          </div>
        ))}
      </div>
      <Handle type="source" position={Position.Bottom} id="b" style={RAIL_HANDLE} />
    </div>
  );
}

function GroupNode({ data }: NodeProps<MindmapNode>) {
  const actions = useMindmapActions();
  const hover = useHover(data.tip);
  const indices = data.layerIndices ?? [];
  const barWidth = indices.length
    ? Math.max(3, Math.min(9, Math.floor((292 - (indices.length - 1)) / indices.length)))
    : 0;
  const accent = ACCENT_HEX[data.accent];
  return (
    <div
      {...hover}
      className="relative flex h-full w-full flex-col overflow-hidden rounded-xl border bg-atlas-panel/95 text-left"
      style={{
        borderColor: data.selected ? accent : '#27272a',
        boxShadow: data.selected
          ? '0 0 0 1px ' + accent + ', 0 10px 26px rgba(0,0,0,0.45)'
          : '0 8px 22px rgba(0,0,0,0.35)',
      }}
    >
      <span className="absolute inset-y-0 left-0 w-[3px]" style={{ backgroundColor: accent }} />
      <div className="flex items-start gap-2 py-1.5 pl-3 pr-2">
        <div className="min-w-0 flex-1">
          <div className="truncate text-[12px] font-medium text-zinc-100" title={data.groupName}>
            {data.groupName}
          </div>
          <div className="mt-0.5 flex items-center gap-1.5 text-[11px]">
            <span style={{ color: accent }}>{data.blockLabel}</span>
            {data.layerRange ? (
              <span className="font-mono text-zinc-500">L{data.layerRange}</span>
            ) : null}
          </div>
        </div>
        <div className="flex shrink-0 items-center gap-0.5">
          {data.expandable ? (
            <button
              type="button"
              title={data.expanded ? 'Collapse layers' : 'Expand layers'}
              aria-label={data.expanded ? 'Collapse layers' : 'Expand layers'}
              onClick={(event) => {
                event.stopPropagation();
                if (data.groupId) actions.onToggleGroup(data.groupId);
              }}
              className="rounded p-1 text-zinc-500 transition hover:bg-zinc-800 hover:text-zinc-200"
            >
              {data.expanded ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
            </button>
          ) : null}
          <button
            type="button"
            title="Inspect forward pass"
            aria-label="Inspect forward pass"
            onClick={(event) => {
              event.stopPropagation();
              if (data.groupId) actions.onInspect({ groupId: data.groupId, layerIndex: null });
            }}
            className="rounded p-1 text-zinc-500 transition hover:bg-zinc-800 hover:text-cyan-300"
          >
            <Activity className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>
      <div className="flex items-center gap-2 pl-3 pr-2 font-mono text-[10px] text-zinc-500">
        <span>{data.paramText}</span>
        {data.activeText ? <span className="text-zinc-400">{data.activeText}</span> : null}
      </div>
      {indices.length ? (
        <div className="mt-auto flex items-end gap-px pb-1.5 pl-3 pr-2">
          {indices.map((index) => (
            <span
              key={index}
              className="rounded-[1px]"
              style={{ width: barWidth, height: 5, backgroundColor: accentAlpha(data.accent, 0.85) }}
            />
          ))}
        </div>
      ) : (
        <div className="mt-auto pb-1.5" />
      )}
      <Handle type="target" position={Position.Top} id="t" style={RAIL_HANDLE} />
      <Handle type="source" position={Position.Bottom} id="b" style={RAIL_HANDLE} />
      <Handle type="source" position={Position.Bottom} id="c" style={SMALL_HANDLE} />
      <Handle type="source" position={Position.Right} id="r" style={SMALL_HANDLE} />
    </div>
  );
}

function LayerNode({ data }: NodeProps<MindmapNode>) {
  const actions = useMindmapActions();
  const hover = useHover(data.tip);
  const accent = ACCENT_HEX[data.accent];
  const groupId = data.groupId;
  return (
    <div
      {...hover}
      className="group relative flex h-full w-full items-center justify-center rounded-md border font-mono text-[10.5px] leading-none transition"
      style={{
        borderColor: data.selected ? accent : accentAlpha(data.accent, 0.4),
        backgroundColor: accentAlpha(data.accent, data.selected ? 0.3 : 0.1),
        color: data.selected ? accent : '#a1a1aa',
        boxShadow: data.selected ? '0 0 0 1px ' + accent : 'none',
      }}
    >
      L{data.layerIndex}
      {groupId ? (
        <button
          type="button"
          title="Inspect forward pass"
          aria-label="Inspect forward pass"
          onClick={(event) => {
            event.stopPropagation();
            actions.onInspect({ groupId, layerIndex: data.layerIndex ?? null });
          }}
          className="absolute left-full top-1/2 ml-[2px] -translate-y-1/2 rounded-sm bg-atlas-raised text-cyan-300 opacity-0 ring-1 ring-atlas-line transition group-hover:opacity-100 hover:text-cyan-200"
        >
          <Activity className="h-2.5 w-2.5" />
        </button>
      ) : null}
      <Handle type="target" position={Position.Top} id="t" style={SMALL_HANDLE} />
      <Handle type="source" position={Position.Bottom} id="b" style={SMALL_HANDLE} />
      <Handle type="target" position={Position.Left} id="lt" style={SMALL_HANDLE} />
      <Handle type="source" position={Position.Left} id="ls" style={SMALL_HANDLE} />
      <Handle type="target" position={Position.Right} id="rt" style={SMALL_HANDLE} />
      <Handle type="source" position={Position.Right} id="rs" style={SMALL_HANDLE} />
    </div>
  );
}

function BlockNode({ data }: NodeProps<MindmapNode>) {
  const hover = useHover(data.tip);
  const accent = ACCENT_HEX[data.accent];
  return (
    <div
      {...hover}
      className="flex h-full w-full flex-col rounded-lg border bg-atlas-panel/95 px-2.5 py-1.5 text-left"
      style={{
        borderColor: data.selected ? accentAlpha(data.accent, 0.75) : '#27272a',
        boxShadow: data.selected ? '0 0 0 1px ' + accentAlpha(data.accent, 0.55) : 'none',
      }}
    >
      <div className="flex items-center justify-between gap-2">
        <span className="text-[11px] font-semibold leading-none" style={{ color: accent }}>
          {data.blockTitle}
        </span>
        {data.blockTag ? (
          <span
            className="rounded px-1 py-[1px] text-[9px] uppercase leading-none tracking-wide"
            style={{ color: accent, backgroundColor: accentAlpha(data.accent, 0.14) }}
          >
            {data.blockTag}
          </span>
        ) : null}
      </div>
      <div className="mt-1 truncate text-[11px] leading-none text-zinc-300" title={data.blockLines?.[0]}>
        {data.blockLines?.[0]}
      </div>
      <div
        className="mt-1 truncate font-mono text-[10px] leading-none text-zinc-500"
        title={data.blockLines?.[1]}
      >
        {data.blockLines?.[1]}
      </div>
      <Handle type="target" position={Position.Left} id="l" style={SMALL_HANDLE} />
    </div>
  );
}

/** Declared outside the component so React Flow never remounts the node types. */
export const NODE_TYPES: NodeTypes = {
  atlasRoot: memo(RootNode),
  atlasGroup: memo(GroupNode),
  atlasLayer: memo(LayerNode),
  atlasBlock: memo(BlockNode),
};
