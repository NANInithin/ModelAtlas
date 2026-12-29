import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
  type MouseEvent,
} from 'react';
import {
  Background,
  BackgroundVariant,
  Controls,
  MiniMap,
  ReactFlow,
  ReactFlowProvider,
  useEdgesState,
  useNodesState,
  useReactFlow,
  type Edge,
} from '@xyflow/react';
import type { MacroMindmapProps, Selection } from './contracts';
import { MindmapActionsContext, type MindmapActions } from './mindmap/context';
import { buildGraph } from './mindmap/layout';
import { LayerMap } from './mindmap/LayerMap';
import { NODE_TYPES } from './mindmap/nodes';
import { TooltipLayer, type TipState } from './mindmap/Tooltip';
import { FullScreenButton } from './ui';
import type { MindmapNode, TipData } from './mindmap/types';
import { ACCENT_HEX } from '../lib/theme';

type ThemeVars = CSSProperties & Record<`--${string}`, string | number>;

/** Dark theme for the React Flow chrome (controls, mini map, background). */
const FLOW_THEME: ThemeVars = {
  '--xy-controls-button-background-color': '#18181b',
  '--xy-controls-button-background-color-hover': '#27272a',
  '--xy-controls-button-color': '#a1a1aa',
  '--xy-controls-button-color-hover': '#e4e4e7',
  '--xy-controls-button-border-color': '#3f3f46',
  '--xy-controls-box-shadow': 'none',
  '--xy-minimap-background-color': '#0e0e11',
  '--xy-minimap-mask-background-color': 'rgba(9,9,11,0.72)',
  '--xy-minimap-node-stroke-color': 'transparent',
  '--xy-minimap-node-stroke-width': 0,
  '--xy-background-color': '#09090b',
  '--xy-background-pattern-dots-color': '#27272a',
  '--xy-edge-stroke': '#3f3f46',
  '--xy-attribution-background-color': 'transparent',
};

function MacroMindmapView({ spec, selection, onSelect, onInspect, fullscreen, onFullscreen }: MacroMindmapProps) {
  const [expanded, setExpanded] = useState<ReadonlySet<string>>(() => new Set<string>());
  const [nodes, setNodes, onNodesChange] = useNodesState<MindmapNode>([]);
  const [edges, setEdges, onEdgesChange] = useEdgesState<Edge>([]);
  const [tip, setTip] = useState<TipState | null>(null);
  const { fitView } = useReactFlow();
  /** Last node click, used to recognise a double click (React Flow swallows dblclick). */
  const lastClick = useRef<{ id: string; at: number } | null>(null);

  const graph = useMemo(
    () => buildGraph(spec, expanded, selection),
    [spec, expanded, selection],
  );

  useEffect(() => {
    setNodes(graph.nodes);
    setEdges(graph.edges);
  }, [graph, setNodes, setEdges]);

  // A new model starts collapsed again.
  useEffect(() => {
    setExpanded((current) => (current.size ? new Set<string>() : current));
  }, [spec]);

  // Fit the whole atlas whenever the layout changes, and to the new size in full screen.
  useEffect(() => {
    const timer = window.setTimeout(() => {
      void fitView({ padding: 0.12, minZoom: 0.15, maxZoom: 1, duration: 220 });
    }, 160);
    return () => window.clearTimeout(timer);
  }, [spec, expanded, fitView, fullscreen]);

  const handleHover = useCallback((data: TipData, rect: DOMRect) => {
    setTip({ tip: data, rect });
  }, []);

  const handleHoverOut = useCallback(() => setTip(null), []);

  const handleToggleGroup = useCallback((groupId: string) => {
    setExpanded((current) => {
      const next = new Set(current);
      if (next.has(groupId)) next.delete(groupId);
      else next.add(groupId);
      return next;
    });
  }, []);

  const actions = useMemo<MindmapActions>(
    () => ({
      onHover: handleHover,
      onHoverOut: handleHoverOut,
      onSelect,
      onInspect,
      onToggleGroup: handleToggleGroup,
    }),
    [handleHover, handleHoverOut, onSelect, onInspect, handleToggleGroup],
  );

  const handleNodeClick = useCallback(
    (_event: MouseEvent, node: MindmapNode) => {
      const meta = graph.meta.get(node.id);
      if (!meta || meta.groupId === undefined) return;
      const now = Date.now();
      const previous = lastClick.current;
      const doubleClick = previous !== null && previous.id === node.id && now - previous.at < 400;
      lastClick.current = doubleClick ? null : { id: node.id, at: now };
      const selection: Selection =
        meta.kind === 'layer' && meta.layerIndex !== undefined
          ? { groupId: meta.groupId, layerIndex: meta.layerIndex }
          : { groupId: meta.groupId, layerIndex: null };
      if (doubleClick) onInspect(selection);
      else onSelect(selection);
    },
    [graph.meta, onSelect, onInspect],
  );

  const handleNodeDoubleClick = useCallback(
    (_event: MouseEvent, node: MindmapNode) => {
      const meta = graph.meta.get(node.id);
      if (!meta || meta.groupId === undefined) return;
      if (meta.kind === 'layer' && meta.layerIndex !== undefined) {
        onInspect({ groupId: meta.groupId, layerIndex: meta.layerIndex });
        return;
      }
      onInspect({ groupId: meta.groupId, layerIndex: null });
    },
    [graph.meta, onInspect],
  );

  return (
    <div className="relative flex h-full w-full flex-col overflow-hidden bg-atlas-bg">
      <MindmapActionsContext.Provider value={actions}>
        <div className="relative min-h-0 flex-1">
          <ReactFlow<MindmapNode, Edge>
            nodes={nodes}
            edges={edges}
            nodeTypes={NODE_TYPES}
            onNodesChange={onNodesChange}
            onEdgesChange={onEdgesChange}
            onNodeClick={handleNodeClick}
            onNodeDoubleClick={handleNodeDoubleClick}
            nodesDraggable={false}
            nodesConnectable={false}
            nodesFocusable={false}
            elementsSelectable={false}
            minZoom={0.12}
            maxZoom={1.8}
            fitView={false}
            style={FLOW_THEME}
          >
            <Background variant={BackgroundVariant.Dots} gap={22} size={1} color="#27272a" />
            <Controls position="bottom-left" showInteractive={false} />
            <MiniMap<MindmapNode>
              position="top-right"
              pannable
              zoomable
              ariaLabel="Architecture overview"
              nodeColor={(node) => ACCENT_HEX[node.data.accent]}
              nodeStrokeColor="transparent"
              nodeBorderRadius={2}
              nodeStrokeWidth={0}
              maskColor="rgba(9,9,11,0.72)"
              style={{ width: 168, height: 112, marginTop: fullscreen ? 0 : 48, border: '1px solid #27272a', borderRadius: 8 }}
            />
          </ReactFlow>
        </div>
        <LayerMap
          spec={spec}
          selection={selection}
          onSelect={onSelect}
          onInspect={onInspect}
          onHover={handleHover}
          onHoverOut={handleHoverOut}
        />
      </MindmapActionsContext.Provider>
      {onFullscreen && !fullscreen ? (
        <FullScreenButton onClick={onFullscreen} className="absolute right-3 top-3 z-10 shadow-sm" />
      ) : null}
      <TooltipLayer state={tip} />
    </div>
  );
}

/** Mode 1: macro mindmap of the architecture. */
export function MacroMindmap(props: MacroMindmapProps) {
  return (
    <ReactFlowProvider>
      <MacroMindmapView {...props} />
    </ReactFlowProvider>
  );
}
