import type { CSSProperties } from 'react';
import type { Edge } from '@xyflow/react';
import type { ArchitectureSpec, LayerGroup, TensorFlowStage } from '../../types';
import type { Selection } from '../contracts';
import { formatContext, formatLayerRanges, formatParams } from '../../lib/format';
import { accentForBlock, accentForFFN, BLOCK_LABEL, type AccentName } from '../../lib/theme';
import {
  layerSelKey,
  selKeyFor,
  type MindmapNode,
  type MindmapNodeData,
  type NodeMeta,
  type TipData,
} from './types';

/** Deterministic layout constants (no layout library involved). */
export const LAYOUT = {
  /** x of the vertical spine rail. */
  railX: 24,
  /** x of the node column; the rail sits 24px to its left. */
  colX: 48,
  rootW: 340,
  rootH: 100,
  groupW: 340,
  groupH: 84,
  blockW: 244,
  blockH: 58,
  blockGap: 14,
  layerW: 42,
  layerH: 22,
  layerGapX: 14,
  layerGapY: 12,
  layerCols: 12,
  vGap: 22,
  gridPad: 16,
} as const;

const BLOCK_COL_X = LAYOUT.colX + LAYOUT.groupW + 26;
const LAYER_ROW_H = LAYOUT.layerH + LAYOUT.layerGapY;

export type BlockKind = 'attention' | 'ffn' | 'norm' | 'detail';

type BlockSpec = {
  kind: BlockKind;
  title: string;
  accent: AccentName;
  tag?: string;
  lines: string[];
  tip: TipData;
};

export type Graph = {
  nodes: MindmapNode[];
  edges: Edge[];
  meta: Map<string, NodeMeta>;
};

type EdgeOptions = {
  sourceHandle?: string;
  targetHandle?: string;
  type?: string;
  animated?: boolean;
  style?: CSSProperties;
};

function stageOf(group: LayerGroup, key: string): TensorFlowStage | undefined {
  return group.tensor_flow.find((stage) => stage.key === key);
}

/** "from stage output -> to stage output" with the stage notes. */
function stagePair(
  group: LayerGroup,
  fromKey: string,
  toKey: string,
): { shape: string; notes: string[] } | null {
  const from = stageOf(group, fromKey);
  const to = stageOf(group, toKey);
  if (!from || !to) return null;
  const notes: string[] = [];
  if (from.note) notes.push(from.note);
  if (to.note) notes.push(to.note);
  return { shape: from.output_shape + ' -> ' + to.output_shape, notes };
}

/** First stage input -> last stage output of a whole group. */
function groupFlow(group: LayerGroup): { shape: string; notes: string[] } {
  const first = group.tensor_flow[0];
  const last = group.tensor_flow[group.tensor_flow.length - 1];
  if (!first || !last) return { shape: '', notes: [] };
  const notes: string[] = [];
  if (first.note) notes.push(first.note);
  if (last.note) notes.push(last.note);
  return { shape: first.input_shape + ' -> ' + last.output_shape, notes };
}

function attentionBlock(group: LayerGroup): BlockSpec {
  const attn = group.attention;
  const flow = stagePair(group, 'attn_norm', 'o_proj') ?? groupFlow(group);
  const parts: string[] = [];
  if (attn.num_heads !== null) parts.push(attn.num_heads + ' heads');
  if (attn.num_kv_heads !== null) parts.push(attn.num_kv_heads + ' kv');
  if (attn.head_dim !== null) parts.push('dim ' + attn.head_dim);
  return {
    kind: 'attention',
    title: 'Attention',
    accent: 'attention',
    tag: attn.pattern === 'none' ? undefined : attn.pattern.replace(/_/g, ' '),
    lines: [attn.type, parts.length ? parts.join(' / ') : 'no attention sub-layer'],
    tip: {
      title: 'Attention',
      subtitle: group.name,
      shape: flow.shape,
      notes: flow.notes,
    },
  };
}

function ffnBlock(group: LayerGroup): BlockSpec {
  const ffn = group.ffn;
  const flow = stagePair(group, 'ffn_norm', 'ffn_out') ?? groupFlow(group);
  const parts: string[] = [];
  if (ffn.num_experts !== null) parts.push(ffn.num_experts + ' experts');
  if (ffn.active_experts !== null) parts.push(ffn.active_experts + ' active');
  if (ffn.shared_experts) parts.push(ffn.shared_experts + ' shared');
  const width = ffn.intermediate_size !== null ? 'inter ' + ffn.intermediate_size : 'width n/a';
  return {
    kind: 'ffn',
    title: ffn.type === 'moe' ? 'MoE FFN' : 'FFN',
    accent: accentForFFN(ffn.type),
    tag: ffn.activation === 'n/a' ? undefined : ffn.activation,
    lines: [
      parts.length ? parts.join(' / ') : ffn.type === 'moe' ? 'MoE feed-forward' : 'Dense feed-forward',
      width,
    ],
    tip: {
      title: ffn.type === 'moe' ? 'MoE FFN' : 'Feed-forward',
      subtitle: group.name,
      shape: flow.shape,
      notes: flow.notes,
    },
  };
}

function normBlock(group: LayerGroup): BlockSpec {
  const norm = group.norm;
  const stage =
    stageOf(group, 'attn_norm') ?? stageOf(group, 'ffn_norm') ?? stageOf(group, 'final_norm');
  return {
    kind: 'norm',
    title: 'Norm',
    accent: 'norm',
    tag: norm.placement,
    lines: [norm.type, stage ? stage.output_shape : 'no norm stage'],
    tip: {
      title: 'Norm',
      subtitle: group.name,
      shape: stage ? stage.input_shape + ' -> ' + stage.output_shape : '',
      notes: stage && stage.note ? [stage.note] : [],
    },
  };
}

/** Embedding / vision / lm_head groups get a single detail node. */
function detailBlock(group: LayerGroup, spec: ArchitectureSpec): BlockSpec {
  const flow = groupFlow(group);
  const stages = group.tensor_flow;
  const last = stages[stages.length - 1];
  const first = stages[0];
  const vocab = spec.metrics.vocab_size;
  let line2 = group.name;
  let line3 = last ? last.output_shape : '';
  if (group.block_type === 'embedding') {
    line2 =
      vocab > 0
        ? 'vocab ' + vocab.toLocaleString('en-US') + ' x ' + spec.metrics.hidden_size
        : 'vocab not disclosed';
    line3 = first ? first.output_shape : '';
  } else if (group.block_type === 'lm_head') {
    line2 =
      vocab > 0 ? 'logits over ' + vocab.toLocaleString('en-US') + ' tokens' : 'logits over the vocabulary';
  } else {
    line2 = 'patch embed -> blocks -> projector';
  }
  return {
    kind: 'detail',
    title: BLOCK_LABEL[group.block_type],
    accent: accentForBlock(group.block_type),
    tag: group.repeat > 1 ? 'x' + group.repeat : undefined,
    lines: [line2, line3],
    tip: {
      title: BLOCK_LABEL[group.block_type],
      subtitle: group.name,
      shape: flow.shape,
      notes: flow.notes,
    },
  };
}

function blocksFor(group: LayerGroup, spec: ArchitectureSpec): BlockSpec[] {
  if (group.layer_indices.length === 0) return [detailBlock(group, spec)];
  return [attentionBlock(group), ffnBlock(group), normBlock(group)];
}

function rootNode(spec: ArchitectureSpec): MindmapNode {
  const metrics = spec.metrics;
  const embedding = spec.layer_groups.find((group) => group.block_type === 'embedding');
  const embedStage = embedding ? embedding.tensor_flow[0] : undefined;
  const data: MindmapNodeData = {
    kind: 'root',
    selKey: 'root',
    accent: 'attention',
    selected: false,
    modelName: spec.model_name,
    stats: [
      { label: 'Total', value: formatParams(metrics.total_params) },
      { label: 'Active', value: formatParams(metrics.active_params) },
      { label: 'Layers', value: String(metrics.num_layers) },
      { label: 'Context', value: formatContext(metrics.context_length) },
    ],
    tip: {
      title: spec.model_name,
      subtitle: spec.source.model_id ?? spec.source.title ?? undefined,
      shape: embedStage ? embedStage.input_shape + ' -> ' + embedStage.output_shape : '',
      notes: [
        'hidden ' + metrics.hidden_size,
        metrics.dtype ? 'dtype ' + metrics.dtype : '',
        metrics.params_source,
      ].filter(Boolean),
    },
  };
  return {
    id: 'root',
    type: 'atlasRoot',
    position: { x: LAYOUT.colX, y: 0 },
    data,
    width: LAYOUT.rootW,
    height: LAYOUT.rootH,
    style: { width: LAYOUT.rootW, height: LAYOUT.rootH },
    draggable: false,
    selectable: false,
    connectable: false,
    deletable: false,
  };
}

function groupNode(group: LayerGroup, y: number, expanded: boolean, selected: boolean): MindmapNode {
  const accent = accentForBlock(group.block_type);
  const flow = groupFlow(group);
  const data: MindmapNodeData = {
    kind: 'group',
    selKey: selKeyFor(group.id),
    accent,
    selected,
    groupId: group.id,
    groupName: group.name,
    blockLabel: BLOCK_LABEL[group.block_type],
    layerRange: formatLayerRanges(group.layer_indices),
    layerIndices: group.layer_indices,
    paramText: group.param_count > 0 ? formatParams(group.param_count) : 'not disclosed',
    activeText:
      group.active_param_count > 0 && group.active_param_count !== group.param_count
        ? formatParams(group.active_param_count) + ' active'
        : '',
    expandable: group.layer_indices.length > 0,
    expanded,
    tip: {
      title: group.name,
      subtitle: BLOCK_LABEL[group.block_type],
      shape: flow.shape,
      notes: flow.notes,
    },
  };
  return {
    id: 'g:' + group.id,
    type: 'atlasGroup',
    position: { x: LAYOUT.colX, y },
    data,
    width: LAYOUT.groupW,
    height: LAYOUT.groupH,
    style: { width: LAYOUT.groupW, height: LAYOUT.groupH },
    draggable: false,
    selectable: false,
    connectable: false,
    deletable: false,
  };
}

function layerNode(
  group: LayerGroup,
  layerIndex: number,
  x: number,
  y: number,
  selected: boolean,
): MindmapNode {
  const accent = accentForBlock(group.block_type);
  const flow = groupFlow(group);
  const data: MindmapNodeData = {
    kind: 'layer',
    selKey: layerSelKey(group.id, layerIndex),
    accent,
    selected,
    groupId: group.id,
    groupName: group.name,
    layerIndex,
    tip: {
      title: 'Layer ' + layerIndex,
      subtitle: group.name,
      shape: flow.shape,
      notes: flow.notes,
    },
  };
  return {
    id: 'l:' + group.id + ':' + layerIndex,
    type: 'atlasLayer',
    position: { x, y },
    data,
    width: LAYOUT.layerW,
    height: LAYOUT.layerH,
    style: { width: LAYOUT.layerW, height: LAYOUT.layerH },
    draggable: false,
    selectable: false,
    connectable: false,
    deletable: false,
  };
}

function blockNode(
  group: LayerGroup,
  block: BlockSpec,
  x: number,
  y: number,
  selected: boolean,
): MindmapNode {
  const data: MindmapNodeData = {
    kind: 'block',
    selKey: selKeyFor(group.id),
    accent: block.accent,
    selected,
    groupId: group.id,
    groupName: group.name,
    blockTitle: block.title,
    blockTag: block.tag,
    blockLines: block.lines,
    tip: block.tip,
  };
  return {
    id: 'b:' + group.id + ':' + block.kind,
    type: 'atlasBlock',
    position: { x, y },
    data,
    width: LAYOUT.blockW,
    height: LAYOUT.blockH,
    style: { width: LAYOUT.blockW, height: LAYOUT.blockH },
    draggable: false,
    selectable: false,
    connectable: false,
    deletable: false,
  };
}

function edge(id: string, source: string, target: string, options: EdgeOptions): Edge {
  return { id, source, target, type: 'smoothstep', ...options };
}

/** Builds the whole macro graph: spine, groups, layer grid and sub-block nodes. */
export function buildGraph(
  spec: ArchitectureSpec,
  expanded: ReadonlySet<string>,
  selection: Selection | null,
): Graph {
  const nodes: MindmapNode[] = [];
  const edges: Edge[] = [];
  const meta = new Map<string, NodeMeta>();

  const selectedKey =
    selection === null
      ? null
      : selection.layerIndex === null
        ? 'group:' + selection.groupId
        : 'layer:' + selection.groupId + ':' + selection.layerIndex;
  const isSelected = (key: string) => selectedKey !== null && selectedKey === key;

  const root = rootNode(spec);
  nodes.push(root);
  meta.set(root.id, { kind: 'root' });

  const groups = spec.layer_groups;
  let y = LAYOUT.rootH + LAYOUT.vGap;

  groups.forEach((group, groupIndex) => {
    const groupId = group.id;
    const isExpanded = expanded.has(groupId) && group.layer_indices.length > 0;
    const blocks = blocksFor(group, spec);
    const blocksHeight = LAYOUT.blockH;
    let rowHeight = Math.max(LAYOUT.groupH, blocksHeight);

    const gNode = groupNode(group, y, isExpanded, isSelected(selKeyFor(groupId)));
    nodes.push(gNode);
    meta.set(gNode.id, { kind: 'group', groupId });

    if (groupIndex === 0) {
      edges.push(
        edge('e:root-' + groupId, 'root', gNode.id, {
          sourceHandle: 'b',
          targetHandle: 't',
          animated: true,
          style: { stroke: '#3f3f46', strokeWidth: 1.5 },
        }),
      );
    }

    blocks.forEach((block, index) => {
      const bNode = blockNode(
        group,
        block,
        BLOCK_COL_X + index * (LAYOUT.blockW + LAYOUT.blockGap),
        y + (rowHeight - blocksHeight) / 2,
        isSelected(selKeyFor(groupId)),
      );
      nodes.push(bNode);
      meta.set(bNode.id, { kind: 'block', groupId });
      edges.push(
        edge('e:b-' + groupId + '-' + block.kind, gNode.id, bNode.id, {
          sourceHandle: 'r',
          targetHandle: 'l',
          type: 'straight',
          style: { stroke: '#3f3f46', strokeWidth: 1, opacity: 0.8 },
        }),
      );
    });

    const layerIds: string[] = [];
    const layerPositions: { col: number; row: number }[] = [];
    if (isExpanded) {
      const count = group.layer_indices.length;
      const gridTop = y + rowHeight + LAYOUT.gridPad;
      const rows = Math.ceil(count / LAYOUT.layerCols);
      group.layer_indices.forEach((layerIndex, i) => {
        const row = Math.floor(i / LAYOUT.layerCols);
        const pos = i % LAYOUT.layerCols;
        const inRow = Math.min(LAYOUT.layerCols, count - row * LAYOUT.layerCols);
        const col = row % 2 === 0 ? pos : inRow - 1 - pos;
        const lNode = layerNode(
          group,
          layerIndex,
          LAYOUT.colX + col * (LAYOUT.layerW + LAYOUT.layerGapX),
          gridTop + row * LAYER_ROW_H,
          isSelected(layerSelKey(groupId, layerIndex)),
        );
        nodes.push(lNode);
        meta.set(lNode.id, { kind: 'layer', groupId, layerIndex });
        layerIds.push(lNode.id);
        layerPositions.push({ col, row });
      });

      edges.push(
        edge('e:g-' + groupId + '-first-layer', gNode.id, layerIds[0], {
          sourceHandle: 'c',
          targetHandle: 't',
          type: 'straight',
          style: { stroke: '#3f3f46', strokeWidth: 1, opacity: 0.75 },
        }),
      );
      for (let i = 0; i + 1 < layerIds.length; i += 1) {
        const here = layerPositions[i];
        const next = layerPositions[i + 1];
        const sameRow = here.row === next.row;
        const toRight = next.col > here.col;
        edges.push(
          edge('e:l-' + groupId + '-' + i, layerIds[i], layerIds[i + 1], {
            sourceHandle: sameRow ? (toRight ? 'rs' : 'ls') : 'b',
            targetHandle: sameRow ? (toRight ? 'lt' : 'rt') : 't',
            type: sameRow ? 'straight' : 'smoothstep',
            style: { stroke: '#5f5f6b', strokeWidth: 1.25, opacity: 0.85 },
          }),
        );
      }
      rowHeight += LAYOUT.gridPad + rows * LAYER_ROW_H;
    }

    const nextGroup = groups[groupIndex + 1];
    if (nextGroup) {
      const source = isExpanded && layerIds.length ? layerIds[layerIds.length - 1] : gNode.id;
      edges.push(
        edge('e:spine-' + groupId + '-' + nextGroup.id, source, 'g:' + nextGroup.id, {
          sourceHandle: isExpanded && layerIds.length ? 'b' : 'b',
          targetHandle: 't',
          animated: true,
          style: { stroke: '#3f3f46', strokeWidth: 1.5 },
        }),
      );
    }

    y += rowHeight + LAYOUT.vGap;
  });

  return { nodes, edges, meta };
}
