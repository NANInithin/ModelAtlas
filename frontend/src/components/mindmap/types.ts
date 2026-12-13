import type { Node } from '@xyflow/react';
import type { AccentName } from '../../lib/theme';

/** Payload of the hover tooltip (rendered outside the flow viewport). */
export type TipData = {
  title: string;
  subtitle?: string;
  /** "input -> output" tensor shapes, monospace. */
  shape?: string;
  notes?: string[];
};

/** Label / value pair used by the root stat grid. */
export type StatRow = { label: string; value: string };

export type MindmapNodeData = {
  kind: 'root' | 'group' | 'layer' | 'block';
  /** Identity of the selection this node belongs to (see selKeyFor). */
  selKey: string;
  accent: AccentName;
  tip: TipData;
  selected: boolean;
  // root
  modelName?: string;
  stats?: StatRow[];
  // group
  groupId?: string;
  groupName?: string;
  blockLabel?: string;
  layerRange?: string;
  layerIndices?: number[];
  paramText?: string;
  activeText?: string;
  expandable?: boolean;
  expanded?: boolean;
  // layer
  layerIndex?: number;
  // block
  blockTitle?: string;
  blockTag?: string;
  blockLines?: string[];
};

export type MindmapNode = Node<
  MindmapNodeData,
  'atlasRoot' | 'atlasGroup' | 'atlasLayer' | 'atlasBlock'
>;

/** What a node id means, used by the click handlers. */
export type NodeMeta = {
  kind: 'root' | 'group' | 'layer' | 'block';
  groupId?: string;
  layerIndex?: number;
};

/** Selection identity of a node: groups own "group:<id>", layers "layer:<id>:<n>". */
export function selKeyFor(groupId: string): string {
  return 'group:' + groupId;
}

export function layerSelKey(groupId: string, layerIndex: number): string {
  return 'layer:' + groupId + ':' + layerIndex;
}
