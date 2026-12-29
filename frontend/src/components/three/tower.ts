/**
 * The whole model as a tower: one floor per transformer layer, an embedding
 * plinth, an LM-head cap, the residual stream as a column through the middle
 * and the KV cache as a column that grows with the context length.
 *
 * Every dimension comes from the spec: the footprint from hidden_size, each
 * floor's thickness from its parameters, the KV column from
 * kv_cache_bytes_per_token.  Nothing here is decorative maths.
 *
 * A floor shows what kind of layer it is.  Its two bands are the attention
 * and feed-forward sub-layers, as tall as their share of the layer's
 * parameters.  Inside a band, the part one token reads is a bright core and
 * what it skips are dim flanks: a dense layer is all core, a mixture of
 * experts is mostly flanks.  A thin line under the floor shows how far its
 * attention reaches.
 */

import * as THREE from 'three';
import type { ArchitectureSpec, BlockType, LayerGroup } from '../../types';
import type { Selection } from '../contracts';
import { formatBytes, formatParams } from '../../lib/format';
import { BLOCK_LABEL, accentForBlock, accentForFFN, type AccentName } from '../../lib/theme';
import type { LabelItem, SceneContent, Tick } from './engine';
import { accentColor } from './palette';

/** How far a layer's attention reaches. */
export type Reach = 'full' | 'window' | 'sparse' | 'none';

export interface TowerFloor {
  groupId: string;
  blockType: BlockType;
  layerIndex: number;
  /** Centre height of the floor. */
  y: number;
  thickness: number;
  /** Parameters of this one layer in its attention and feed-forward sub-layers, and the ones a token reads in each. */
  attention: number;
  attentionActive: number;
  ffn: number;
  ffnActive: number;
  accent: AccentName;
  /** Colour of the feed-forward band: violet for a mixture of experts, emerald for a dense MLP. */
  ffnAccent: AccentName;
  reach: Reach;
  /** Window of a sliding-window layer, in tokens. */
  windowSize: number | null;
}

interface Plate {
  y: number;
  thickness: number;
  side: number;
  params: number;
  label: string;
}

interface Wing {
  x: number;
  side: number;
  thickness: number;
  gap: number;
  floors: number;
  y0: number;
  label: string;
}

export interface TowerLayout {
  floors: TowerFloor[];
  /** Side of a transformer floor, in world units. */
  footprint: number;
  /** Bottom of the plinth to the top of the cap. */
  height: number;
  embed: Plate;
  head: Plate;
  vision: Wing | null;
  kvBytesPerToken: number;
  maxContext: number;
}

export interface TowerOptions {
  name: string;
  selection: Selection | null;
  /** Tokens held in the KV cache. */
  contextTokens: number;
  /** Shift the whole tower along x (two towers side by side). */
  offsetX?: number;
  /** Marks the pick data, so a second tower can be told apart from the first. */
  tag?: string;
  /** Put the KV column on the left and the layer numbers on the right. */
  mirror?: boolean;
  /** How many layer numbers to draw (12 by default). */
  labelTicks?: number;
  /** Shorter labels, for a tower that shares the view with another one. */
  compact?: boolean;
  /** False leaves out the lines that show how far each layer's attention reaches. */
  reach?: boolean;
  reducedMotion?: boolean;
  /** Called with the token packet's height while a journey plays. */
  onJourneyY?: (y: number) => void;
}

/** Which floors a token's journey presents: every floor, or the first of every kind of layer. */
export type JourneyStops = 'every' | 'kinds';

export interface TowerModel {
  content: SceneContent;
  floors: TowerFloor[];
  /** World-space centre of a layer's floor. */
  floorPosition(layerIndex: number): THREE.Vector3 | null;
  setSelected(selection: Selection | null): void;
  setHovered(layerIndex: number | null): void;
  setContextTokens(tokens: number): void;
  /**
   * Send one token up the residual stream; onLayer fires as it enters each
   * floor it presents.  With 'kinds' it presents the first layer of every
   * kind of layer and runs over the rest.
   */
  playJourney(onLayer: (layer: number | null) => void, stops?: JourneyStops): void;
  stopJourney(): void;
}

const PLINTH = 0.34;
const FLOOR_GAP = 0.12;
const FOOTPRINT_K = 0.1;
const PLATE_SCALE = 1.3;
const WHITE = new THREE.Color('#ffffff');
/** Smallest share of a floor given to its smaller band, so that both stay visible. */
const MIN_BAND = 0.15;
/** Dashes of a sparse layer's reach line, and the narrowest a window's line may be drawn. */
const DASHES = 5;
const MIN_WINDOW = 0.1;
/** Seconds a token waits on a layer it presents, and at the two ends of the tower. */
const JOURNEY_DWELL = 1.6;
const JOURNEY_START = 0.6;
const JOURNEY_END = 0.5;

/** One leg of a journey that stops: the run to a floor, then the wait on it. */
interface JourneyLeg {
  /** Where the run starts and ends, in floors from the bottom (a whole number is a floor's lower edge). */
  from: number;
  to: number;
  /** Seconds the run takes, and seconds the token then waits. */
  seconds: number;
  dwell: number;
  /** Floor the token presents when it arrives, if it presents one. */
  stop: number | null;
}

type Journey =
  | { kind: 'every'; progress: number; last: number; onLayer: (layer: number | null) => void }
  | { kind: 'stops'; legs: JourneyLeg[]; leg: number; time: number; arrived: boolean; last: number; onLayer: (layer: number | null) => void };

/** Parameters of one layer in its two sub-layers, and the ones a token reads in each. */
export function floorBreakdown(group: LayerGroup): { attention: number; attentionActive: number; ffn: number; ffnActive: number } {
  const sum = (roles: string[], active: boolean): number =>
    group.weights.reduce((total, weight) => (roles.includes(weight.role) ? total + weight.params * (active ? weight.active_count : weight.count) : total), 0);
  // The norms of a block sit with its attention.
  return {
    attention: sum(['attention', 'norm'], false),
    attentionActive: sum(['attention', 'norm'], true),
    ffn: sum(['ffn', 'router'], false),
    ffnActive: sum(['ffn', 'router'], true),
  };
}

function reachOf(group: LayerGroup): { reach: Reach; windowSize: number | null } {
  switch (group.attention.pattern) {
    case 'sliding_window':
      return { reach: 'window', windowSize: group.attention.window_size };
    case 'sparse':
      return { reach: 'sparse', windowSize: null };
    case 'linear':
    case 'none':
      return { reach: 'none', windowSize: null };
    default:
      return { reach: 'full', windowSize: null };
  }
}

/** Tooltip lines on how a layer's parameters split, and how far its attention reaches. */
export function floorSummary(group: LayerGroup): string[] {
  const parts = floorBreakdown(group);
  const total = parts.attention + parts.ffn;
  if (total <= 0) return [];
  const percent = (value: number): string => Math.round((100 * value) / total) + '%';
  const lines = ['Attention ' + percent(parts.attention) + ' · feed-forward ' + percent(parts.ffn) + ' of the layer'];
  const active = parts.attentionActive + parts.ffnActive;
  if (active < total) lines.push('One token reads ' + percent(active) + ' of the layer');
  const { reach, windowSize } = reachOf(group);
  if (reach === 'window') lines.push('Attention: sliding window' + (windowSize ? ' of ' + windowSize.toLocaleString('en-US') + ' tokens' : ''));
  else if (reach === 'sparse') lines.push('Attention: sparse, picks its keys per token');
  else if (reach === 'none') lines.push('Attention: linear, no per-token cache');
  else lines.push('Attention: the whole context');
  return lines;
}

/** Normalisation shared by every tower that is drawn together. */
export function towerScale(specs: ArchitectureSpec[]): { maxParams: number } {
  let maxParams = 1;
  for (const spec of specs) {
    for (const group of spec.layer_groups) {
      if (group.layer_indices.length && group.repeat > 0) {
        maxParams = Math.max(maxParams, group.param_count / group.repeat);
      }
    }
  }
  return { maxParams };
}

export function layoutTower(spec: ArchitectureSpec, scale: { maxParams: number }): TowerLayout {
  const metrics = spec.metrics;
  const footprint = FOOTPRINT_K * Math.sqrt(Math.max(metrics.hidden_size, 64));
  const plateSide = footprint * PLATE_SCALE;
  const groups = [...spec.layer_groups].sort(
    (a, b) => (a.layer_indices[0] ?? -1) - (b.layer_indices[0] ?? -1),
  );

  const floors: TowerFloor[] = [];
  for (const group of groups) {
    if (!group.layer_indices.length) continue;
    const params = group.repeat > 0 ? group.param_count / group.repeat : 0;
    const thickness = 0.18 + 0.42 * Math.sqrt(params / scale.maxParams);
    const { reach, windowSize } = reachOf(group);
    for (const layerIndex of group.layer_indices) {
      floors.push({
        groupId: group.id,
        blockType: group.block_type,
        layerIndex,
        y: 0,
        thickness,
        ...floorBreakdown(group),
        accent: accentForBlock(group.block_type),
        ffnAccent: accentForFFN(group.ffn.type),
        reach,
        windowSize,
      });
    }
  }
  // Floors stand in layer order: a model's kinds of layer can interleave (it
  // may alternate two of them), and a floor is a layer, not a group.
  floors.sort((a, b) => a.layerIndex - b.layerIndex);
  let y = PLINTH + FLOOR_GAP;
  for (const floor of floors) {
    floor.y = y + floor.thickness / 2;
    y += floor.thickness + FLOOR_GAP;
  }
  const stackTop = y - FLOOR_GAP;

  const embedGroup = groups.find((group) => group.block_type === 'embedding');
  const headGroup = groups.find((group) => group.block_type === 'lm_head');
  const visionGroup = groups.find((group) => group.block_type === 'vision_encoder');
  const side = plateSide / 2;

  return {
    floors,
    footprint,
    height: stackTop + PLINTH,
    embed: {
      y: PLINTH / 2,
      thickness: PLINTH,
      side: plateSide,
      params: embedGroup?.param_count ?? 0,
      label: embedGroup ? 'Embedding' + (embedGroup.param_count ? ' · ' + formatParams(embedGroup.param_count) : '') : '',
    },
    head: {
      y: stackTop + PLINTH / 2,
      thickness: PLINTH,
      side: plateSide,
      params: headGroup?.param_count ?? 0,
      label: headGroup ? 'LM head' + (headGroup.param_count ? ' · ' + formatParams(headGroup.param_count) : '') : '',
    },
    vision: visionGroup
      ? {
          // Beyond the KV column (0.9 + 0.32 footprint from the plate), on the
          // side away from the layer numbers.
          x: side + 1.8 + footprint * 0.595,
          side: footprint * 0.55,
          thickness: 0.2,
          gap: 0.1,
          floors: Math.max(1, visionGroup.repeat),
          y0: PLINTH + 0.2,
          label: visionGroup.name,
        }
      : null,
    kvBytesPerToken: metrics.kv_cache_bytes_per_token,
    maxContext: Math.max(metrics.context_length, 1),
  };
}

/** One box of a floor: a band, or the core or a flank of a band. */
interface FloorBox {
  /** Index of the floor in the layout. */
  floor: number;
  /** Centre along x, relative to the tower's axis. */
  x: number;
  y: number;
  w: number;
  h: number;
  accent: AccentName;
  /** True for the part of the band one token reads. */
  read: boolean;
}

/**
 * The boxes of every floor: an attention band below a feed-forward band, and
 * inside each band a core as wide as the square root of the share one token
 * reads, flanked by what it skips.  The area of the core is that share.
 */
function floorBoxes(layout: TowerLayout): FloorBox[] {
  const f = layout.footprint;
  const boxes: FloorBox[] = [];
  layout.floors.forEach((floor, index) => {
    const total = floor.attention + floor.ffn;
    const bottom = floor.y - floor.thickness / 2;
    if (total <= 0) {
      // No breakdown of the weights: one box in the block's colour.
      boxes.push({ floor: index, x: 0, y: floor.y, w: f, h: floor.thickness, accent: floor.accent, read: true });
      return;
    }
    const both = floor.attention > 0 && floor.ffn > 0;
    const share = both ? Math.min(1 - MIN_BAND, Math.max(MIN_BAND, floor.attention / total)) : floor.attention > 0 ? 1 : 0;
    const bands: [number, number, number, number, AccentName][] = [
      [bottom, floor.thickness * share, floor.attention, floor.attentionActive, 'attention'],
      [bottom + floor.thickness * share, floor.thickness * (1 - share), floor.ffn, floor.ffnActive, floor.ffnAccent],
    ];
    for (const [y0, h, params, active, accent] of bands) {
      if (params <= 0) continue;
      const y = y0 + h / 2;
      const core = f * Math.sqrt(Math.min(1, active / params));
      if (core >= f - 1e-6) {
        boxes.push({ floor: index, x: 0, y, w: f, h, accent, read: true });
        continue;
      }
      const flank = (f - core) / 2;
      boxes.push({ floor: index, x: 0, y, w: core, h, accent, read: true });
      boxes.push({ floor: index, x: -(f + core) / 4, y, w: flank, h, accent, read: false });
      boxes.push({ floor: index, x: (f + core) / 4, y, w: flank, h, accent, read: false });
    }
  });
  return boxes;
}

export function buildTower(layout: TowerLayout, options: TowerOptions): TowerModel {
  const offsetX = options.offsetX ?? 0;
  const root = new THREE.Group();
  const labels: LabelItem[] = [];
  const pickables: THREE.Object3D[] = [];
  const f = layout.footprint;
  const plateSide = f * PLATE_SCALE;
  const half = plateSide / 2;
  // Side of the tower the KV column stands on: right, or left when mirrored.
  const sx = options.mirror ? -1 : 1;
  const compact = options.compact ?? false;

  const box = new THREE.BoxGeometry(1, 1, 1);
  const matrix = new THREE.Matrix4();
  const position = new THREE.Vector3();
  const quaternion = new THREE.Quaternion();
  const size = new THREE.Vector3();

  // --- transformer floors ------------------------------------------------
  const floorMaterial = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    roughness: 0.6,
    metalness: 0.05,
    transparent: true,
    opacity: 0.9,
  });
  const parts = floorBoxes(layout);
  const floors = new THREE.InstancedMesh(box, floorMaterial, parts.length);
  parts.forEach((part, index) => {
    matrix.compose(position.set(offsetX + part.x, part.y, 0), quaternion, size.set(part.w, part.h, f));
    floors.setMatrixAt(index, matrix);
  });
  floors.instanceMatrix.needsUpdate = true;
  floors.computeBoundingBox();
  floors.computeBoundingSphere();
  floors.userData.pick = {
    kind: 'layer',
    tag: options.tag ?? null,
    // One entry per box, so that a hit on any part of a floor names its layer.
    layers: parts.map((part) => ({ groupId: layout.floors[part.floor].groupId, layerIndex: layout.floors[part.floor].layerIndex })),
  };
  root.add(floors);
  pickables.push(floors);

  const base = new THREE.Color();
  let selectedIndex: number | null = null;
  let hoveredIndex: number | null = null;
  const paintFloors = (): void => {
    parts.forEach((part, index) => {
      base.copy(accentColor(part.accent)).multiplyScalar(part.read ? 0.62 : 0.2);
      if (part.floor === selectedIndex) base.lerp(WHITE, part.read ? 0.4 : 0.25);
      else if (part.floor === hoveredIndex) base.lerp(WHITE, part.read ? 0.18 : 0.1);
      floors.setColorAt(index, base);
    });
    if (floors.instanceColor) floors.instanceColor.needsUpdate = true;
  };

  // --- how far each layer's attention reaches -----------------------------
  // A line under the floor, along its front edge: the whole width for full
  // attention, a line as wide as the window's share of the context for a
  // sliding window, dashes for sparse attention, and nothing for linear
  // attention, which keeps no per-token cache.
  if (options.reach !== false) {
    const lines = new THREE.InstancedMesh(box, new THREE.MeshBasicMaterial({ color: 0xe4e4e7 }), layout.floors.length * DASHES);
    const dash = f / (2 * DASHES - 1);
    // The tower is drawn as tall as the view is, so a fraction of its height
    // keeps the line about a pixel tall however many floors share that height.
    const lineHeight = Math.max(0.03, layout.height / 260);
    layout.floors.forEach((floor, index) => {
      // Hanging from the floor's bottom edge, so that it never covers the attention band.
      const y = floor.y - floor.thickness / 2 - lineHeight / 2;
      // One line for full attention or a window; a dash per instance for sparse attention.
      const solid =
        floor.reach === 'full'
          ? f
          : floor.reach === 'window'
            ? Math.min(f, Math.max(f * MIN_WINDOW, (f * (floor.windowSize ?? 0)) / layout.maxContext))
            : 0;
      for (let i = 0; i < DASHES; i += 1) {
        let x = 0;
        let w = 0;
        if (floor.reach === 'sparse') {
          w = dash;
          x = -f / 2 + (2 * i + 0.5) * dash;
        } else if (i === 0) {
          w = solid;
        }
        matrix.compose(position.set(offsetX + x, y, f / 2 + 0.02), quaternion, size.set(w, lineHeight, 0.03));
        lines.setMatrixAt(index * DASHES + i, matrix);
      }
    });
    lines.instanceMatrix.needsUpdate = true;
    lines.computeBoundingBox();
    lines.computeBoundingSphere();
    root.add(lines);
  }

  // --- embedding plinth and LM-head cap ---------------------------------
  const addPlate = (plate: Plate, accent: AccentName, groupId: string): void => {
    const mesh = new THREE.Mesh(
      box,
      new THREE.MeshStandardMaterial({
        color: accentColor(accent).multiplyScalar(0.5),
        roughness: 0.7,
        metalness: 0.05,
        transparent: true,
        opacity: 0.92,
      }),
    );
    mesh.position.set(offsetX, plate.y, 0);
    mesh.scale.set(plate.side, plate.thickness, plate.side);
    mesh.userData.pick = { kind: 'group', groupId, tag: options.tag ?? null };
    root.add(mesh);
    pickables.push(mesh);
    if (plate.label) {
      // The cap is labelled on the side of the layer numbers, like the floors;
      // the plinth on the other side, clear of the KV column behind it.  Each
      // label ends at the plate's edge, so that it never covers the plate.
      const cap = plate === layout.head;
      labels.push({
        text: compact ? plate.label.split(' · ')[0] : plate.label,
        position: cap
          ? new THREE.Vector3(offsetX - sx * (half + 0.45), plate.y, half)
          : new THREE.Vector3(offsetX + sx * (half + 0.45), plate.y, half),
        align: (cap ? sx > 0 : sx < 0) ? 'right' : 'left',
      });
    }
  };
  addPlate(layout.embed, 'norm', 'embedding');
  addPlate(layout.head, 'norm', 'lm_head');

  // --- vision encoder wing ----------------------------------------------
  if (layout.vision) {
    const wing = layout.vision;
    const mesh = new THREE.InstancedMesh(
      box,
      new THREE.MeshStandardMaterial({ color: accentColor('vision').multiplyScalar(0.6), roughness: 0.6, metalness: 0.05 }),
      wing.floors,
    );
    for (let i = 0; i < wing.floors; i += 1) {
      const y = wing.y0 + i * (wing.thickness + wing.gap) + wing.thickness / 2;
      matrix.compose(position.set(offsetX + sx * wing.x, y, 0), quaternion, size.set(wing.side, wing.thickness, wing.side));
      mesh.setMatrixAt(i, matrix);
    }
    mesh.instanceMatrix.needsUpdate = true;
    mesh.computeBoundingBox();
    mesh.computeBoundingSphere();
    mesh.userData.pick = { kind: 'group', groupId: 'vision_encoder', tag: options.tag ?? null };
    root.add(mesh);
    pickables.push(mesh);
    const top = wing.y0 + wing.floors * (wing.thickness + wing.gap);
    labels.push({ text: wing.label, position: new THREE.Vector3(offsetX + sx * wing.x, top + 0.35, 0) });
  }

  // --- residual stream ---------------------------------------------------
  const stream = new THREE.Mesh(
    new THREE.BoxGeometry(0.16, layout.height, 0.16),
    new THREE.MeshBasicMaterial({ color: 0xa5f3fc, transparent: true, opacity: 0.6 }),
  );
  stream.position.set(offsetX, layout.height / 2, 0);
  root.add(stream);

  // --- KV cache column ---------------------------------------------------
  const kvSide = f * 0.32;
  const kvX = sx * (half + 0.9 + kvSide / 2);
  const kv = new THREE.InstancedMesh(
    box,
    new THREE.MeshBasicMaterial({ color: 0x22d3ee, transparent: true, opacity: 0.38 }),
    layout.floors.length,
  );
  kv.userData.pick = { kind: 'kv', tag: options.tag ?? null };
  root.add(kv);
  pickables.push(kv);
  const kvLabel: LabelItem = {
    text: '',
    position: new THREE.Vector3(offsetX + kvX + sx * (kvSide / 2 + 0.25), layout.height - 0.1, 0),
    align: sx > 0 ? 'left' : 'right',
  };
  labels.push(kvLabel);
  const setContextTokens = (tokens: number): void => {
    const fraction = Math.min(1, Math.max(0.02, tokens / layout.maxContext));
    layout.floors.forEach((floor, index) => {
      const thickness = Math.max(0.03, floor.thickness * fraction);
      matrix.compose(position.set(offsetX + kvX, floor.y, 0), quaternion, size.set(kvSide, thickness, kvSide));
      kv.setMatrixAt(index, matrix);
    });
    kv.instanceMatrix.needsUpdate = true;
    kv.computeBoundingBox();
    kv.computeBoundingSphere();
    kvLabel.text =
      'KV cache · ' +
      formatBytes(layout.kvBytesPerToken * tokens) +
      (compact ? '' : ' @ ' + tokens.toLocaleString('en-US') + ' tok');
  };
  setContextTokens(options.contextTokens);

  // --- selection outline and journey packet ------------------------------
  const outline = new THREE.LineSegments(
    new THREE.EdgesGeometry(box),
    new THREE.LineBasicMaterial({ color: 0xfafafa }),
  );
  outline.visible = false;
  root.add(outline);

  const packet = new THREE.Mesh(
    new THREE.SphereGeometry(0.2, 20, 14),
    new THREE.MeshBasicMaterial({ color: 0xffffff }),
  );
  packet.visible = false;
  root.add(packet);

  // --- labels ------------------------------------------------------------
  labels.push({
    text: options.name,
    position: new THREE.Vector3(offsetX, layout.height + 2, 0),
    className: 'text-[11px] ring-zinc-700',
    color: '#f4f4f5',
  });
  const tick = Math.max(1, Math.ceil(layout.floors.length / (options.labelTicks ?? 12)));
  // Each group is named on its middle floor, clear of the title above and the
  // plinth below; that floor carries no layer number.  Groups whose floors
  // interleave have no middle of their own: they are named around the tower's
  // instead, far enough apart to stay readable (the tower is drawn as tall as
  // the view is, so a share of its height is a share of the view).
  const spans = new Map<string, number[]>();
  layout.floors.forEach((floor, index) => {
    const span = spans.get(floor.groupId) ?? [];
    span.push(index);
    spans.set(floor.groupId, span);
  });
  const nameOf = (floor: TowerFloor, count: number): string => (compact ? BLOCK_LABEL[floor.blockType].split(' ')[0] : BLOCK_LABEL[floor.blockType]) + ' ×' + count;
  const interleaved = [...spans.values()].filter((span) => span[span.length - 1] - span[0] + 1 !== span.length);
  interleaved.forEach((span, order) => {
    const floor = layout.floors[span[0]];
    labels.push({
      text: nameOf(floor, span.length),
      position: new THREE.Vector3(offsetX, layout.height * (0.5 + (order - (interleaved.length - 1) / 2) * 0.12), half + 0.4),
      color: '#' + accentColor(floor.accent).getHexString(),
    });
  });
  const named = new Set<number>();
  for (const span of spans.values()) {
    if (span[span.length - 1] - span[0] + 1 !== span.length) continue;
    const index = span[Math.floor(span.length / 2)];
    const floor = layout.floors[index];
    named.add(index);
    labels.push({
      text: nameOf(floor, span.length),
      position: new THREE.Vector3(offsetX, floor.y, half + 0.4),
      color: '#' + accentColor(floor.accent).getHexString(),
    });
  }
  layout.floors.forEach((floor, index) => {
    if (index % tick !== 0 || named.has(index)) return;
    labels.push({ text: 'L' + floor.layerIndex, position: new THREE.Vector3(offsetX - sx * (half + 0.45), floor.y, half) });
  });

  // --- journey: one token up the residual stream -------------------------
  let journey: Journey | null = null;
  const duration = Math.min(10, Math.max(4, layout.floors.length * 0.12));
  /** Put the token at a height given in floors from the bottom; returns the floor it is in. */
  const place = (p: number): number => {
    const at = Math.min(Math.max(p, 0), layout.floors.length - 0.001);
    const index = Math.floor(at);
    const floor = layout.floors[index];
    const y = floor.y - floor.thickness / 2 + (at - index) * floor.thickness;
    packet.position.set(offsetX, y, 0);
    packet.visible = true;
    options.onJourneyY?.(y);
    return index;
  };
  /**
   * The legs of a journey that presents the first layer of every kind of
   * layer: a run to it, a wait on it, and a quick run over the layers of the
   * same kind.  A model of a hundred identical layers is presented once.
   */
  const stopLegs = (): JourneyLeg[] => {
    const run = (distance: number): number => Math.min(0.8, 0.35 + 0.012 * distance);
    // The token waits at the embedding before it sets off, so a recording opens on the whole tower.
    const legs: JourneyLeg[] = [{ from: 0, to: 0, seconds: 0, dwell: JOURNEY_START, stop: null }];
    const seen = new Set<string>();
    let from = 0;
    layout.floors.forEach((floor, index) => {
      if (seen.has(floor.groupId)) return;
      seen.add(floor.groupId);
      const to = index + 0.5;
      legs.push({ from, to, seconds: run(to - from), dwell: JOURNEY_DWELL, stop: index });
      from = to;
    });
    const top = layout.floors.length - 0.001;
    legs.push({ from, to: top, seconds: run(top - from), dwell: JOURNEY_END, stop: null });
    return legs;
  };
  const stopJourney = (): void => {
    if (!journey) return;
    journey.onLayer(null);
    journey = null;
    packet.visible = false;
    paintFloors();
  };
  const tickStops = (state: Extract<Journey, { kind: 'stops' }>, dt: number): void => {
    state.time += dt;
    for (;;) {
      const leg = state.legs[state.leg];
      if (!leg) {
        stopJourney();
        return;
      }
      if (!state.arrived && state.time >= leg.seconds) {
        state.arrived = true;
        if (leg.stop !== null) state.onLayer(layout.floors[leg.stop].layerIndex);
      }
      if (state.time < leg.seconds + leg.dwell) break;
      state.time -= leg.seconds + leg.dwell;
      state.arrived = false;
      state.leg += 1;
    }
    const leg = state.legs[state.leg];
    const run = leg.seconds > 0 ? Math.min(1, state.time / leg.seconds) : 1;
    const eased = run * run * (3 - 2 * run);
    const index = place(leg.from + (leg.to - leg.from) * eased);
    if (index !== state.last) {
      state.last = index;
      hoveredIndex = index;
      paintFloors();
    }
  };
  const tickFn: Tick = (_time, dt) => {
    const state = journey;
    if (!state) return;
    if (state.kind === 'stops') {
      tickStops(state, dt);
      return;
    }
    state.progress += (dt * layout.floors.length) / duration;
    const index = place(state.progress);
    if (index !== state.last) {
      state.last = index;
      state.onLayer(layout.floors[index].layerIndex);
      hoveredIndex = index;
      paintFloors();
    }
    if (state.progress >= layout.floors.length) stopJourney();
  };

  const floorIndexOf = (selection: Selection | null): number | null => {
    if (!selection || selection.layerIndex === null) return null;
    const index = layout.floors.findIndex(
      (floor) => floor.groupId === selection.groupId && floor.layerIndex === selection.layerIndex,
    );
    return index >= 0 ? index : null;
  };

  const model: TowerModel = {
    content: { root, labels, tick: tickFn, pickables },
    floors: layout.floors,
    floorPosition(layerIndex) {
      const floor = layout.floors.find((item) => item.layerIndex === layerIndex);
      return floor ? new THREE.Vector3(offsetX, floor.y, 0) : null;
    },
    setSelected(selection) {
      selectedIndex = floorIndexOf(selection);
      paintFloors();
      const floor = selectedIndex === null ? null : layout.floors[selectedIndex];
      outline.visible = floor !== null;
      if (floor) {
        outline.position.set(offsetX, floor.y, 0);
        outline.scale.set(f * 1.03, floor.thickness * 1.08, f * 1.03);
      }
    },
    setHovered(layerIndex) {
      const index = layerIndex === null ? null : layout.floors.findIndex((floor) => floor.layerIndex === layerIndex);
      if (index === hoveredIndex) return;
      hoveredIndex = index === -1 ? null : index;
      paintFloors();
    },
    setContextTokens,
    playJourney(onLayer, stops = 'every') {
      stopJourney();
      const last = layout.floors[layout.floors.length - 1];
      if (!last) {
        onLayer(null);
        return;
      }
      if (options.reducedMotion) {
        // No animation: report the last floor the token would pass, then end.
        onLayer(last.layerIndex);
        onLayer(null);
        return;
      }
      journey =
        stops === 'kinds'
          ? { kind: 'stops', legs: stopLegs(), leg: 0, time: 0, arrived: false, last: -1, onLayer }
          : { kind: 'every', progress: 0, last: -1, onLayer };
    },
    stopJourney,
  };
  model.setSelected(options.selection);
  return model;
}

/** Two towers side by side as one scene (the second one is only looked at).  Seen from the front, so that they share one scale. */
export function mergeTowers(first: TowerModel, second: TowerModel): TowerModel {
  const root = new THREE.Group();
  root.add(first.content.root, second.content.root);
  return {
    content: {
      root,
      labels: [...(first.content.labels ?? []), ...(second.content.labels ?? [])],
      tick: (time, dt) => {
        first.content.tick?.(time, dt);
        second.content.tick?.(time, dt);
      },
      pickables: [...(first.content.pickables ?? []), ...(second.content.pickables ?? [])],
      view: new THREE.Vector3(0, 0.32, 1),
    },
    floors: first.floors,
    floorPosition: (layerIndex) => first.floorPosition(layerIndex),
    setSelected: (selection) => first.setSelected(selection),
    setHovered: (layerIndex) => first.setHovered(layerIndex),
    setContextTokens: (tokens) => {
      first.setContextTokens(tokens);
      second.setContextTokens(tokens);
    },
    playJourney: (onLayer, stops) => first.playJourney(onLayer, stops),
    stopJourney: () => {
      first.stopJourney();
      second.stopJourney();
    },
  };
}

