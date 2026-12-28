/**
 * The whole model as a tower: one floor per transformer layer, an embedding
 * plinth, an LM-head cap, the residual stream as a column through the middle
 * and the KV cache as a column that grows with the context length.
 *
 * Every dimension comes from the spec: the footprint from hidden_size, each
 * floor's thickness from its parameters, the KV column from
 * kv_cache_bytes_per_token.  Nothing here is decorative maths.
 */

import * as THREE from 'three';
import type { ArchitectureSpec, BlockType } from '../../types';
import type { Selection } from '../contracts';
import { formatBytes, formatParams } from '../../lib/format';
import { BLOCK_LABEL, accentForBlock, type AccentName } from '../../lib/theme';
import type { LabelItem, SceneContent, Tick } from './engine';
import { accentColor } from './palette';

export interface TowerFloor {
  groupId: string;
  blockType: BlockType;
  layerIndex: number;
  /** Centre height of the floor. */
  y: number;
  thickness: number;
  /** Parameters of this one layer, and the ones a token reads. */
  params: number;
  active: number;
  accent: AccentName;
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
  reducedMotion?: boolean;
  /** Called with the token packet's height while a journey plays. */
  onJourneyY?: (y: number) => void;
}

export interface TowerModel {
  content: SceneContent;
  floors: TowerFloor[];
  /** World-space centre of a layer's floor. */
  floorPosition(layerIndex: number): THREE.Vector3 | null;
  setSelected(selection: Selection | null): void;
  setHovered(layerIndex: number | null): void;
  setContextTokens(tokens: number): void;
  /** Send one token up the residual stream; onLayer fires as it enters each floor. */
  playJourney(onLayer: (layer: number | null) => void): void;
  stopJourney(): void;
}

const PLINTH = 0.34;
const FLOOR_GAP = 0.12;
const FOOTPRINT_K = 0.1;
const PLATE_SCALE = 1.3;
const WHITE = new THREE.Color('#ffffff');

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
  let y = PLINTH + FLOOR_GAP;
  for (const group of groups) {
    if (!group.layer_indices.length) continue;
    const params = group.repeat > 0 ? group.param_count / group.repeat : 0;
    const active = group.repeat > 0 ? group.active_param_count / group.repeat : 0;
    const thickness = 0.18 + 0.42 * Math.sqrt(params / scale.maxParams);
    for (const layerIndex of [...group.layer_indices].sort((a, b) => a - b)) {
      floors.push({
        groupId: group.id,
        blockType: group.block_type,
        layerIndex,
        y: y + thickness / 2,
        thickness,
        params,
        active,
        accent: accentForBlock(group.block_type),
      });
      y += thickness + FLOOR_GAP;
    }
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
  const floors = new THREE.InstancedMesh(box, floorMaterial, layout.floors.length);
  layout.floors.forEach((floor, index) => {
    matrix.compose(position.set(offsetX, floor.y, 0), quaternion, size.set(f, floor.thickness, f));
    floors.setMatrixAt(index, matrix);
  });
  floors.instanceMatrix.needsUpdate = true;
  floors.computeBoundingBox();
  floors.computeBoundingSphere();
  floors.userData.pick = {
    kind: 'layer',
    tag: options.tag ?? null,
    layers: layout.floors.map((floor) => ({ groupId: floor.groupId, layerIndex: floor.layerIndex })),
  };
  root.add(floors);
  pickables.push(floors);

  const base = new THREE.Color();
  let selectedIndex: number | null = null;
  let hoveredIndex: number | null = null;
  const paintFloors = (): void => {
    layout.floors.forEach((floor, index) => {
      base.copy(accentColor(floor.accent)).multiplyScalar(0.62);
      if (index === selectedIndex) base.lerp(WHITE, 0.4);
      else if (index === hoveredIndex) base.lerp(WHITE, 0.18);
      floors.setColorAt(index, base);
    });
    if (floors.instanceColor) floors.instanceColor.needsUpdate = true;
  };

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
  // plinth below; that floor carries no layer number.
  const spans = new Map<string, number[]>();
  layout.floors.forEach((floor, index) => {
    const span = spans.get(floor.groupId) ?? [];
    span.push(index);
    spans.set(floor.groupId, span);
  });
  const named = new Set<number>();
  for (const span of spans.values()) {
    const index = span[Math.floor(span.length / 2)];
    const floor = layout.floors[index];
    named.add(index);
    const block = BLOCK_LABEL[floor.blockType];
    labels.push({
      text: (compact ? block.split(' ')[0] : block) + ' ×' + span.length,
      position: new THREE.Vector3(offsetX, floor.y, half + 0.4),
      color: '#' + accentColor(floor.accent).getHexString(),
    });
  }
  layout.floors.forEach((floor, index) => {
    if (index % tick !== 0 || named.has(index)) return;
    labels.push({ text: 'L' + floor.layerIndex, position: new THREE.Vector3(offsetX - sx * (half + 0.45), floor.y, half) });
  });

  // --- journey: one token up the residual stream -------------------------
  let journey: { progress: number; last: number; onLayer: (layer: number | null) => void } | null = null;
  const duration = Math.min(10, Math.max(4, layout.floors.length * 0.12));
  const stopJourney = (): void => {
    if (!journey) return;
    journey.onLayer(null);
    journey = null;
    packet.visible = false;
    paintFloors();
  };
  const tickFn: Tick = (_time, dt) => {
    if (!journey) return;
    journey.progress += (dt * layout.floors.length) / duration;
    const p = Math.min(journey.progress, layout.floors.length - 0.001);
    const index = Math.floor(p);
    const floor = layout.floors[index];
    const y = floor.y - floor.thickness / 2 + (p - index) * floor.thickness;
    packet.position.set(offsetX, y, 0);
    packet.visible = true;
    options.onJourneyY?.(y);
    if (index !== journey.last) {
      journey.last = index;
      journey.onLayer(index);
      hoveredIndex = index;
      paintFloors();
    }
    if (journey.progress >= layout.floors.length) stopJourney();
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
    playJourney(onLayer) {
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
      journey = { progress: 0, last: -1, onLayer };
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
    playJourney: (onLayer) => first.playJourney(onLayer),
    stopJourney: () => {
      first.stopJourney();
      second.stopJourney();
    },
  };
}

