/**
 * Inside one block, drawn as a floor plan around the residual stream.
 *
 * The spine in the middle is the residual vector of the selected token.  To
 * its left the attention sub-layer: the Q / K / V weight slabs, the row of
 * tokens with their keys, the arcs the selected query casts onto them, the
 * score plane and W_o.  To its right the feed-forward sub-layer: the router,
 * the expert stacks (or the dense slabs) and the weighted sum.
 *
 * Sizes come from the real model (a slab's side is log10 of the parameters
 * of one copy); colours come from the toy trace (weights, activations,
 * attention weights, router gates).  Nothing here is drawn to scale.
 */

import * as THREE from 'three';
import type { LayerGroup, ToyTrace, WeightMatrix } from '../../types';
import type { AccentName } from '../../lib/theme';
import { buildCells, type CellGrid } from './cells';
import { disposeObject, type LabelItem, type SceneContent, type Tick } from './engine';
import { matrixIO, type MatrixIO } from './io';
import { accentColor, maxAbs } from './palette';
import { matrixParams, matrixShape } from './skyline';

export interface BlockState {
  /** Token whose row is followed through the block. */
  token: number;
  /** Attention head whose pattern is drawn. */
  head: number;
  /** Pipeline step that is highlighted (ids of inspector/pipeline.ts). */
  step: string;
}

export interface BlockOptions {
  group: LayerGroup;
  /** Toy forward pass of this group; null leaves the geometry only. */
  trace: ToyTrace | null;
  state: BlockState;
}

export interface BlockSlab {
  key: string;
  matrix: WeightMatrix;
  /** World-space centre of the slab, or of the foot of its stack. */
  position: THREE.Vector3;
  /** True when a toy matrix is drawn on it, so the dot-product view can open it. */
  hasToy: boolean;
}

export interface BlockModel {
  content: SceneContent;
  slabs: BlockSlab[];
  setState(state: BlockState): void;
  setHovered(key: string | null): void;
}

const SLAB_THICKNESS = 0.1;
const PLATE_THICKNESS = 0.06;
const PLATE_PITCH = 0.12;
const SLAB_GAP = 0.5;
const ROUTER_GAP = 0.95;
const TOKEN_DX = 0.74;
const TOKEN_CELL = 0.14;
const TOKEN_GAP = 0.04;
const TOKEN_CX = -6;
const QUERY_Z = 0.62;
const BACK_Z = -2.7;
const BUS_Z = -1.25;
const TOKEN_BUS_Z = -0.42;
const SCORE_X = -10.7;
const LANE_Z = 1.55;
/** Row of the always-on shared experts: in front of the routed stacks, where they stay visible. */
const SHARED_Z = 2.9;
const SPINE_CELL = 0.08;
const SPINE_GAP = 0.025;
const PULSE_SPEED = 3.2;
/** Expert plates that get their weights drawn; the rest are only lit. */
const MAX_GRIDS = 4;

const QKV_KEYS = ['q_proj', 'k_proj', 'v_proj', 'q_down', 'q_up', 'kv_down', 'kv_up'];
const QUERY_KEYS = ['q_proj', 'q_down', 'q_up'];
const KEY_KEYS = ['k_proj', 'v_proj', 'kv_down', 'kv_up'];

const WIRE = 0x52525b;
const VIOLET = 0xa78bfa;
const EMERALD = 0x34d399;
const CYAN = 0x22d3ee;
const WHITE = new THREE.Color('#ffffff');

/** Matrices a pipeline step reads or writes. */
const STEP_SLABS: Record<string, string[]> = {
  qkv: QKV_KEYS,
  attn_out: ['o_proj'],
  router: ['router'],
  ffn_in: ['gate_proj', 'up_proj'],
  activation: ['gate_proj', 'up_proj', 'expert_gate_proj', 'expert_up_proj', 'shared_gate_proj', 'shared_up_proj'],
  ffn_out: ['down_proj', 'expert_down_proj', 'shared_down_proj'],
};

/** What the residual stream holds at each step (a [tokens, hidden] tensor). */
const STEP_TENSOR: Record<string, string> = {
  input: 'input',
  attn_norm: 'attn_norm',
  qkv: 'attn_norm',
  attention: 'attn_norm',
  attn_out: 'residual_1',
  ffn_norm: 'ffn_norm',
  router: 'ffn_norm',
  ffn_in: 'ffn_norm',
  activation: 'ffn_norm',
  ffn_out: 'residual_2',
};

function accentOf(matrix: WeightMatrix): AccentName {
  const key = matrix.key;
  if (key === 'router' || key.startsWith('expert_')) return 'moe';
  if (key.startsWith('shared_') || key === 'gate_proj' || key === 'up_proj' || key === 'down_proj') return 'dense';
  if (QKV_KEYS.includes(key) || key === 'o_proj') return 'attention';
  if (matrix.role === 'vision') return 'vision';
  if (matrix.role === 'embedding' || matrix.role === 'head') return 'norm';
  return matrix.role === 'ffn' ? 'dense' : 'attention';
}

/**
 * Side of a slab from the parameters of one copy, on a log scale: a router
 * (10^5) and an expert matrix (10^8) both stay readable.  Shared by every
 * model, so the same matrix has the same size everywhere.
 */
export function slabSide(matrix: WeightMatrix): number {
  const t = Math.min(1, Math.max(0, Math.log10(Math.max(matrix.params, 1) / 1e4) / 5));
  return 0.8 + 1.9 * t;
}

/** Short label for a slab: name, copies and size.  The full shape is in the tooltip. */
export function slabLabel(matrix: WeightMatrix): string {
  const name = matrix.label.replace(/\s*\(.*\)$/, '');
  const shared = matrix.key.startsWith('shared_');
  // Stacks stand close together and share one size: name and copies only.
  if (shared || matrix.count > 1) {
    return name + (shared ? ' sh.' : ' ×' + matrix.count.toLocaleString('en-US'));
  }
  return name + ' · ' + matrixParams(matrix) + (matrix.stored ? '' : ' · tied');
}

interface Placement {
  matrix: WeightMatrix;
  x: number;
  z: number;
  side: number;
  /** Plates in the stack: 1 for a plain matrix, one per toy expert otherwise. */
  plates: number;
  /** True for the always-on shared experts. */
  shared: boolean;
}

interface Slab extends Placement {
  key: string;
  ys: number[];
  top: number;
  shell: THREE.InstancedMesh;
  edges: THREE.LineSegments;
  edgeMaterial: THREE.LineBasicMaterial;
  accent: THREE.Color;
  grids: { copy: number; grid: CellGrid }[];
}

export function buildBlock(options: BlockOptions): BlockModel {
  const { group, trace } = options;
  const state: BlockState = { ...options.state };
  let hovered: string | null = null;
  const root = new THREE.Group();
  const labels: LabelItem[] = [];
  const pickables: THREE.Object3D[] = [];
  const box = new THREE.BoxGeometry(1, 1, 1);
  const edgesGeometry = new THREE.EdgesGeometry(box);
  const matrix4 = new THREE.Matrix4();
  const position = new THREE.Vector3();
  const quaternion = new THREE.Quaternion();
  const size = new THREE.Vector3();
  const scratch = new THREE.Color();
  const UP = new THREE.Vector3(0, 1, 0);

  const v = (x: number, y: number, z: number): THREE.Vector3 => new THREE.Vector3(x, y, z);
  const matrices = group.weights.filter((matrix) => matrix.role !== 'norm');
  const toyOf = (key: string) => trace?.matrices.find((item) => item.key === key);
  const isFfn = (key: string): boolean => !QKV_KEYS.includes(key) && key !== 'o_proj';

  const tokens = trace?.tokens ?? 0;
  const heads = trace?.toy.num_heads ?? 0;
  const kvHeads = trace?.toy.num_kv_heads ?? 1;
  const headDim = trace?.toy.head_dim ?? 0;
  const hidden = trace?.toy.hidden_size ?? 0;
  const tokenX = (token: number): number => TOKEN_CX + (token - (tokens - 1) / 2) * TOKEN_DX;

  // --- where every matrix goes -------------------------------------------
  const placements: Placement[] = [];
  const place = (matrix: WeightMatrix, x: number, z: number): number => {
    const side = slabSide(matrix);
    const toy = toyOf(matrix.key);
    placements.push({
      matrix,
      x,
      z,
      side,
      plates: toy && toy.shape.length === 3 ? toy.shape[0] : 1,
      shared: matrix.key.startsWith('shared_'),
    });
    return side;
  };
  const rowWidth = (list: WeightMatrix[]): number =>
    list.reduce((sum, item) => sum + slabSide(item), 0) + SLAB_GAP * Math.max(0, list.length - 1);

  let ffnRight = 0;
  if (trace) {
    const qkv = matrices.filter((matrix) => QKV_KEYS.includes(matrix.key));
    let x = TOKEN_CX - rowWidth(qkv) / 2;
    for (const matrix of qkv) x += place(matrix, x + slabSide(matrix) / 2, BACK_Z) + SLAB_GAP;
    const oProj = matrices.find((matrix) => matrix.key === 'o_proj');
    if (oProj) place(oProj, -(0.55 + slabSide(oProj) / 2), 0);

    const ffn = matrices.filter((matrix) => isFfn(matrix.key));
    const routed = ffn.filter((matrix) => !matrix.key.startsWith('shared_'));
    const shared = ffn.filter((matrix) => matrix.key.startsWith('shared_'));
    let cursor = 0.55;
    routed.forEach((matrix, index) => {
      const previous = index > 0 ? routed[index - 1] : null;
      if (previous) cursor += previous.key === 'router' || matrix.key === 'router' ? ROUTER_GAP : SLAB_GAP;
      cursor += place(matrix, cursor + slabSide(matrix) / 2, 0);
    });
    ffnRight = cursor;
    // Shared experts stand in front of the routed stacks they mirror.
    const firstStack = placements.find((item) => isFfn(item.matrix.key) && !item.shared && item.matrix.key !== 'router');
    let sx = firstStack ? firstStack.x - firstStack.side / 2 : cursor + SLAB_GAP;
    for (const matrix of shared) sx += place(matrix, sx + slabSide(matrix) / 2, SHARED_Z) + SLAB_GAP;
  } else {
    let x = -rowWidth(matrices) / 2;
    for (const matrix of matrices) x += place(matrix, x + slabSide(matrix) / 2, 0) + SLAB_GAP;
  }

  // --- slabs --------------------------------------------------------------
  const slabs: Slab[] = placements.map((placement) => {
    const stacked = placement.plates > 1;
    const thickness = stacked ? PLATE_THICKNESS : SLAB_THICKNESS;
    const ys: number[] = [];
    const shell = new THREE.InstancedMesh(
      box,
      new THREE.MeshStandardMaterial({
        color: 0xffffff,
        roughness: 0.55,
        metalness: 0.05,
        transparent: true,
        opacity: stacked ? 0.92 : 0.4,
      }),
      placement.plates,
    );
    for (let plate = 0; plate < placement.plates; plate += 1) {
      const y = stacked ? PLATE_PITCH * plate + thickness / 2 : thickness / 2;
      ys.push(y);
      matrix4.compose(position.set(placement.x, y, placement.z), quaternion, size.set(placement.side, thickness, placement.side));
      shell.setMatrixAt(plate, matrix4);
    }
    shell.instanceMatrix.needsUpdate = true;
    shell.computeBoundingBox();
    shell.computeBoundingSphere();
    shell.userData.pick = { kind: 'slab', key: placement.matrix.key };
    root.add(shell);
    pickables.push(shell);

    const top = ys[ys.length - 1] + thickness / 2;
    const edgeMaterial = new THREE.LineBasicMaterial({ color: 0xfafafa, transparent: true, opacity: 1 });
    const edges = new THREE.LineSegments(edgesGeometry, edgeMaterial);
    edges.position.set(placement.x, top / 2, placement.z);
    edges.scale.set(placement.side * 1.03, top + 0.05, placement.side * 1.03);
    edges.visible = false;
    root.add(edges);

    const accent = accentColor(accentOf(placement.matrix));
    labels.push({
      text: slabLabel(placement.matrix),
      // Stacks are named above their back edge, the shared slabs in front of theirs.
      position: v(placement.x, top + 0.25, placement.shared ? placement.z + placement.side / 2 : placement.z - placement.side / 2),
      className: 'text-[9px]',
      color: '#' + accent.getHexString(),
    });
    return { ...placement, key: placement.matrix.key, ys, top, shell, edges, edgeMaterial, accent, grids: [] };
  });

  const qkvSlabs = slabs.filter((slab) => QKV_KEYS.includes(slab.key));
  const querySlabs = qkvSlabs.filter((slab) => QUERY_KEYS.includes(slab.key));
  const keySlabs = qkvSlabs.filter((slab) => KEY_KEYS.includes(slab.key));
  const oSlab = slabs.find((slab) => slab.key === 'o_proj');
  const ffnSlabs = slabs.filter((slab) => isFfn(slab.key));
  const routed = ffnSlabs.filter((slab) => !slab.shared);
  const sharedSlabs = ffnSlabs.filter((slab) => slab.shared);
  const moe = slabs.some((slab) => slab.key === 'router');
  const firstFfn = routed[0];
  const lastFfn = routed[routed.length - 1];
  const nodeX = ffnRight + 0.95;
  const node = v(nodeX, 0.24, 0);

  // --- helpers ------------------------------------------------------------
  const segment = (from: THREE.Vector3, to: THREE.Vector3, radius: number, color: number, opacity = 1): THREE.Mesh => {
    const delta = to.clone().sub(from);
    const length = delta.length();
    const mesh = new THREE.Mesh(
      new THREE.CylinderGeometry(radius, radius, Math.max(length, 0.001), 8, 1, true),
      new THREE.MeshBasicMaterial({ color, transparent: opacity < 1, opacity }),
    );
    mesh.position.copy(from).addScaledVector(delta, 0.5);
    mesh.quaternion.setFromUnitVectors(UP, delta.normalize());
    return mesh;
  };
  const clear = (target: THREE.Group): void => {
    for (const child of [...target.children]) {
      target.remove(child);
      disposeObject(child);
    }
  };
  const wire = new THREE.Group();
  root.add(wire);
  const route = (points: THREE.Vector3[], radius: number, color: number, opacity = 1): void => {
    for (let i = 0; i + 1 < points.length; i += 1) wire.add(segment(points[i], points[i + 1], radius, color, opacity));
  };

  // --- static wiring ------------------------------------------------------
  if (trace) {
    if (qkvSlabs.length) {
      const left = Math.min(...qkvSlabs.map((slab) => slab.x - slab.side / 2));
      route([v(0, 0.03, -0.1), v(0, 0.03, BUS_Z), v(left, 0.03, BUS_Z)], 0.02, WIRE);
      for (const slab of qkvSlabs) route([v(slab.x, 0.03, BUS_Z), v(slab.x, 0.03, slab.z + slab.side / 2)], 0.02, WIRE);
    }
    for (const slab of keySlabs) route([v(slab.x, 0.06, slab.z + slab.side / 2), v(slab.x, 0.06, TOKEN_BUS_Z)], 0.016, WIRE);
    if (keySlabs.length && tokens) {
      route([v(tokenX(0), 0.06, TOKEN_BUS_Z), v(tokenX(tokens - 1), 0.06, TOKEN_BUS_Z)], 0.016, WIRE);
      for (let token = 0; token < tokens; token += 1) {
        route([v(tokenX(token), 0.06, TOKEN_BUS_Z), v(tokenX(token), 0.06, -TOKEN_CELL / 2)], 0.016, WIRE);
      }
    }
    if (oSlab && tokens) route([v(tokenX(tokens - 1) + 0.2, 0.04, 0), v(oSlab.x - oSlab.side / 2, 0.04, 0)], 0.02, WIRE);
    if (oSlab) route([v(oSlab.x + oSlab.side / 2, 0.04, 0), v(-0.1, 0.04, 0)], 0.02, WIRE);
    if (firstFfn) route([v(0.1, 0.04, 0), v(firstFfn.x - firstFfn.side / 2, 0.04, 0)], 0.02, WIRE);
    if (lastFfn) {
      const laneStart = moe ? nodeX : lastFfn.x + lastFfn.side / 2;
      route([v(laneStart, 0.04, 0), v(laneStart, 0.04, LANE_Z), v(0, 0.04, LANE_Z), v(0, 0.04, 0.1)], 0.022, WIRE);
    }
    if (moe) {
      const sphere = new THREE.Mesh(new THREE.SphereGeometry(0.15, 20, 14), new THREE.MeshBasicMaterial({ color: 0xe4e4e7 }));
      sphere.position.copy(node);
      root.add(sphere);
      labels.push({
        text: sharedSlabs.length ? 'Σ gᵢ·Eᵢ(x) + shared' : 'Σ gᵢ·Eᵢ(x)',
        position: v(nodeX, 0.62, 0),
        color: '#e4e4e7',
      });
    }
    // Shared experts are always on: their lanes never change.
    for (let i = 0; i + 1 < sharedSlabs.length; i += 1) {
      const a = sharedSlabs[i];
      const b = sharedSlabs[i + 1];
      for (let plate = 0; plate < Math.min(a.plates, b.plates); plate += 1) {
        route([v(a.x + a.side / 2, a.ys[plate], a.z), v(b.x - b.side / 2, b.ys[plate], b.z)], 0.03, EMERALD, 0.8);
      }
    }
    const lastShared = sharedSlabs[sharedSlabs.length - 1];
    if (lastShared && moe) {
      for (let plate = 0; plate < lastShared.plates; plate += 1) {
        route([v(lastShared.x + lastShared.side / 2, lastShared.ys[plate], lastShared.z), node], 0.03, EMERALD, 0.8);
      }
    }
  }

  // --- the residual spine -------------------------------------------------
  const tensorOf = (key: string): Float32Array | null => {
    const item = trace?.tensors.find((tensor) => tensor.key === key);
    return item ? new Float32Array(item.values) : null;
  };
  const spine = trace && hidden ? buildCells({ rows: hidden, cols: 1, cell: SPINE_CELL, gap: SPINE_GAP, depth: SPINE_CELL, plane: 'xy' }) : null;
  const spineHeight = hidden * (SPINE_CELL + SPINE_GAP) - SPINE_GAP;
  const spineLabel: LabelItem | null = spine ? { text: '', position: v(0, spineHeight + 0.22, 0), color: '#e4e4e7' } : null;
  if (spine && spineLabel) {
    spine.mesh.position.set(0, spineHeight / 2, 0);
    root.add(spine.mesh);
    labels.push(spineLabel);
  }

  // --- tokens: keys, the query, the score plane ---------------------------
  const ropeK = tensorOf('rope_k');
  const ropeQ = tensorOf('rope_q');
  const attnWeights = tensorOf('attn_weights');
  const columnHeight = headDim * (TOKEN_CELL + TOKEN_GAP) - TOKEN_GAP;
  const keyColumns: CellGrid[] = [];
  const tokenLabels: LabelItem[] = [];
  if (trace && ropeK && headDim > 0) {
    for (let token = 0; token < tokens; token += 1) {
      const column = buildCells({
        rows: headDim,
        cols: 1,
        cell: TOKEN_CELL,
        gap: TOKEN_GAP,
        depth: TOKEN_CELL,
        plane: 'xy',
        pick: { kind: 'token', token },
      });
      column.mesh.position.set(tokenX(token), columnHeight / 2, 0);
      root.add(column.mesh);
      pickables.push(column.mesh);
      keyColumns.push(column);
      const label: LabelItem = { text: 't' + token, position: v(tokenX(token), 0.02, 1.08) };
      tokenLabels.push(label);
      labels.push(label);
    }
  }
  const query = trace && ropeQ && headDim > 0 ? buildCells({ rows: headDim, cols: 1, cell: TOKEN_CELL, gap: TOKEN_GAP, depth: TOKEN_CELL, plane: 'xy' }) : null;
  const queryEdges = new THREE.LineSegments(edgesGeometry, new THREE.LineBasicMaterial({ color: 0xfafafa }));
  queryEdges.scale.set(TOKEN_CELL * 1.6, columnHeight + 0.08, TOKEN_CELL * 1.6);
  queryEdges.visible = query !== null;
  root.add(queryEdges);

  const scores = trace && attnWeights ? buildCells({ rows: tokens, cols: tokens, cell: 0.2, gap: 0.05, depth: 0.04, plane: 'xz', pick: { kind: 'scores' } }) : null;
  // Named behind the plane, clear of the token row in front of it.
  const scoreLabel: LabelItem | null = scores ? { text: '', position: v(SCORE_X, 0.25, -1.3), color: '#22d3ee' } : null;
  if (scores && scoreLabel) {
    scores.mesh.position.set(SCORE_X, 0.02, 0);
    root.add(scores.mesh);
    pickables.push(scores.mesh);
    labels.push(scoreLabel);
  } else if (trace) {
    labels.push({ text: 'linear attention: no S×S scores', position: v(SCORE_X, 0.2, 0) });
  }

  // --- dynamic parts: arcs, expert beams, the pulse -----------------------
  const beams = new THREE.Group();
  root.add(beams);
  const pulse = new THREE.Mesh(new THREE.SphereGeometry(0.09, 16, 12), new THREE.MeshBasicMaterial({ color: 0xffffff }));
  pulse.add(new THREE.Mesh(new THREE.SphereGeometry(0.2, 16, 12), new THREE.MeshBasicMaterial({ color: 0xa5f3fc, transparent: true, opacity: 0.25 })));
  pulse.visible = false;
  root.add(pulse);
  let pulseCurve: THREE.CurvePath<THREE.Vector3> | null = null;
  let pulseLength = 0;
  let travel = 0;

  const paintWeights = (grid: CellGrid, io: MatrixIO): void => {
    grid.fill(io.weights, maxAbs(io.weights) || 1);
    // Rows the token's input lights up: what this token actually reads.
    const inputScale = maxAbs(io.input) || 1;
    for (let row = 0; row < io.rows; row += 1) {
      const boost = (0.5 * Math.abs(io.input[row])) / inputScale;
      if (boost < 0.05) continue;
      for (let col = 0; col < io.cols; col += 1) grid.paint(row, col, io.weights[row * io.cols + col], boost);
    }
    grid.commit();
  };

  const drawGrid = (slab: Slab, copy: number): void => {
    if (!trace) return;
    const io = matrixIO(trace, slab.key, state.token, copy);
    if (!io) return;
    const grid = buildCells({
      rows: io.rows,
      cols: io.cols,
      cell: 0.1,
      gap: 0.03,
      depth: 0.02,
      plane: 'xz',
      pick: { kind: 'slab', key: slab.key, copy },
    });
    const inner = slab.side - 0.12;
    grid.mesh.scale.set(inner / grid.width, 1, inner / grid.height);
    const thickness = slab.plates > 1 ? PLATE_THICKNESS : SLAB_THICKNESS;
    grid.mesh.position.set(slab.x, (slab.ys[copy] ?? 0) + thickness / 2 + 0.012, slab.z);
    paintWeights(grid, io);
    root.add(grid.mesh);
    pickables.push(grid.mesh);
    slab.grids.push({ copy, grid });
  };

  const paintSlab = (slab: Slab, lit: Set<number>): void => {
    for (let plate = 0; plate < slab.plates; plate += 1) {
      if (slab.plates === 1) scratch.copy(slab.accent).multiplyScalar(0.5);
      else if (lit.has(plate)) scratch.copy(slab.accent).lerp(WHITE, 0.18);
      else scratch.copy(slab.accent).multiplyScalar(0.14);
      slab.shell.setColorAt(plate, scratch);
    }
    if (slab.shell.instanceColor) slab.shell.instanceColor.needsUpdate = true;
  };

  /** The path a step's packet follows, as a list of corners. */
  const stepPath = (step: string, chosen: Map<number, number>): THREE.Vector3[] => {
    if (!trace || !spine) return [];
    const top = v(0, spineHeight, 0);
    const base = v(0, 0.06, 0);
    const queryTop = v(tokenX(state.token), columnHeight + 0.3, QUERY_Z);
    const expert = chosen.keys().next().value ?? 0;
    const lane = (fromX: number): THREE.Vector3[] => [v(fromX, 0.06, 0), v(fromX, 0.06, LANE_Z), v(0, 0.06, LANE_Z), base];
    switch (step) {
      case 'attn_norm':
        return [top, base, v(0, 0.06, BUS_Z), v(qkvSlabs.length ? qkvSlabs[0].x : TOKEN_CX, 0.06, BUS_Z)];
      case 'qkv': {
        const from = querySlabs[querySlabs.length - 1];
        return from ? [v(from.x, 0.12, from.z), queryTop, v(tokenX(state.token), 0.06, 0)] : [];
      }
      case 'attention':
        return attnWeights ? [queryTop, v(SCORE_X, 0.1, 0), v(tokenX(tokens - 1), 0.06, 0)] : [];
      case 'attn_out':
        return oSlab ? [v(tokenX(tokens - 1) + 0.2, 0.06, 0), v(oSlab.x, 0.12, 0), base] : [];
      case 'ffn_norm':
        return firstFfn ? [top, base, v(firstFfn.x, 0.12, 0)] : [];
      case 'router': {
        const stack = routed[1];
        if (!moe || !firstFfn || !stack) return [];
        return [v(firstFfn.x - firstFfn.side / 2, 0.06, 0), v(firstFfn.x, 0.12, 0), v(stack.x, stack.ys[expert] ?? 0, 0)];
      }
      case 'ffn_in': {
        const second = routed[1];
        return firstFfn && second ? [base, v(firstFfn.x, 0.12, 0), v(second.x, 0.12, 0)] : [];
      }
      case 'activation':
        return routed
          .slice(0, 3)
          .map((slab) => v(slab.x, slab.plates > 1 ? slab.ys[expert] ?? 0 : 0.12, 0));
      case 'ffn_out':
        if (!lastFfn) return [];
        return moe ? [v(lastFfn.x, 0.12, 0), node.clone(), ...lane(nodeX).slice(1)] : [v(lastFfn.x, 0.12, 0), ...lane(lastFfn.x + lastFfn.side / 2)];
      default:
        return [];
    }
  };

  const refresh = (): void => {
    if (!trace) return;
    state.token = Math.min(Math.max(Math.trunc(state.token) || 0, 0), Math.max(0, tokens - 1));
    state.head = Math.min(Math.max(Math.trunc(state.head) || 0, 0), Math.max(0, heads - 1));
    const token = state.token;
    const head = state.head;

    const chosen = new Map<number, number>();
    (trace.topk[token] ?? []).forEach((expert, rank) => chosen.set(expert, trace.topk_weights[token]?.[rank] ?? 0));

    // Slabs: which plates are lit and whose weights are drawn on them.
    for (const slab of slabs) {
      for (const { grid } of slab.grids) {
        root.remove(grid.mesh);
        disposeObject(grid.mesh);
        const index = pickables.indexOf(grid.mesh);
        if (index >= 0) pickables.splice(index, 1);
      }
      slab.grids = [];
      const lit = new Set<number>(slab.plates > 1 && !slab.shared ? chosen.keys() : []);
      if (slab.plates === 1) lit.add(0);
      if (slab.shared) for (let plate = 0; plate < slab.plates; plate += 1) lit.add(plate);
      for (const copy of [...lit].slice(0, MAX_GRIDS)) drawGrid(slab, copy);
      paintSlab(slab, lit);
    }

    // The residual stream at this step.
    if (spine && spineLabel) {
      const key = STEP_TENSOR[state.step] ?? 'input';
      const item = trace.tensors.find((tensor) => tensor.key === key && tensor.shape[1] === hidden) ?? trace.tensors[0];
      const row = item.values.slice(token * hidden, token * hidden + hidden);
      spine.fill(row, maxAbs(row) || 1);
      spine.commit();
      spineLabel.text = item.label + ' · t' + token;
    }

    // Keys, the query, the arcs between them.
    clear(beams);
    if (ropeK && headDim > 0) {
      const kvHead = Math.min(kvHeads - 1, Math.floor(head / Math.max(1, Math.floor(heads / kvHeads))));
      const scale = maxAbs(ropeK) || 1;
      keyColumns.forEach((column, index) => {
        const offset = (index * kvHeads + kvHead) * headDim;
        column.fill(ropeK.subarray(offset, offset + headDim), scale);
        column.commit();
      });
      tokenLabels.forEach((label, index) => {
        label.color = index === token ? '#fafafa' : '#71717a';
      });
    }
    if (query && ropeQ) {
      const offset = (token * heads + head) * headDim;
      query.fill(ropeQ.subarray(offset, offset + headDim), maxAbs(ropeQ) || 1);
      query.commit();
      query.mesh.position.set(tokenX(token), columnHeight / 2, QUERY_Z);
      queryEdges.position.set(tokenX(token), columnHeight / 2, QUERY_Z);
    }
    const queryFrom = querySlabs[querySlabs.length - 1];
    if (query && queryFrom) {
      beams.add(segment(v(queryFrom.x, SLAB_THICKNESS, queryFrom.z + queryFrom.side / 2), v(tokenX(token), columnHeight + 0.3, QUERY_Z), 0.016, CYAN, 0.7));
    }
    if (attnWeights) {
      const from = v(tokenX(token), columnHeight + 0.08, QUERY_Z);
      for (let key = 0; key < tokens; key += 1) {
        const weight = attnWeights[(head * tokens + token) * tokens + key];
        if (weight < 0.01) continue;
        const to = v(tokenX(key), columnHeight + 0.08, 0);
        const control = v((from.x + to.x) / 2, columnHeight + 0.35 + 0.22 * Math.abs(to.x - from.x), (from.z + to.z) / 2);
        const curve = new THREE.QuadraticBezierCurve3(from, control, to);
        beams.add(
          new THREE.Mesh(
            new THREE.TubeGeometry(curve, 24, 0.012 + 0.085 * weight, 8, false),
            new THREE.MeshBasicMaterial({ color: CYAN, transparent: true, opacity: 0.25 + 0.75 * Math.min(1, weight * 1.5) }),
          ),
        );
      }
    }

    // The score plane: this head's weights, with the query's row picked out.
    if (scores && attnWeights && scoreLabel) {
      const offset = head * tokens * tokens;
      scores.fill(attnWeights.subarray(offset, offset + tokens * tokens), 1);
      for (let q = 0; q < tokens; q += 1) {
        for (let k = 0; k < tokens; k += 1) {
          const weight = attnWeights[offset + q * tokens + k];
          if (q === token) scores.paint(q, k, weight, 0.35);
          else scores.paint(q, k, weight * 0.4, 0);
        }
      }
      scores.commit();
      scoreLabel.text = 'softmax(q·kᵀ/√d) · head ' + head;
    }

    // Router beams through the chosen experts, or the dense lane.
    if (moe && routed.length > 1) {
      const router = routed[0];
      const stack = routed.slice(1);
      const origin = v(router.x + router.side / 2, SLAB_THICKNESS, 0);
      const last = stack[stack.length - 1];
      for (const [expert, weight] of chosen) {
        const radius = 0.018 + 0.07 * weight;
        const y = stack[0].ys[expert] ?? 0;
        beams.add(segment(origin, v(stack[0].x - stack[0].side / 2, y, 0), radius, VIOLET, 0.85));
        for (let i = 0; i + 1 < stack.length; i += 1) {
          beams.add(segment(v(stack[i].x + stack[i].side / 2, y, 0), v(stack[i + 1].x - stack[i + 1].side / 2, y, 0), radius, VIOLET, 0.85));
        }
        beams.add(segment(v(last.x + last.side / 2, y, 0), node, radius, VIOLET, 0.85));
      }
    } else if (!moe && routed.length > 1) {
      for (let i = 0; i + 1 < routed.length; i += 1) {
        beams.add(segment(v(routed[i].x + routed[i].side / 2, 0.05, 0), v(routed[i + 1].x - routed[i + 1].side / 2, 0.05, 0), 0.04, EMERALD, 0.8));
      }
    }

    // Outlines: the step's matrices, and whatever is hovered.
    const active = STEP_SLABS[state.step] ?? [];
    for (const slab of slabs) {
      const isActive = active.includes(slab.key);
      slab.edges.visible = isActive || hovered === slab.key;
      slab.edgeMaterial.opacity = isActive ? 1 : 0.5;
    }

    // The packet of the current step.
    const corners = stepPath(state.step, chosen).filter((point, index, list) => index === 0 || point.distanceTo(list[index - 1]) > 1e-4);
    pulseCurve = null;
    pulseLength = 0;
    if (corners.length > 1) {
      const curve = new THREE.CurvePath<THREE.Vector3>();
      for (let i = 0; i + 1 < corners.length; i += 1) curve.add(new THREE.LineCurve3(corners[i], corners[i + 1]));
      pulseLength = curve.getLength();
      pulseCurve = pulseLength > 0 ? curve : null;
    }
  };

  const tick: Tick = (_time, dt) => {
    // dt is 0 when the visitor asked for reduced motion: no travelling packet.
    if (!pulseCurve || dt <= 0) {
      pulse.visible = false;
      return;
    }
    travel += dt * PULSE_SPEED;
    const at = travel % (pulseLength + 0.8);
    if (at >= pulseLength) {
      pulse.visible = false;
      return;
    }
    const point = pulseCurve.getPoint(Math.min(0.999999, at / pulseLength));
    if (!point) {
      pulse.visible = false;
      return;
    }
    pulse.position.copy(point);
    pulse.visible = true;
  };

  // Without a trace the slabs are geometry only: paint them once.
  if (!trace) for (const slab of slabs) paintSlab(slab, new Set([0]));
  refresh();

  return {
    content: { root, labels, tick, pickables, view: v(0.1, 0.9, 1) },
    slabs: slabs.map((slab) => ({
      key: slab.key,
      matrix: slab.matrix,
      position: v(slab.x, 0, slab.z),
      hasToy: toyOf(slab.key) !== undefined,
    })),
    setState(next) {
      Object.assign(state, next);
      refresh();
    },
    setHovered(key) {
      if (hovered === key) return;
      hovered = key;
      const active = STEP_SLABS[state.step] ?? [];
      for (const slab of slabs) {
        const isActive = active.includes(slab.key);
        slab.edges.visible = isActive || hovered === slab.key;
        slab.edgeMaterial.opacity = isActive ? 1 : 0.5;
      }
    },
  };
}

/** Tooltip text for a slab: what the matrix is in the real model. */
export function slabTooltip(matrix: WeightMatrix): string[] {
  return [
    matrixShape(matrix) + ' · ' + matrixParams(matrix) + ' params',
    matrix.stored ? matrix.bytes.toLocaleString('en-US') + ' bytes at ' + matrix.dtype : 'shares storage with another matrix',
    matrix.note,
  ].filter(Boolean);
}
