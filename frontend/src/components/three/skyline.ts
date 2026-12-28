/**
 * Parameter skyline: every weight matrix of the model as a building.
 *
 * Footprint follows the matrix shape (log scale), height follows its bytes
 * (square-root scale) at the selected dtype, and the bright core is the part
 * a single token actually reads - so an MoE layer is a tall, mostly dark
 * block with a small lit core.
 */

import * as THREE from 'three';
import type { ArchitectureSpec, LayerGroup, WeightMatrix } from '../../types';
import type { Selection } from '../contracts';
import { formatBytes, formatParams } from '../../lib/format';
import { BLOCK_LABEL, accentForBlock, type AccentName } from '../../lib/theme';
import type { LabelItem, SceneContent } from './engine';
import { accentColor } from './palette';

export type DtypeKey = 'bf16' | 'fp8' | 'int4';

export const DTYPE_BYTES: Record<DtypeKey, number> = { bf16: 2, fp8: 1, int4: 0.5 };
export const DTYPE_LABEL: Record<DtypeKey, string> = {
  bf16: 'bf16 · 2 bytes',
  fp8: 'fp8 · 1 byte',
  int4: 'int4 · 0.5 byte',
};

const ROLE_ACCENT: Record<WeightMatrix['role'], AccentName> = {
  attention: 'attention',
  ffn: 'dense',
  router: 'moe',
  norm: 'norm',
  embedding: 'norm',
  head: 'norm',
  vision: 'vision',
};

const MAX_HEIGHT = 5;
const GAP = 0.18;

interface Building {
  x: number;
  z: number;
  w: number;
  d: number;
  bytes: number;
  activeBytes: number;
  matrix: WeightMatrix;
  layer: number | null;
}

export interface SkylineOptions {
  selection: Selection | null;
  dtype: DtypeKey;
}

export interface SkylineModel {
  content: SceneContent;
  setSelected(selection: Selection | null): void;
}

export function buildSkyline(spec: ArchitectureSpec, options: SkylineOptions): SkylineModel {
  const root = new THREE.Group();
  const labels: LabelItem[] = [];
  const pickables: THREE.Object3D[] = [];
  const bytesPerParam = DTYPE_BYTES[options.dtype];
  const box = new THREE.BoxGeometry(1, 1, 1);
  const matrix4 = new THREE.Matrix4();
  const position = new THREE.Vector3();
  const quaternion = new THREE.Quaternion();
  const size = new THREE.Vector3();

  // --- lay the districts out ---------------------------------------------
  const districts: { group: LayerGroup; items: Building[]; width: number; depth: number }[] = [];
  let maxBytes = 1;
  let cursorX = 0;
  let maxDepth = 0;
  for (const group of spec.layer_groups) {
    const matrices = group.weights;
    if (!matrices.length) continue;
    const layers: (number | null)[] = group.layer_indices.length ? group.layer_indices : [null];
    const layerCols = Math.max(1, Math.ceil(Math.sqrt(layers.length)));
    const sizes = matrices.map((m) => ({
      w:
        Math.max(0.3, 0.28 * Math.log2(Math.max(2, m.cols))) *
        (m.count > 1 ? 1 + 0.2 * Math.log2(m.count) : 1),
      d: Math.max(0.3, 0.28 * Math.log2(Math.max(2, m.rows))),
    }));
    const rowWidth = sizes.reduce((sum, s) => sum + s.w, 0) + GAP * (sizes.length - 1);
    const rowDepth = Math.max(...sizes.map((s) => s.d));
    const items: Building[] = [];
    layers.forEach((layer, index) => {
      const x0 = cursorX + (index % layerCols) * (rowWidth + 0.9);
      const z0 = Math.floor(index / layerCols) * (rowDepth + 0.7);
      let x = x0;
      matrices.forEach((m, i) => {
        const bytes = m.stored ? m.params * m.count * bytesPerParam : 0;
        const activeBytes = m.stored ? m.params * m.active_count * bytesPerParam : 0;
        maxBytes = Math.max(maxBytes, bytes);
        items.push({ x: x + sizes[i].w / 2, z: z0 + sizes[i].d / 2, w: sizes[i].w, d: sizes[i].d, bytes, activeBytes, matrix: m, layer });
        x += sizes[i].w + GAP;
      });
    });
    const rows = Math.ceil(layers.length / layerCols);
    const width = layerCols * (rowWidth + 0.9) - 0.9;
    const depth = rows * (rowDepth + 0.7) - 0.7;
    districts.push({ group, items, width, depth });
    cursorX += width + 2.2;
    maxDepth = Math.max(maxDepth, depth);
  }
  const totalWidth = Math.max(0, cursorX - 2.2);
  const height = (bytes: number): number => (bytes > 0 ? Math.max(0.04, MAX_HEIGHT * Math.sqrt(bytes / maxBytes)) : 0.02);

  // --- build the meshes ---------------------------------------------------
  const outline = new THREE.LineSegments(
    new THREE.EdgesGeometry(box),
    new THREE.LineBasicMaterial({ color: 0xfafafa }),
  );
  outline.visible = false;
  root.add(outline);

  for (const district of districts) {
    const { group, items } = district;
    const shell = new THREE.InstancedMesh(
      box,
      new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.5, metalness: 0.05, transparent: true, opacity: 0.34 }),
      items.length,
    );
    const core = new THREE.InstancedMesh(box, new THREE.MeshBasicMaterial({ color: 0xffffff }), items.length);
    const colour = new THREE.Color();
    items.forEach((item, index) => {
      const h = height(item.bytes);
      matrix4.compose(position.set(item.x, h / 2, item.z - maxDepth / 2), quaternion, size.set(item.w, h, item.d));
      shell.setMatrixAt(index, matrix4);
      const active = height(item.activeBytes);
      matrix4.compose(
        position.set(item.x, active / 2, item.z - maxDepth / 2),
        quaternion,
        size.set(item.w * 0.62, active, item.d * 0.62),
      );
      core.setMatrixAt(index, matrix4);
      colour.copy(accentColor(ROLE_ACCENT[item.matrix.role]));
      shell.setColorAt(index, colour);
      core.setColorAt(index, colour);
    });
    for (const mesh of [shell, core]) {
      mesh.instanceMatrix.needsUpdate = true;
      mesh.computeBoundingBox();
      mesh.computeBoundingSphere();
      root.add(mesh);
    }
    shell.userData.pick = {
      kind: 'matrix',
      groupId: group.id,
      matrices: items.map((item) => item.matrix),
      layers: items.map((item) => item.layer),
    };
    pickables.push(shell);

    const label = group.layer_indices.length
      ? BLOCK_LABEL[group.block_type] + ' ×' + group.layer_indices.length
      : BLOCK_LABEL[group.block_type];
    const total = group.param_count * bytesPerParam;
    labels.push({
      text: label + (total ? ' · ' + formatBytes(total) : ''),
      position: new THREE.Vector3(district.width / 2 + (district.items[0]?.x ?? 0) - (district.items[0]?.w ?? 0) / 2, MAX_HEIGHT + 0.7, -maxDepth / 2),
      color: accentForBlock(group.block_type) === 'neutral' ? '#a1a1aa' : undefined,
    });
  }

  const bounds = new THREE.Box3(
    new THREE.Vector3(-1, 0, -maxDepth / 2 - 1),
    new THREE.Vector3(totalWidth + 1, MAX_HEIGHT + 1.6, maxDepth / 2 + 1),
  );

  const setSelected = (selection: Selection | null): void => {
    const district = selection ? districts.find((d) => d.group.id === selection.groupId) : undefined;
    const layer = selection?.layerIndex ?? null;
    const items = district ? district.items.filter((item) => item.layer === layer) : [];
    outline.visible = items.length > 0;
    if (!items.length) return;
    const minX = Math.min(...items.map((i) => i.x - i.w / 2));
    const maxX = Math.max(...items.map((i) => i.x + i.w / 2));
    const minZ = Math.min(...items.map((i) => i.z - i.d / 2));
    const maxZ = Math.max(...items.map((i) => i.z + i.d / 2));
    const top = Math.max(...items.map((i) => height(i.bytes)));
    outline.position.set((minX + maxX) / 2, top / 2, (minZ + maxZ) / 2 - maxDepth / 2);
    outline.scale.set(maxX - minX + 0.3, top + 0.2, maxZ - minZ + 0.3);
  };
  setSelected(options.selection);

  return { content: { root, labels, pickables, bounds }, setSelected };
}

/** Bytes of one matrix at a dtype: used by the HUD readout. */
export function matrixBytes(matrix: WeightMatrix, dtype: DtypeKey): number {
  return matrix.stored ? matrix.params * matrix.count * DTYPE_BYTES[dtype] : 0;
}

/** Short "2,048 × 4,096 ×128" style description. */
export function matrixShape(matrix: WeightMatrix): string {
  return (
    matrix.rows.toLocaleString('en-US') +
    ' × ' +
    matrix.cols.toLocaleString('en-US') +
    (matrix.count > 1 ? ' ×' + matrix.count.toLocaleString('en-US') : '')
  );
}

/** Parameters of one matrix, with its copies. */
export function matrixParams(matrix: WeightMatrix): string {
  return formatParams(matrix.params * matrix.count);
}
