/** Instanced grids of cells coloured by value: the building block of every data scene. */

import * as THREE from 'three';
import { maxAbs, valueColorBoost } from './palette';

export interface CellGrid {
  mesh: THREE.InstancedMesh;
  rows: number;
  cols: number;
  /** World-space size of the whole grid. */
  width: number;
  height: number;
  /** Recolour every cell from a row-major array of values. */
  fill(values: ArrayLike<number>, scale?: number): void;
  /** Recolour one cell; boost > 0 pushes it towards white. */
  paint(row: number, col: number, value: number, boost?: number): void;
  /** Upload the colours changed since the last commit. */
  commit(): void;
}

export interface CellGridOptions {
  rows: number;
  cols: number;
  /** Edge of one cell and gap between cells, in world units. */
  cell: number;
  gap: number;
  /** Thickness of the cells along the grid normal. */
  depth: number;
  /** 'xz' lies on the floor (rows along z), 'xy' stands as a wall (rows along y, top row first). */
  plane: 'xz' | 'xy';
  /** Attached to the mesh as userData.pick; the hit carries instanceId = row * cols + col. */
  pick?: unknown;
}

/**
 * A rows x cols grid of thin boxes with one colour per cell.  The grid is
 * centred on its local origin; callers position it through the mesh.
 */
export function buildCells(options: CellGridOptions): CellGrid {
  const { rows, cols, cell, gap, depth, plane } = options;
  const step = cell + gap;
  const width = cols * step - gap;
  const height = rows * step - gap;
  const geometry =
    plane === 'xz' ? new THREE.BoxGeometry(cell, depth, cell) : new THREE.BoxGeometry(cell, cell, depth);
  const material = new THREE.MeshBasicMaterial({ color: 0xffffff });
  const mesh = new THREE.InstancedMesh(geometry, material, rows * cols);
  const matrix = new THREE.Matrix4();
  for (let r = 0; r < rows; r += 1) {
    for (let c = 0; c < cols; c += 1) {
      const x = (c - (cols - 1) / 2) * step;
      const v = (r - (rows - 1) / 2) * step;
      if (plane === 'xz') matrix.makeTranslation(x, 0, v);
      else matrix.makeTranslation(x, -v, 0);
      mesh.setMatrixAt(r * cols + c, matrix);
    }
  }
  mesh.instanceMatrix.needsUpdate = true;
  mesh.computeBoundingBox();
  mesh.computeBoundingSphere();
  if (options.pick !== undefined) mesh.userData.pick = options.pick;

  const scratch = new THREE.Color();
  let scale = 1;
  let dirty = false;

  const paint = (row: number, col: number, value: number, boost = 0): void => {
    valueColorBoost(value, scale, boost, scratch);
    mesh.setColorAt(row * cols + col, scratch);
    dirty = true;
  };

  return {
    mesh,
    rows,
    cols,
    width,
    height,
    fill(values, nextScale) {
      scale = nextScale ?? (maxAbs(values) || 1);
      for (let r = 0; r < rows; r += 1) for (let c = 0; c < cols; c += 1) paint(r, c, values[r * cols + c] ?? 0);
    },
    paint,
    commit() {
      if (!dirty) return;
      dirty = false;
      if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    },
  };
}

/** Read a toy trace's tensors and matrices into typed arrays. */
export function readToy(item: { shape: number[]; values: number[] }): { shape: number[]; values: Float32Array } {
  return { shape: item.shape, values: new Float32Array(item.values) };
}
