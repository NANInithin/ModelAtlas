/**
 * One dot product at toy scale: the token's input vector on the left, the
 * weight matrix as a wall of cells, the output vector on top.
 *
 * A sweep runs down each column of the wall, multiplying by the input and
 * accumulating into the output cell.  The finished cell takes its value from
 * the trace, which Python computed; the browser's own x·W is compared with
 * it and the largest gap is reported, so the picture can be checked.
 */

import * as THREE from 'three';
import type { LayerGroup, ToyTrace } from '../../types';
import { buildCells } from './cells';
import type { LabelItem, Pick, SceneContent, Tick } from './engine';
import { matrixIO, type MatrixIO } from './io';
import { maxAbs } from './palette';
import { matrixParams, matrixShape } from './skyline';

export interface MicroOptions {
  group: LayerGroup;
  trace: ToyTrace;
  /** Matrix key (see io.ts) and which copy of a stack. */
  key: string;
  copy: number;
  token: number;
}

export interface MicroModel {
  content: SceneContent;
  io: MatrixIO;
  /** Largest gap between the browser's x·W and the trace's output, and the output's scale. */
  deviation: number;
  scale: number;
  setHovered(pick: Pick | null): void;
  /** Start the sweep again from the first column. */
  restart(): void;
}

const GAP = 0.04;
/** Seconds the sweep spends on the whole wall, and the pause before it repeats. */
const SWEEP_SECONDS = 3.2;
const HOLD_SECONDS = 1.6;

interface Hovered {
  which: 'wall' | 'input' | 'output';
  row: number;
  col: number;
}

export function buildMicro(options: MicroOptions): MicroModel | null {
  const { group, trace, key, copy, token } = options;
  const io = matrixIO(trace, key, token, copy);
  if (!io) return null;
  const real = group.weights.find((matrix) => matrix.key === key) ?? null;

  const root = new THREE.Group();
  const labels: LabelItem[] = [];
  const pickables: THREE.Object3D[] = [];

  // --- the wall, the input column, the output row -------------------------
  const pitch = Math.min(0.3, 9.2 / Math.max(io.rows, io.cols, 8));
  const cell = pitch - GAP;
  const depth = Math.min(0.12, cell);
  const wall = buildCells({ rows: io.rows, cols: io.cols, cell, gap: GAP, depth, plane: 'xy', pick: { kind: 'cell', which: 'wall' } });
  const width = wall.width;
  const height = wall.height;
  const inputX = -width / 2 - 0.5 - cell / 2;
  const outputY = height + 0.5 + cell / 2;
  wall.mesh.position.set(0, height / 2, 0);
  const input = buildCells({ rows: io.rows, cols: 1, cell, gap: GAP, depth, plane: 'xy', pick: { kind: 'cell', which: 'input' } });
  input.mesh.position.set(inputX, height / 2, 0);
  const output = buildCells({ rows: 1, cols: io.cols, cell, gap: GAP, depth, plane: 'xy', pick: { kind: 'cell', which: 'output' } });
  output.mesh.position.set(0, outputY, 0);
  for (const grid of [wall, input, output]) {
    root.add(grid.mesh);
    pickables.push(grid.mesh);
  }

  wall.fill(io.weights, maxAbs(io.weights) || 1);
  wall.commit();
  input.fill(io.input, maxAbs(io.input) || 1);
  input.commit();
  const scale = maxAbs(io.output) || 1;
  output.fill(new Float32Array(io.cols), scale);
  output.commit();

  // --- labels -------------------------------------------------------------
  const stack = io.copies > 1 ? (key.startsWith('shared_') ? ' · shared expert ' + copy : ' · expert ' + copy) : '';
  const matrixName = io.matrix.label.replace(/\s*\(.*\)$/, '');
  // The readout starts with its final text so the first framing knows its width.
  const readout: LabelItem = { text: 'y = x·W', position: new THREE.Vector3(width / 2 + 0.25, outputY, 0), align: 'left', color: '#f4f4f5' };
  labels.push(
    // The input is named above its column, clear of the captions under the wall.
    { text: 'x · ' + io.inputLabel + ' · t' + token, position: new THREE.Vector3(inputX, height + 0.25, 0) },
    { text: 'y · ' + io.outputLabel + ' · t' + token, position: new THREE.Vector3(0, outputY + 0.5, 0), color: '#e4e4e7' },
    { text: matrixName + stack + ' · toy ' + io.rows + '×' + io.cols, position: new THREE.Vector3(0, -0.4, 0), color: '#22d3ee' },
    { text: 'y[j] = Σᵢ x[i]·W[i,j]', position: new THREE.Vector3(0, -1.02, 0) },
    readout,
  );
  if (real) {
    labels.push({
      text: 'real: ' + real.label.replace(/\s*\(.*\)$/, '') + ' · ' + matrixShape(real) + ' · ' + matrixParams(real) + ' params',
      position: new THREE.Vector3(0, -1.64, 0),
    });
  }

  // --- the sweep ----------------------------------------------------------
  const perColumn = Math.min(0.11, Math.max(0.035, SWEEP_SECONDS / io.cols));
  let column = 0;
  let sweep = 0;
  let hold = 0;
  let lastInputRow = -1;
  let revealed = false;
  let hovered: Hovered | null = null;

  const commit = (): void => {
    wall.commit();
    input.commit();
    output.commit();
  };
  const resetOutput = (): void => {
    for (let col = 0; col < io.cols; col += 1) output.paint(0, col, 0);
    readout.text = '';
  };
  const revealAll = (): void => {
    for (let col = 0; col < io.cols; col += 1) output.paint(0, col, io.output[col]);
    readout.text = 'y = x·W';
    revealed = true;
    commit();
  };
  /** Leave a column as the trace has it: plain weights, the final output value. */
  const finishColumn = (col: number): void => {
    for (let row = 0; row < io.rows; row += 1) wall.paint(row, col, io.weights[row * io.cols + col], 0);
    output.paint(0, col, io.output[col]);
    if (lastInputRow >= 0) input.paint(lastInputRow, 0, io.input[lastInputRow], 0);
    lastInputRow = -1;
    commit();
  };

  const tick: Tick = (_time, dt) => {
    if (dt <= 0) {
      // Reduced motion: no sweep, everything is shown at once.
      if (!revealed) revealAll();
      return;
    }
    if (column >= io.cols) {
      hold += dt;
      if (hold < HOLD_SECONDS) return;
      hold = 0;
      column = 0;
      sweep = 0;
      resetOutput();
    }
    sweep += dt / perColumn;
    if (sweep >= 1) {
      finishColumn(column);
      column += 1;
      sweep = 0;
      return;
    }
    const at = sweep * io.rows;
    const head = Math.min(io.rows - 1, Math.floor(at));
    for (let row = 0; row < io.rows; row += 1) {
      const boost = Math.max(0, 1 - Math.abs(row - at) / 2.5) * 0.6;
      wall.paint(row, column, io.weights[row * io.cols + column], boost);
    }
    // What the sweep has accumulated so far in this column.
    let partial = 0;
    for (let row = 0; row < head; row += 1) partial += io.input[row] * io.weights[row * io.cols + column];
    output.paint(0, column, partial);
    if (head !== lastInputRow) {
      if (lastInputRow >= 0) input.paint(lastInputRow, 0, io.input[lastInputRow], 0);
      input.paint(head, 0, io.input[head], 0.55);
      lastInputRow = head;
    }
    readout.text = 'j=' + column + '  y=' + io.output[column].toFixed(3);
    commit();
  };

  // --- hover --------------------------------------------------------------
  const paintCell = (target: Hovered, boost: number): void => {
    if (target.which === 'wall') wall.paint(target.row, target.col, io.weights[target.row * io.cols + target.col], boost);
    else if (target.which === 'input') input.paint(target.row, 0, io.input[target.row], boost);
    else output.paint(0, target.col, io.output[target.col], boost);
  };
  const locate = (pick: Pick | null): Hovered | null => {
    const data = pick?.data as { kind?: string; which?: string } | undefined;
    if (!pick || data?.kind !== 'cell' || pick.instanceId === null) return null;
    const id = pick.instanceId;
    if (data.which === 'wall') return { which: 'wall', row: Math.floor(id / io.cols), col: id % io.cols };
    if (data.which === 'input') return { which: 'input', row: id, col: 0 };
    if (data.which === 'output') return { which: 'output', row: 0, col: id };
    return null;
  };
  const setHovered = (pick: Pick | null): void => {
    const next = locate(pick);
    if (next?.which === hovered?.which && next?.row === hovered?.row && next?.col === hovered?.col) return;
    if (hovered) paintCell(hovered, 0);
    hovered = next;
    if (hovered) paintCell(hovered, 0.45);
    commit();
  };

  // --- cross-check: the browser's own x·W against the trace ---------------
  let deviation = 0;
  for (let col = 0; col < io.cols; col += 1) {
    let sum = 0;
    for (let row = 0; row < io.rows; row += 1) sum += io.input[row] * io.weights[row * io.cols + col];
    deviation = Math.max(deviation, Math.abs(sum - io.output[col]));
  }

  return {
    content: { root, labels, tick, pickables, view: new THREE.Vector3(0.12, 0.22, 1) },
    io,
    deviation,
    scale,
    setHovered,
    restart() {
      column = 0;
      sweep = 0;
      hold = 0;
      revealed = false;
      resetOutput();
      commit();
    },
  };
}

/** Tooltip text for a hovered cell. */
export function cellTooltip(io: MatrixIO, pick: Pick): string | null {
  const data = pick.data as { kind?: string; which?: string };
  if (data.kind !== 'cell' || pick.instanceId === null) return null;
  const id = pick.instanceId;
  if (data.which === 'wall') {
    const row = Math.floor(id / io.cols);
    const col = id % io.cols;
    return 'W[' + row + ', ' + col + '] = ' + io.weights[id].toFixed(3);
  }
  if (data.which === 'input') return 'x[' + id + '] = ' + io.input[id].toFixed(3);
  if (data.which === 'output') return 'y[' + id + '] = ' + io.output[id].toFixed(3);
  return null;
}
