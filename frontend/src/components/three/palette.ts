/** Colours shared by every 3D scene. */

import * as THREE from 'three';
import { ACCENT_HEX, type AccentName } from '../../lib/theme';

export function accentColor(accent: AccentName): THREE.Color {
  return new THREE.Color(ACCENT_HEX[accent]);
}

const POSITIVE = new THREE.Color('#22d3ee');
const NEGATIVE = new THREE.Color('#a78bfa');
const ZERO = new THREE.Color('#16161a');
const WHITE = new THREE.Color('#ffffff');

/**
 * Signed value -> colour: cyan for positive, violet for negative, near-black
 * around zero.  "scale" is the largest magnitude in the tensor.
 */
export function valueColor(value: number, scale: number, out: THREE.Color): THREE.Color {
  const t = scale > 0 ? Math.min(1, Math.abs(value) / scale) : 0;
  return out.copy(ZERO).lerp(value >= 0 ? POSITIVE : NEGATIVE, Math.pow(t, 0.7));
}

/** valueColor, then a push towards white (0..1) for highlights. */
export function valueColorBoost(value: number, scale: number, boost: number, out: THREE.Color): THREE.Color {
  valueColor(value, scale, out);
  return boost > 0 ? out.lerp(WHITE, Math.min(1, boost)) : out;
}

export function maxAbs(values: ArrayLike<number>): number {
  let max = 0;
  for (let i = 0; i < values.length; i += 1) {
    const v = Math.abs(values[i]);
    if (v > max) max = v;
  }
  return max;
}
