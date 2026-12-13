/** Activation curves for the inspector and the detail drawer. */

export type ActivationKey = 'silu' | 'gelu' | 'swiglu' | 'relu' | 'tanh' | 'sigmoid';

export interface ActivationInfo {
  key: ActivationKey;
  name: string;
  formula: string;
}

function sigmoid(x: number): number {
  return 1 / (1 + Math.exp(-x));
}

/** Abramowitz-Stegun 7.1.26 approximation of erf(x). */
function erf(x: number): number {
  const sign = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * ax);
  const y =
    1 -
    (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t) *
      Math.exp(-ax * ax);
  return sign * y;
}

/**
 * The plot range is derived from the function itself by the curve component,
 * so no fixed y-range is stored here.
 */
export const ACTIVATIONS: Record<ActivationKey, ActivationInfo> = {
  silu: { key: 'silu', name: 'SiLU', formula: 'SiLU(x) = x · σ(x)' },
  swiglu: { key: 'swiglu', name: 'SwiGLU', formula: 'SwiGLU(x) = SiLU(x) · x   (gate = up = x)' },
  gelu: { key: 'gelu', name: 'GELU', formula: 'GELU(x) = 0.5x · (1 + erf(x / √2))' },
  relu: { key: 'relu', name: 'ReLU', formula: 'ReLU(x) = max(0, x)' },
  tanh: { key: 'tanh', name: 'Tanh', formula: 'tanh(x)' },
  sigmoid: { key: 'sigmoid', name: 'Sigmoid', formula: 'σ(x) = 1 / (1 + e^-x)' },
};

export function activationFn(key: ActivationKey): (x: number) => number {
  switch (key) {
    case 'silu':
      return (x) => x * sigmoid(x);
    case 'swiglu':
      return (x) => x * sigmoid(x) * x;
    case 'gelu':
      return (x) => 0.5 * x * (1 + erf(x / Math.SQRT2));
    case 'relu':
      return (x) => Math.max(0, x);
    case 'tanh':
      return (x) => Math.tanh(x);
    case 'sigmoid':
      return (x) => sigmoid(x);
  }
}

/** Map a backend activation label ("SwiGLU", "GELU", "SiLU", ...) to a curve. */
export function activationKey(label: string | null | undefined): ActivationKey {
  const v = (label ?? '').toLowerCase();
  if (v.includes('swiglu')) return 'swiglu';
  if (v.includes('gelu')) return 'gelu';
  if (v.includes('silu') || v.includes('swish')) return 'silu';
  if (v.includes('relu')) return 'relu';
  if (v.includes('tanh')) return 'tanh';
  if (v.includes('sigmoid') || v.includes('glu')) return 'sigmoid';
  return 'silu';
}
