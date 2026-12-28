/**
 * What one weight matrix reads and writes for one token in the toy trace.
 *
 * The 3D views follow a single token through a block: the block scene tints
 * the rows of a matrix by the token's input, the dot-product scene multiplies
 * that input by the matrix.  Both go through this map, so a slab and its dot
 * product always show the same numbers.
 */

import type { ToyMatrix, ToyTensor, ToyTrace } from '../../types';

export interface MatrixIO {
  key: string;
  /** The toy matrix, or one copy of it when the key names a stack. */
  matrix: ToyMatrix;
  rows: number;
  cols: number;
  /** Which copy of a stack this is (0 for a plain matrix), and how many there are. */
  copy: number;
  copies: number;
  /** Row-major weights of that copy. */
  weights: Float32Array;
  /** The token's input vector (rows values) and output vector (cols values). */
  input: Float32Array;
  output: Float32Array;
  inputLabel: string;
  outputLabel: string;
}

/** Tensor each toy matrix reads from and writes to (keys of backend/toy.py). */
const IO: Record<string, { input: string; output: string }> = {
  q_proj: { input: 'attn_norm', output: 'q_proj' },
  k_proj: { input: 'attn_norm', output: 'k_proj' },
  v_proj: { input: 'attn_norm', output: 'v_proj' },
  o_proj: { input: 'attn_out', output: 'o_proj' },
  q_down: { input: 'attn_norm', output: 'q_down' },
  q_up: { input: 'q_down', output: 'q_up' },
  kv_down: { input: 'attn_norm', output: 'kv_down' },
  kv_up: { input: 'kv_latent', output: 'kv_up' },
  router: { input: 'ffn_norm', output: 'router' },
  expert_gate_proj: { input: 'ffn_norm', output: 'expert_gate' },
  expert_up_proj: { input: 'ffn_norm', output: 'expert_up' },
  expert_down_proj: { input: 'expert_hidden', output: 'expert_down' },
  shared_gate_proj: { input: 'ffn_norm', output: 'shared_gate' },
  shared_up_proj: { input: 'ffn_norm', output: 'shared_up' },
  shared_down_proj: { input: 'shared_hidden', output: 'shared_down' },
  gate_proj: { input: 'ffn_norm', output: 'ffn_gate' },
  up_proj: { input: 'ffn_norm', output: 'ffn_in' },
  down_proj: { input: 'ffn_act', output: 'ffn_out' },
};

function tensor(trace: ToyTrace, key: string): ToyTensor | undefined {
  return trace.tensors.find((item) => item.key === key);
}

/**
 * One token's row of a tensor.  Routed-expert tensors are stored per token
 * and rank (the order of trace.topk), so a copy that the token did not route
 * to has no row; shared-expert tensors are stored per token and expert.
 */
function row(item: ToyTensor, trace: ToyTrace, token: number, copy: number, routed: boolean): Float32Array | null {
  const width = item.shape[item.shape.length - 1];
  if (!width) return null;
  let index = token;
  if (item.shape.length === 3) {
    if (routed) {
      const rank = trace.topk[token]?.indexOf(copy) ?? -1;
      if (rank < 0) return null;
      index = token * item.shape[1] + rank;
    } else {
      index = token * item.shape[1] + copy;
    }
  }
  const start = index * width;
  if (start < 0 || start + width > item.values.length) return null;
  return new Float32Array(item.values.slice(start, start + width));
}

/**
 * Input and output of a toy matrix for one token, or null when the trace
 * does not have them: a matrix without a toy twin, an expert this token did
 * not route to, or shapes that do not line up.
 */
export function matrixIO(trace: ToyTrace, key: string, token: number, copy = 0): MatrixIO | null {
  const matrix = trace.matrices.find((item) => item.key === key);
  const pair = IO[key];
  if (!matrix || !pair || !Number.isInteger(token) || token < 0 || token >= trace.tokens) return null;
  const stacked = matrix.shape.length === 3;
  const rows = matrix.shape[stacked ? 1 : 0];
  const cols = matrix.shape[stacked ? 2 : 1];
  const copies = stacked ? matrix.shape[0] : 1;
  if (!rows || !cols || copy < 0 || copy >= copies) return null;

  // Without a query latent (no q_lora_rank) W_q reads the normed residual directly.
  const inputKey = key === 'q_up' && !tensor(trace, 'q_down') ? 'attn_norm' : pair.input;
  const input = tensor(trace, inputKey);
  const output = tensor(trace, pair.output);
  if (!input || !output) return null;

  const routed = key.startsWith('expert_');
  const inputRow = row(input, trace, token, copy, routed);
  const outputRow = row(output, trace, token, copy, routed);
  if (!inputRow || !outputRow || inputRow.length !== rows || outputRow.length !== cols) return null;

  const start = copy * rows * cols;
  const weights = new Float32Array(matrix.values.slice(start, start + rows * cols));
  if (weights.length !== rows * cols) return null;

  return {
    key,
    matrix,
    rows,
    cols,
    copy,
    copies,
    weights,
    input: inputRow,
    output: outputRow,
    inputLabel: input.label,
    outputLabel: output.label,
  };
}
