/**
 * Shared logic for the Mode 2 forward-pass inspector.
 *
 * Everything here is derived from the backend spec: the pipeline steps are
 * bound to the stable `tensor_flow` keys documented in types.ts, and the
 * illustrative numbers (router weights, sparse-block selection) come from a
 * deterministic seeded generator so a given layer always looks the same.
 */

import type { LayerGroup, TensorFlowStage } from '../../types';
import { isTransformerGroup } from '../../lib/format';
import { accentForBlock, type AccentName } from '../../lib/theme';

/** One step of the animated pipeline. */
export interface PipelineStep {
  /** Stable id used by the visuals to pick a renderer. */
  id: string;
  /** Short label used by the horizontal flow strip. */
  label: string;
  /** Long title shown on the stage panel. */
  stage: string;
  inputShape: string;
  outputShape: string;
  note: string;
  accent: AccentName;
  /** The underlying tensor_flow stages this step covers. */
  stages: TensorFlowStage[];
}

interface StepDef {
  id: string;
  label: string;
  accent: AccentName;
  keys: string[];
}

/**
 * The nine-step block pipeline. A step is emitted only when at least one of
 * its keys exists in the group's tensor_flow, so dense blocks (ffn_in) and
 * MoE blocks (router / experts) each get their own shape.
 */
const STEP_DEFS: StepDef[] = [
  { id: 'input', label: 'Input', accent: 'neutral', keys: ['input'] },
  { id: 'attn_norm', label: 'Norm', accent: 'norm', keys: ['attn_norm'] },
  {
    id: 'qkv',
    label: 'QKV+RoPE',
    accent: 'attention',
    keys: ['q_proj', 'k_proj', 'v_proj', 'q_down', 'q_up', 'kv_down', 'kv_up', 'rope'],
  },
  { id: 'attention', label: 'Attention', accent: 'attention', keys: ['attn_scores'] },
  { id: 'attn_out', label: '+Residual', accent: 'attention', keys: ['o_proj', 'residual_1'] },
  { id: 'ffn_norm', label: 'Norm', accent: 'norm', keys: ['ffn_norm'] },
  { id: 'router', label: 'Router/MoE', accent: 'moe', keys: ['router', 'experts', 'shared_experts'] },
  { id: 'ffn_in', label: 'FFN', accent: 'dense', keys: ['ffn_in'] },
  { id: 'activation', label: 'Activation', accent: 'dense', keys: ['ffn_act'] },
  { id: 'ffn_out', label: 'Output', accent: 'dense', keys: ['ffn_out', 'residual_2'] },
];

/** Short labels for the single-stage groups (embedding / vision / lm head). */
const SHORT_LABELS: Record<string, string> = {
  embed: 'Embedding',
  final_norm: 'Norm',
  lm_head: 'LM head',
  softmax: 'Softmax',
  patch_embed: 'Patches',
  vision_blocks: 'Blocks',
  projector: 'Projector',
};

function placementWord(group: LayerGroup): string {
  return group.norm.placement === 'pre-norm' ? 'pre-attention' : 'post-attention';
}

function stepTitle(group: LayerGroup, id: string): string {
  switch (id) {
    case 'input':
      return 'Residual stream in';
    case 'attn_norm':
      return group.norm.type + ' (' + placementWord(group) + ')';
    case 'qkv':
      return 'QKV projections + RoPE';
    case 'attention':
      return 'Attention pattern';
    case 'attn_out':
      return 'Output projection + residual add';
    case 'ffn_norm':
      return group.norm.type + ' (pre-FFN)';
    case 'router':
      return 'MoE router';
    case 'ffn_in':
      return 'Dense feed-forward';
    case 'activation':
      return group.ffn.activation;
    case 'ffn_out':
      return 'Weighted sum + residual add';
    default:
      return id;
  }
}

/** Build the animated pipeline for a group. */
export function buildSteps(group: LayerGroup): PipelineStep[] {
  const byKey = new Map<string, TensorFlowStage>();
  for (const stage of group.tensor_flow) byKey.set(stage.key, stage);

  if (!isTransformerGroup(group.block_type)) {
    const accent = accentForBlock(group.block_type);
    return group.tensor_flow.map((stage) => ({
      id: stage.key,
      label: SHORT_LABELS[stage.key] ?? stage.stage,
      stage: stage.stage,
      inputShape: stage.input_shape,
      outputShape: stage.output_shape,
      note: stage.note,
      accent,
      stages: [stage],
    }));
  }

  const steps: PipelineStep[] = [];
  for (const def of STEP_DEFS) {
    const matched = def.keys
      .map((key) => byKey.get(key))
      .filter((stage): stage is TensorFlowStage => stage !== undefined);

    if (matched.length === 0) {
      // MoE blocks expose the activation inside each expert rather than as a
      // separate tensor_flow entry, so the step is derived from "experts".
      if (def.id === 'activation' && group.ffn.type === 'moe') {
        const experts = byKey.get('experts');
        if (experts) {
          steps.push({
            id: 'activation',
            label: 'Activation',
            stage: group.ffn.activation + ' (inside each expert)',
            inputShape: experts.output_shape,
            outputShape: experts.output_shape,
            note: 'element-wise ' + group.ffn.activation + ' applied inside each selected expert',
            accent: def.accent,
            stages: [],
          });
        }
      }
      continue;
    }

    const first = matched[0];
    const last = matched[matched.length - 1];
    steps.push({
      id: def.id,
      label: def.label,
      stage: stepTitle(group, def.id),
      inputShape: first.input_shape,
      outputShape: last.output_shape,
      note: matched.map((stage) => stage.note).filter(Boolean).join(' \u00b7 '),
      accent: def.accent,
      stages: matched,
    });
  }
  return steps;
}

/** The attention / FFN explanation that belongs to a step. */
export function stepExplanation(group: LayerGroup, stepId: string): string {
  switch (stepId) {
    case 'input':
      return group.attention.explanation;
    case 'attn_norm':
    case 'qkv':
    case 'attention':
    case 'attn_out':
      return group.attention.explanation;
    case 'ffn_norm':
    case 'router':
    case 'ffn_in':
    case 'activation':
    case 'ffn_out':
      return group.ffn.explanation;
    default:
      return '';
  }
}

/* ------------------------------------------------------------------ */
/* Deterministic pseudo randomness                                      */
/* ------------------------------------------------------------------ */

/** Mulberry32 - small, fast, and stable across reloads. */
export function seededRandom(seed: number): () => number {
  let state = (seed >>> 0) || 1;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function hashString(text: string): number {
  let h = 2166136261;
  for (let i = 0; i < text.length; i += 1) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

/* ------------------------------------------------------------------ */
/* Attention pattern grid                                               */
/* ------------------------------------------------------------------ */

/** Tokens rendered in the attention matrix. */
export const GRID_TOKENS = 12;

export type MaskKind = 'matrix' | 'strip' | 'hidden';

export interface AttentionMask {
  kind: MaskKind;
  /** cells[query][key] - true when the query attends to the key. */
  cells: boolean[][];
  caption: string;
  /** Human readable window size for sliding-window attention. */
  windowLabel: string;
  /** True when the window size is illustrative rather than from the spec. */
  windowIllustrative: boolean;
}

function emptyCells(size: number): boolean[][] {
  return Array.from({ length: size }, () => new Array<boolean>(size).fill(false));
}

/**
 * Build the query -> key mask for the configured attention pattern.
 * The sparse selection uses 2-token blocks purely so the pattern is
 * readable at this size; the caption says so.
 */
export function attentionMask(group: LayerGroup): AttentionMask {
  const size = GRID_TOKENS;
  const cells = emptyCells(size);
  const pattern = group.attention.pattern;
  const windowSize = group.attention.window_size;
  const visualWindow = windowSize && windowSize > 0 ? windowSize : 4;
  const windowIllustrative = !windowSize || windowSize <= 0;

  switch (pattern) {
    case 'causal': {
      for (let i = 0; i < size; i += 1) {
        for (let j = 0; j <= i; j += 1) cells[i][j] = true;
      }
      return {
        kind: 'matrix',
        cells,
        caption: 'Causal mask - query t' + (size - 1) + ' attends to keys t0..t' + (size - 1) + '.',
        windowLabel: '',
        windowIllustrative: false,
      };
    }
    case 'sliding_window': {
      for (let i = 0; i < size; i += 1) {
        for (let j = Math.max(0, i - visualWindow + 1); j <= i; j += 1) cells[i][j] = true;
      }
      return {
        kind: 'matrix',
        cells,
        caption:
          'Sliding window (w=' +
          visualWindow +
          '): query ti attends to the last ' +
          visualWindow +
          ' positions' +
          (windowIllustrative ? ' - window size not disclosed, shown illustratively.' : '.'),
        windowLabel: String(visualWindow),
        windowIllustrative,
      };
    }
    case 'sparse': {
      const rand = seededRandom(hashString(group.id) + 17);
      for (let i = 0; i < size; i += 1) {
        const block = Math.floor(i / 2);
        const own = block;
        const first = 0;
        let picked = -1;
        if (block >= 2) picked = 1 + Math.floor(rand() * (block - 1));
        for (let j = 0; j < size; j += 1) {
          const keyBlock = Math.floor(j / 2);
          if (keyBlock === own || keyBlock === first || keyBlock === picked) cells[i][j] = true;
        }
      }
      return {
        kind: 'matrix',
        cells,
        caption:
          'Block-sparse (illustrative 2-token blocks): own block, first block, one earlier block.',
        windowLabel: '',
        windowIllustrative: false,
      };
    }
    case 'full': {
      for (let i = 0; i < size; i += 1) {
        for (let j = 0; j < size; j += 1) cells[i][j] = true;
      }
      return {
        kind: 'matrix',
        cells,
        caption: 'Full bidirectional attention - every query attends to every key.',
        windowLabel: '',
        windowIllustrative: false,
      };
    }
    case 'linear':
      return {
        kind: 'strip',
        cells,
        caption:
          'Linear attention - no S x S score matrix is materialised, the state is carried in a fixed-size recurrent form.',
        windowLabel: '',
        windowIllustrative: false,
      };
    case 'none':
    default:
      return {
        kind: 'hidden',
        cells,
        caption: 'This block has no attention sub-layer.',
        windowLabel: '',
        windowIllustrative: false,
      };
  }
}

/* ------------------------------------------------------------------ */
/* MoE router                                                           */
/* ------------------------------------------------------------------ */

export interface RouterPlan {
  numExperts: number;
  activeExperts: number;
  sharedExperts: number;
  /** Illustrative router logits, one per expert. */
  weights: number[];
  /** Indices of the experts that win the top-k, in descending weight order. */
  topK: number[];
}

/**
 * Deterministic, illustrative router logits for a layer. The real router
 * weights are not in the spec, so the UI labels this as illustrative.
 */
export function routerPlan(group: LayerGroup, layerIndex: number | null): RouterPlan | null {
  const numExperts = group.ffn.num_experts;
  if (group.ffn.type !== 'moe' || !numExperts || numExperts <= 0) return null;
  const activeExperts = group.ffn.active_experts ?? Math.min(8, numExperts);
  const rand = seededRandom(hashString(group.id) + (layerIndex ?? 0) * 7919 + 13);
  const weights: number[] = [];
  for (let i = 0; i < numExperts; i += 1) weights.push(rand());
  const order = weights
    .map((weight, index) => ({ weight, index }))
    .sort((a, b) => b.weight - a.weight || a.index - b.index);
  return {
    numExperts,
    activeExperts,
    sharedExperts: group.ffn.shared_experts ?? 0,
    weights,
    topK: order.slice(0, activeExperts).map((entry) => entry.index),
  };
}
