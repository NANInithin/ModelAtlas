import type { BlockType, FFNType } from '../types';

/**
 * Accent palette. Cyan = attention, violet = MoE, emerald = dense /
 * activations, amber = norms / embeddings, rose = vision.
 */
export type AccentName = 'attention' | 'moe' | 'dense' | 'norm' | 'vision' | 'neutral';

export const ACCENT_HEX: Record<AccentName, string> = {
  attention: '#22d3ee',
  moe: '#a78bfa',
  dense: '#34d399',
  norm: '#fbbf24',
  vision: '#fb7185',
  neutral: '#a1a1aa',
};

export const BLOCK_ACCENT: Record<BlockType, AccentName> = {
  embedding: 'norm',
  lm_head: 'norm',
  dense_transformer: 'dense',
  moe_transformer: 'moe',
  sparse_attention: 'attention',
  vision_encoder: 'vision',
};

export const BLOCK_LABEL: Record<BlockType, string> = {
  embedding: 'Embedding',
  dense_transformer: 'Dense transformer',
  moe_transformer: 'MoE transformer',
  sparse_attention: 'Sparse / windowed attention',
  vision_encoder: 'Vision encoder',
  lm_head: 'LM head',
};

export function accentForBlock(blockType: BlockType): AccentName {
  return BLOCK_ACCENT[blockType] ?? 'neutral';
}

export function accentForFFN(type: FFNType): AccentName {
  return type === 'moe' ? 'moe' : 'dense';
}

/** rgba() string for translucent fills of an accent. */
export function accentAlpha(accent: AccentName, alpha: number): string {
  const hex = ACCENT_HEX[accent].replace('#', '');
  const r = parseInt(hex.slice(0, 2), 16);
  const g = parseInt(hex.slice(2, 4), 16);
  const b = parseInt(hex.slice(4, 6), 16);
  return 'rgba(' + r + ', ' + g + ', ' + b + ', ' + alpha + ')';
}

/** Font stacks of the app (index.css), for text drawn on a canvas. */
export const FONT_SANS = "Inter, ui-sans-serif, system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif";
export const FONT_MONO = "'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace";

export const UI = {
  bg: '#09090b',
  panel: '#0e0e11',
  raised: '#141417',
  line: '#27272a',
  lineSoft: '#1f1f23',
  text: '#e4e4e7',
  textMuted: '#a1a1aa',
  textFaint: '#71717a',
};
