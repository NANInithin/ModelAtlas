/**
 * One line that names an architecture: its family, its attention, and how
 * much of it one token reads.  Every part is derived from the spec.
 */

import type { ArchitectureSpec, LayerGroup } from '../types';

/** "GQA (grouped-query attention)" with 32 heads over 4 -> "GQA 32/4". */
function attentionName(group: LayerGroup): string {
  const { type, pattern, num_heads, num_kv_heads, window_size: window } = group.attention;
  const name = type.includes('(') ? type.slice(0, type.indexOf('(')).trim() : type.trim();
  const parts = [name || 'attention'];
  if (num_heads && num_kv_heads && num_kv_heads !== num_heads) parts.push(num_heads + '/' + num_kv_heads);
  if (pattern === 'sliding_window') parts.push(window ? 'window ' + window.toLocaleString('en-US') : 'windowed');
  else if (pattern === 'sparse') parts.push('sparse');
  else if (pattern === 'linear') parts.push('linear');
  return parts.join(' ');
}

/**
 * e.g. "MoE · 128 experts, top-8 · GQA 32/4 · 48 layers · 11% active",
 * "Dense · GQA 32/8 · 16 layers · 100% active" or
 * "Hybrid: 3 dense + 58 MoE · 256 experts, top-8 + 1 shared · MLA · 61 layers · 6% active".
 */
export function architectureSignature(spec: ArchitectureSpec): string {
  const stack = spec.layer_groups.filter((group) => group.layer_indices.length > 0);
  if (!stack.length) return '';
  const layers = (moe: boolean): number =>
    stack.reduce((count, group) => (group.ffn.type === 'moe' === moe ? count + group.layer_indices.length : count), 0);
  const moe = layers(true);
  const dense = layers(false);
  const parts = [moe === 0 ? 'Dense' : dense === 0 ? 'MoE' : 'Hybrid: ' + dense + ' dense + ' + moe + ' MoE'];

  // The mixture of experts that holds the most layers.
  const experts = stack
    .filter((group) => group.ffn.type === 'moe')
    .sort((a, b) => b.layer_indices.length - a.layer_indices.length)[0];
  if (experts?.ffn.num_experts) {
    let text = experts.ffn.num_experts + ' experts';
    if (experts.ffn.active_experts) text += ', top-' + experts.ffn.active_experts;
    if (experts.ffn.shared_experts) text += ' + ' + experts.ffn.shared_experts + ' shared';
    parts.push(text);
  }

  const names = Array.from(new Set(stack.map(attentionName)));
  parts.push(names.slice(0, 2).join(' + ') + (names.length > 2 ? ' + …' : ''));

  const metrics = spec.metrics;
  if (metrics.num_layers) parts.push(metrics.num_layers + ' layers');
  if (metrics.total_params > 0) parts.push(Math.round((100 * metrics.active_params) / metrics.total_params) + '% active');
  return parts.join(' · ');
}
