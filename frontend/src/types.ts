/**
 * TypeScript mirror of backend/schemas.py (ArchitectureSpec).
 * Keep the two in sync: every numeric field here is computed by the
 * backend analyzer and never comes from an LLM.
 */

export type SourceType = 'huggingface' | 'paper_url' | 'hybrid';
export type BlockType =
  | 'embedding'
  | 'dense_transformer'
  | 'moe_transformer'
  | 'sparse_attention'
  | 'vision_encoder'
  | 'lm_head';
export type FFNType = 'dense' | 'moe';
export type NormPlacement = 'pre-norm' | 'post-norm';
export type AttentionPattern = 'causal' | 'sliding_window' | 'sparse' | 'full' | 'linear' | 'none';
export type Generator = 'llm' | 'deterministic' | 'preset';
export type ParamsSource = 'safetensors_index' | 'config_formula' | 'reported';

export const NOT_DISCLOSED = 'Not disclosed';

export interface AttentionSpec {
  type: string;
  pattern: AttentionPattern;
  num_heads: number | null;
  num_kv_heads: number | null;
  head_dim: number | null;
  rope_type: string | null;
  window_size: number | null;
  explanation: string;
}

export interface FFNSpec {
  type: FFNType;
  activation: string;
  num_experts: number | null;
  active_experts: number | null;
  shared_experts: number | null;
  intermediate_size: number | null;
  explanation: string;
}

export interface NormSpec {
  type: string;
  placement: NormPlacement;
}

/**
 * One stage of a block's forward pass. `key` is a stable id the inspector
 * binds to its animated pipeline:
 *   input, attn_norm, q_proj, k_proj, v_proj, q_down, q_up, kv_down, kv_up,
 *   rope, attn_scores, o_proj, residual_1, ffn_norm, router, experts,
 *   shared_experts, ffn_in, ffn_act, ffn_out, residual_2,
 *   embed, final_norm, lm_head, softmax, patch_embed, vision_blocks, projector
 */
export interface TensorFlowStage {
  key: string;
  stage: string;
  input_shape: string;
  output_shape: string;
  note: string;
}

export interface Equation {
  label: string;
  formula: string;
}

export interface LayerGroup {
  id: string;
  name: string;
  /** Explicit layer numbers; empty for embedding / vision / lm_head groups. */
  layer_indices: number[];
  block_type: BlockType;
  attention: AttentionSpec;
  ffn: FFNSpec;
  norm: NormSpec;
  tensor_flow: TensorFlowStage[];
  equations: Equation[];
  param_count: number;
  active_param_count: number;
  repeat: number;
  dtype: string;
}

export interface Metrics {
  total_params: number;
  active_params: number;
  num_layers: number;
  hidden_size: number;
  vocab_size: number;
  context_length: number;
  kv_cache_bytes_per_token: number;
  num_attention_heads: number | null;
  num_kv_heads: number | null;
  head_dim: number | null;
  num_experts: number | null;
  active_experts: number | null;
  shared_experts: number | null;
  dense_layers: number | null;
  moe_layers: number | null;
  dtype: string | null;
  params_source: ParamsSource;
  total_params_computed: number | null;
  active_params_computed: number | null;
  kv_cache_formula: string;
  kv_cache_dtype: string | null;
}

export interface TrainingSpecs {
  optimizer: string;
  precision: string;
  schedule: string;
  post_training: string;
  notes: string;
}

export interface SourceInfo {
  model_id: string | null;
  url: string | null;
  revision: string | null;
  readme_url: string | null;
  title: string | null;
  files_fetched: string[];
  /** field -> sentence quoted from the source (paper path). */
  evidence: Record<string, string>;
}

export interface ArchitectureSpec {
  model_name: string;
  source_type: SourceType;
  summary: string;
  metrics: Metrics;
  layer_groups: LayerGroup[];
  training_specs: TrainingSpecs;
  source: SourceInfo;
  generator: Generator;
  /** Model that wrote the prose, when an LLM produced it. */
  generator_model: string | null;
  generated_at: string;
  warnings: string[];
  cache_hit: boolean;
}

/**
 * An OpenAI-compatible endpoint a visitor sends with one request (bring your
 * own key). The server uses it for that request only and never stores the key.
 */
export interface LLMConfig {
  base_url: string;
  model: string;
  api_key: string;
}

/** Answer of POST /api/llm/verify (the settings panel's "Test connection"). */
export interface LLMVerifyResult {
  ok: boolean;
  model: string;
  /** Text the model replied with, when the call succeeded. */
  reply: string;
  /** Why the call failed, with the key scrubbed. */
  error: string;
}
