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

/** One stored weight tensor, or a stack of identical ones (e.g. experts). */
export interface WeightMatrix {
  key: string;
  label: string;
  role: 'attention' | 'ffn' | 'router' | 'norm' | 'embedding' | 'head' | 'vision';
  rows: number;
  cols: number;
  /** Parameters of one copy. */
  params: number;
  /** Copies the architecture defines (n_experts for a routed expert matrix). */
  count: number;
  /** Copies one token reads. */
  active_count: number;
  dtype: string;
  bytes: number;
  active_bytes: number;
  /** False for a matrix that shares its storage with another one (tied LM head). */
  stored: boolean;
  note: string;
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
  /** Every weight matrix of one block, with exact shapes. */
  weights: WeightMatrix[];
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
/** Architecture dimensions, either of the real model or of its toy twin. */
export interface ToyDims {
  hidden_size: number;
  num_heads: number;
  num_kv_heads: number;
  head_dim: number;
  intermediate_size: number;
  expert_intermediate_size: number;
  shared_intermediate_size: number;
  num_experts: number;
  active_experts: number;
  shared_experts: number;
  q_lora_rank: number;
  kv_lora_rank: number;
  qk_nope_head_dim: number;
  qk_rope_head_dim: number;
  v_head_dim: number;
}

/** One attention head of the toy block and what its weights were built to do. */
export interface ToyHead {
  index: number;
  label: string;
  planted: boolean;
}

/** An activation tensor of the toy forward pass (row-major, rounded). */
export interface ToyTensor {
  key: string;
  label: string;
  shape: number[];
  values: number[];
}

/** A toy weight matrix, or a stack of them ([count, rows, cols]). */
export interface ToyMatrix {
  key: string;
  label: string;
  shape: number[];
  values: number[];
}

/** Forward pass of one transformer block at toy scale (see backend/toy.py). */
export interface ToyTrace {
  group_id: string;
  attention_kind: string;
  ffn_type: 'dense' | 'moe';
  norm_type: string;
  activation: string;
  rope: boolean;
  tokens: number;
  real: ToyDims;
  toy: ToyDims;
  scale_note: string;
  planted_note: string;
  heads: ToyHead[];
  tensors: ToyTensor[];
  matrices: ToyMatrix[];
  /** Experts the router picked per token, and their weights. */
  topk: number[][];
  topk_weights: number[][];
}

/** One toy trace per transformer group of a model. */
export interface ToyBundle {
  version: string;
  model_name: string;
  seed: number;
  traces: ToyTrace[];
}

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
