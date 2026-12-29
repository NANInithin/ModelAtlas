import type { ArchitectureSpec, Generator, LLMConfig, LLMVerifyResult, SourceType, ToyBundle } from '../types';
import bundledIndex from '../presets/index.json';
import qwen from '../presets/qwen3-30b-a3b.json';
import deepseek from '../presets/deepseek-v3.json';
import minimax from '../presets/minimax-m4.json';

export interface PresetEntry {
  id: string;
  /** Bundled index only: the preset's JSON file. */
  file?: string;
  description: string;
  /** Toy-scale forward pass bundled with the preset, when there is one. */
  toy?: string;
  /** What the backend adds to a manifest entry (/api/presets). */
  model_name?: string;
  source_type?: SourceType;
  total_params?: number;
  active_params?: number;
  num_layers?: number;
  generator?: Generator;
}

/** One model the signed-in account saved to its registry (/api/registry). */
export interface RegistryEntry {
  id: string;
  model_name: string;
  source_type: SourceType;
  model_id: string | null;
  url: string | null;
  total_params: number;
  active_params: number;
  num_layers: number;
  generator: Generator;
  /** When it was saved (UTC, ISO 8601). */
  saved_at: string;
}

export interface Health {
  status: string;
  llm_configured: boolean;
  model: string;
  base_url: string;
  api_key_set?: boolean;
  presets: number;
}

export interface AnalyzeRequest {
  model_id?: string;
  url?: string;
  force_refresh?: boolean;
  /** The visitor's endpoint; the server uses it for this request only. */
  llm?: LLMConfig;
}

export interface SessionStatus {
  email: string | null;
}

export class ApiError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

const WRITE_HEADERS = { 'Content-Type': 'application/json', 'X-ModelAtlas-Request': '1' };

/** Presets are bundled so the UI works with the backend offline. */
const BUNDLED: Record<string, unknown> = {
  'qwen3-30b-a3b': qwen,
  'deepseek-v3': deepseek,
  'minimax-m4': minimax,
};
const BUNDLED_INDEX = bundledIndex as PresetEntry[];

function asSpec(value: unknown): ArchitectureSpec {
  return value as ArchitectureSpec;
}

async function apiRequest(path: string, init?: RequestInit): Promise<Response> {
  const response = await fetch(path, init);
  if (!response.ok) {
    let detail = response.status + ' ' + response.statusText;
    try {
      const body = (await response.json()) as { detail?: unknown };
      if (typeof body.detail === 'string') detail = body.detail;
      else if (Array.isArray(body.detail)) detail = body.detail.map((d) => JSON.stringify(d)).join('; ');
    } catch {
      /* keep the status line */
    }
    throw new ApiError(response.status, detail);
  }
  return response;
}

async function getJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await apiRequest(path, init);
  return (await response.json()) as T;
}

export async function fetchSession(): Promise<SessionStatus> {
  try {
    return await getJson<SessionStatus>('/api/auth/session');
  } catch {
    return { email: null };
  }
}

export async function signIn(email: string, password: string): Promise<SessionStatus> {
  return getJson<SessionStatus>('/api/auth/login', {
    method: 'POST',
    headers: WRITE_HEADERS,
    body: JSON.stringify({ email, password }),
  });
}

export async function signOut(): Promise<void> {
  await apiRequest('/api/auth/logout', { method: 'POST', headers: WRITE_HEADERS });
}

export async function fetchHealth(): Promise<Health | null> {
  try {
    return await getJson<Health>('/api/health');
  } catch {
    return null;
  }
}

export async function listPresets(): Promise<PresetEntry[]> {
  try {
    return await getJson<PresetEntry[]>('/api/presets');
  } catch {
    return BUNDLED_INDEX;
  }
}

export async function loadPreset(id: string): Promise<ArchitectureSpec> {
  try {
    return asSpec(await getJson<unknown>('/api/presets/' + encodeURIComponent(id)));
  } catch (error) {
    const bundled = BUNDLED[id];
    if (bundled) return asSpec(bundled);
    throw error;
  }
}

/** Toy forward passes are bundled like the presets, but loaded only on demand. */
const BUNDLED_TOY: Record<string, () => Promise<{ default: unknown }>> = {
  'qwen3-30b-a3b': () => import('../presets/qwen3-30b-a3b.toy.json'),
  'deepseek-v3': () => import('../presets/deepseek-v3.toy.json'),
  'minimax-m4': () => import('../presets/minimax-m4.toy.json'),
};

/**
 * Toy-scale forward pass of a model's blocks (see backend/toy.py): bundled
 * with a preset, computed by the backend for any other Hugging Face model.
 * Resolves to null when there is none (paper-only models, backend offline).
 */
export async function loadToy(spec: ArchitectureSpec, presetId: string | null): Promise<ToyBundle | null> {
  const bundled = presetId ? BUNDLED_TOY[presetId] : undefined;
  if (presetId && bundled) {
    try {
      return (await getJson<unknown>('/api/presets/' + encodeURIComponent(presetId) + '/toy')) as ToyBundle;
    } catch {
      try {
        return (await bundled()).default as ToyBundle;
      } catch {
        return null;
      }
    }
  }
  const modelId = spec.source.model_id;
  if (!modelId) return null;
  try {
    return (await getJson<unknown>('/api/toy', {
      method: 'POST',
      headers: WRITE_HEADERS,
      body: JSON.stringify({ model_id: modelId }),
    })) as ToyBundle;
  } catch {
    return null;
  }
}

// --- per-account registry (backend/registry.py) ---------------------------

/** The signed-in account's saved models; empty when nobody is signed in or the backend is offline. */
export async function listRegistry(): Promise<RegistryEntry[]> {
  try {
    return await getJson<RegistryEntry[]>('/api/registry', { headers: WRITE_HEADERS });
  } catch {
    return [];
  }
}

export async function loadRegistryEntry(id: string): Promise<ArchitectureSpec> {
  return asSpec(await getJson<unknown>('/api/registry/' + encodeURIComponent(id), { headers: WRITE_HEADERS }));
}

/** Save a compiled spec; saving the same model again replaces its entry. */
export async function saveToRegistry(spec: ArchitectureSpec): Promise<RegistryEntry> {
  return getJson<RegistryEntry>('/api/registry', {
    method: 'POST',
    headers: WRITE_HEADERS,
    body: JSON.stringify(spec),
  });
}

export async function deleteRegistryEntry(id: string): Promise<void> {
  await apiRequest('/api/registry/' + encodeURIComponent(id), { method: 'DELETE', headers: WRITE_HEADERS });
}

export async function analyze(request: AnalyzeRequest): Promise<ArchitectureSpec> {
  return asSpec(
    await getJson<unknown>('/api/analyze', {
      method: 'POST',
      headers: WRITE_HEADERS,
      body: JSON.stringify(request),
    }),
  );
}

/**
 * "Test connection": try an endpoint with a one-line prompt.
 *
 * A provider failure is a normal answer (ok is false with the reason); only
 * a malformed or disallowed endpoint, or an unreachable backend, throws.
 */
export async function verifyLLM(llm: LLMConfig): Promise<LLMVerifyResult> {
  return getJson<LLMVerifyResult>('/api/llm/verify', {
    method: 'POST',
    headers: WRITE_HEADERS,
    body: JSON.stringify({ llm }),
  });
}

/** Split free text into a model id and/or a URL. */
export function parseQuery(query: string): AnalyzeRequest {
  const tokens = query.trim().split(/\s+/).filter(Boolean);
  const request: AnalyzeRequest = {};
  for (const token of tokens) {
    if (/^https?:\/\//i.test(token)) {
      if (!request.url) request.url = token;
    } else if (!request.model_id) {
      request.model_id = token.replace(/^huggingface\.co\//i, '').replace(/^hf\.co\//i, '').replace(/\/+$/, '');
    }
  }
  return request;
}
