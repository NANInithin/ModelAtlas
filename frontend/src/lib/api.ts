import type { ArchitectureSpec, LLMConfig, LLMVerifyResult } from '../types';
import bundledIndex from '../presets/index.json';
import qwen from '../presets/qwen3-30b-a3b.json';
import deepseek from '../presets/deepseek-v3.json';
import minimax from '../presets/minimax-m4.json';

export interface PresetEntry {
  id: string;
  file: string;
  description: string;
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
