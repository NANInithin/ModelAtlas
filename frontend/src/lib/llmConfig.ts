/**
 * Where a visitor's LLM endpoint lives in the browser.
 *
 * The key never leaves this origin except in the body of the request it is
 * needed for.  The visitor picks one of two scopes: localStorage keeps it on
 * the device until it is cleared, sessionStorage keeps it for the tab only.
 */
import type { LLMConfig } from '../types';

const KEY = 'modelatlas.llm';

export type LLMStorage = 'local' | 'session';

export interface StoredLLMConfig {
  config: LLMConfig;
  storage: LLMStorage;
}

function store(scope: LLMStorage): Storage | null {
  try {
    return scope === 'local' ? window.localStorage : window.sessionStorage;
  } catch {
    return null; // storage can be disabled entirely
  }
}

function read(scope: LLMStorage): LLMConfig | null {
  try {
    const raw = store(scope)?.getItem(KEY);
    if (!raw) return null;
    const value = JSON.parse(raw) as Partial<LLMConfig>;
    if (
      typeof value.base_url !== 'string' ||
      typeof value.model !== 'string' ||
      typeof value.api_key !== 'string'
    ) {
      return null;
    }
    return { base_url: value.base_url, model: value.model, api_key: value.api_key };
  } catch {
    return null;
  }
}

/** The saved endpoint, if any. A key kept for this tab wins over a remembered one. */
export function loadLLMConfig(): StoredLLMConfig | null {
  for (const scope of ['session', 'local'] as const) {
    const config = read(scope);
    if (config) return { config, storage: scope };
  }
  return null;
}

export function saveLLMConfig(config: LLMConfig, scope: LLMStorage): void {
  clearLLMConfig();
  try {
    store(scope)?.setItem(KEY, JSON.stringify(config));
  } catch {
    // Storage full or disabled: the key then only lives in the open panel.
  }
}

export function clearLLMConfig(): void {
  for (const scope of ['session', 'local'] as const) {
    try {
      store(scope)?.removeItem(KEY);
    } catch {
      // nothing to clear
    }
  }
}
