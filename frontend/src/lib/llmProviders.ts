/**
 * OpenAI-compatible providers offered in the settings panel.  They only
 * prefill the base URL, which stays editable; "Custom" covers every other
 * OpenAI-compatible endpoint.
 */
export interface LLMProvider {
  id: string;
  label: string;
  /** Base URL to prefill; empty for a custom endpoint. */
  baseUrl: string;
}

export const LLM_PROVIDERS: LLMProvider[] = [
  { id: 'openai', label: 'OpenAI', baseUrl: 'https://api.openai.com/v1' },
  { id: 'minimax', label: 'MiniMax', baseUrl: 'https://api.minimax.io/v1' },
  { id: 'openrouter', label: 'OpenRouter', baseUrl: 'https://openrouter.ai/api/v1' },
  { id: 'anthropic', label: 'Anthropic (OpenAI-compatible)', baseUrl: 'https://api.anthropic.com/v1/' },
  {
    id: 'gemini',
    label: 'Google Gemini (OpenAI-compatible)',
    baseUrl: 'https://generativelanguage.googleapis.com/v1beta/openai/',
  },
  { id: 'groq', label: 'Groq', baseUrl: 'https://api.groq.com/openai/v1' },
  { id: 'together', label: 'Together AI', baseUrl: 'https://api.together.ai/v1' },
  { id: 'fireworks', label: 'Fireworks AI', baseUrl: 'https://api.fireworks.ai/inference/v1' },
  { id: 'deepseek', label: 'DeepSeek', baseUrl: 'https://api.deepseek.com' },
  { id: 'mistral', label: 'Mistral', baseUrl: 'https://api.mistral.ai/v1' },
  { id: 'xai', label: 'xAI', baseUrl: 'https://api.x.ai/v1' },
  { id: 'custom', label: 'Custom (OpenAI-compatible)', baseUrl: '' },
];

function normalize(baseUrl: string): string {
  return baseUrl.trim().replace(/\/+$/, '').toLowerCase();
}

/** Id of the provider whose base URL matches, or "custom". */
export function providerForBaseUrl(baseUrl: string): string {
  const value = normalize(baseUrl);
  if (!value) return 'custom';
  return LLM_PROVIDERS.find((provider) => provider.baseUrl && normalize(provider.baseUrl) === value)?.id ?? 'custom';
}
