import { useEffect, useId, useRef, useState, type FormEvent, type KeyboardEvent } from 'react';
import { AlertTriangle, CheckCircle2, Eye, EyeOff, Loader2, Trash2, X } from 'lucide-react';
import type { LLMConfig } from '../types';
import { ApiError, verifyLLM } from '../lib/api';
import { clearLLMConfig, saveLLMConfig, type LLMStorage, type StoredLLMConfig } from '../lib/llmConfig';
import { LLM_PROVIDERS, providerForBaseUrl } from '../lib/llmProviders';

export interface LlmSettingsProps {
  /** What is saved in this browser right now; the panel starts from it. */
  stored: StoredLLMConfig | null;
  signedIn: boolean;
  onSessionExpired: () => void;
  onClose: () => void;
  onChange: (stored: StoredLLMConfig | null) => void;
}

type Feedback = { kind: 'ok' | 'error' | 'info'; text: string };

const INPUT =
  'h-9 w-full rounded-lg border border-atlas-line bg-atlas-bg px-3 text-sm text-zinc-100 placeholder:text-zinc-600 focus:border-cyan-400/60 focus:outline-none';
const LABEL = 'mb-1 block text-[11px] font-medium text-zinc-400';

function isValidBaseUrl(value: string): boolean {
  return /^https?:\/\/\S+$/i.test(value);
}

/**
 * Bring-your-own-key panel: an OpenAI-compatible endpoint the visitor supplies.
 * The key is kept in this browser (the visitor chooses the scope) and sent
 * with each analysis request; the server uses it for that request only.
 */
export function LlmSettings({ stored, signedIn, onSessionExpired, onClose, onChange }: LlmSettingsProps) {
  const ids = useId();
  const dialogRef = useRef<HTMLDivElement>(null);
  const firstFieldRef = useRef<HTMLSelectElement>(null);

  const saved = stored?.config;
  const [providerId, setProviderId] = useState(() => providerForBaseUrl(saved?.base_url ?? ''));
  const [baseUrl, setBaseUrl] = useState(saved?.base_url ?? '');
  const [model, setModel] = useState(saved?.model ?? '');
  const [apiKey, setApiKey] = useState(saved?.api_key ?? '');
  const [showKey, setShowKey] = useState(false);
  const [storage, setStorage] = useState<LLMStorage | null>(stored?.storage ?? null);
  const [testing, setTesting] = useState(false);
  const [feedback, setFeedback] = useState<Feedback | null>(null);

  useEffect(() => {
    firstFieldRef.current?.focus();
  }, []);

  const handleKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (event.key === 'Escape') {
      event.stopPropagation();
      onClose();
      return;
    }
    if (event.key !== 'Tab') return;
    // Keep the focus inside the dialog while it is open.
    const focusable = dialogRef.current?.querySelectorAll<HTMLElement>(
      'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled])',
    );
    if (!focusable || focusable.length === 0) return;
    const first = focusable[0];
    const last = focusable[focusable.length - 1];
    if (event.shiftKey && document.activeElement === first) {
      event.preventDefault();
      last.focus();
    } else if (!event.shiftKey && document.activeElement === last) {
      event.preventDefault();
      first.focus();
    }
  };

  const handleProvider = (id: string) => {
    setProviderId(id);
    setBaseUrl(LLM_PROVIDERS.find((provider) => provider.id === id)?.baseUrl ?? '');
    setFeedback(null);
  };

  const currentConfig = (): LLMConfig => ({
    base_url: baseUrl.trim(),
    model: model.trim(),
    api_key: apiKey.trim(),
  });

  const validate = (config: LLMConfig): string | null => {
    if (!isValidBaseUrl(config.base_url)) return 'Enter the base URL, starting with https:// or http://.';
    if (!config.model) return 'Enter the model id.';
    return null;
  };

  const handleTest = async () => {
    const config = currentConfig();
    const problem = validate(config);
    if (problem) {
      setFeedback({ kind: 'error', text: problem });
      return;
    }
    setTesting(true);
    setFeedback(null);
    try {
      const result = await verifyLLM(config);
      if (result.ok) {
        setFeedback({
          kind: 'ok',
          text: result.reply
            ? 'Connected to ' + config.model + '. It replied "' + result.reply + '".'
            : 'Connected to ' + config.model + '. It returned no text, which is normal for some reasoning models.',
        });
      } else {
        setFeedback({ kind: 'error', text: result.error || 'The endpoint did not answer.' });
      }
    } catch (error) {
      if (error instanceof ApiError && error.status === 401) onSessionExpired();
      setFeedback({ kind: 'error', text: error instanceof Error ? error.message : String(error) });
    } finally {
      setTesting(false);
    }
  };

  const handleSave = (event: FormEvent) => {
    event.preventDefault();
    const config = currentConfig();
    const problem = validate(config);
    if (problem) {
      setFeedback({ kind: 'error', text: problem });
      return;
    }
    if (!storage) {
      setFeedback({ kind: 'error', text: 'Choose where to keep the key.' });
      return;
    }
    saveLLMConfig(config, storage);
    onChange({ config, storage });
    setFeedback({
      kind: 'ok',
      text:
        storage === 'local'
          ? 'Saved. The key stays in this browser until you clear it.'
          : 'Saved. The key is kept until you close this tab.',
    });
  };

  const handleForget = () => {
    clearLLMConfig();
    onChange(null);
    setProviderId('custom');
    setBaseUrl('');
    setModel('');
    setApiKey('');
    setStorage(null);
    setShowKey(false);
    setFeedback({ kind: 'info', text: 'The key was removed from this browser.' });
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-start justify-center overflow-y-auto bg-black/70 p-4 sm:items-center"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby={ids + '-title'}
        onKeyDown={handleKeyDown}
        className="w-full max-w-lg rounded-xl border border-atlas-line bg-atlas-panel p-4 shadow-2xl shadow-black/60"
      >
        <div className="flex items-start gap-3">
          <div className="min-w-0 flex-1">
            <h2 id={ids + '-title'} className="text-sm font-semibold text-zinc-100">
              Bring your own key
            </h2>
            <p className="mt-1 text-xs leading-relaxed text-zinc-400">
              Every number is computed by ModelAtlas itself. An LLM endpoint is only needed for the written
              explanations and for reading paper or blog URLs. Your key is sent with each analysis request to
              this site's server, used for that request only, and never stored or logged there.
            </p>
            {!signedIn ? (
              <p className="mt-2 text-xs leading-relaxed text-zinc-400">You can save settings here. Sign in to test or use your provider.</p>
            ) : null}
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close"
            className="rounded-md p-1 text-zinc-500 transition hover:bg-zinc-800 hover:text-zinc-200"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <form onSubmit={handleSave} noValidate className="mt-4 space-y-3">
          <div>
            <label htmlFor={ids + '-provider'} className={LABEL}>
              Provider
            </label>
            <select
              id={ids + '-provider'}
              ref={firstFieldRef}
              value={providerId}
              onChange={(event) => handleProvider(event.target.value)}
              className={INPUT}
            >
              {LLM_PROVIDERS.map((provider) => (
                <option key={provider.id} value={provider.id}>
                  {provider.label}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label htmlFor={ids + '-base-url'} className={LABEL}>
              Base URL
            </label>
            <input
              id={ids + '-base-url'}
              type="url"
              inputMode="url"
              autoComplete="off"
              spellCheck={false}
              placeholder="https://api.openai.com/v1"
              value={baseUrl}
              onChange={(event) => setBaseUrl(event.target.value)}
              className={INPUT}
            />
          </div>

          <div>
            <label htmlFor={ids + '-model'} className={LABEL}>
              Model
            </label>
            <input
              id={ids + '-model'}
              type="text"
              autoComplete="off"
              spellCheck={false}
              placeholder="model id from your provider"
              value={model}
              onChange={(event) => setModel(event.target.value)}
              className={INPUT}
            />
          </div>

          <div>
            <label htmlFor={ids + '-key'} className={LABEL}>
              API key
            </label>
            <div className="relative">
              <input
                id={ids + '-key'}
                type={showKey ? 'text' : 'password'}
                autoComplete="off"
                spellCheck={false}
                placeholder="leave empty for a keyless server"
                value={apiKey}
                onChange={(event) => setApiKey(event.target.value)}
                className={INPUT + ' pr-9'}
              />
              <button
                type="button"
                onClick={() => setShowKey((visible) => !visible)}
                aria-label={showKey ? 'Hide the key' : 'Show the key'}
                className="absolute right-2 top-1/2 -translate-y-1/2 rounded p-1 text-zinc-500 transition hover:text-zinc-300"
              >
                {showKey ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
              </button>
            </div>
          </div>

          <fieldset className="rounded-lg border border-atlas-line bg-atlas-bg/60 px-3 py-2">
            <legend className="px-1 text-[11px] font-medium text-zinc-400">Where to keep the key</legend>
            <label className="flex cursor-pointer items-start gap-2 py-1 text-xs text-zinc-300">
              <input
                type="radio"
                name="llm-storage"
                value="session"
                checked={storage === 'session'}
                onChange={() => setStorage('session')}
                className="mt-0.5 accent-cyan-400"
              />
              <span>
                Until I close this tab
                <span className="block text-[11px] text-zinc-500">kept in this tab only</span>
              </span>
            </label>
            <label className="flex cursor-pointer items-start gap-2 py-1 text-xs text-zinc-300">
              <input
                type="radio"
                name="llm-storage"
                value="local"
                checked={storage === 'local'}
                onChange={() => setStorage('local')}
                className="mt-0.5 accent-cyan-400"
              />
              <span>
                On this device until I clear it
                <span className="block text-[11px] text-zinc-500">kept in this browser</span>
              </span>
            </label>
          </fieldset>

          {feedback ? (
            <p
              role="status"
              aria-live="polite"
              className={
                'flex items-start gap-2 rounded-lg border px-3 py-2 text-xs leading-relaxed ' +
                (feedback.kind === 'ok'
                  ? 'border-emerald-400/20 bg-emerald-400/5 text-emerald-200'
                  : feedback.kind === 'error'
                    ? 'border-rose-500/20 bg-rose-500/10 text-rose-200'
                    : 'border-atlas-line bg-atlas-bg text-zinc-300')
              }
            >
              {feedback.kind === 'ok' ? <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0" /> : null}
              {feedback.kind === 'error' ? <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" /> : null}
              <span className="min-w-0 break-words">{feedback.text}</span>
            </p>
          ) : null}

          <div className="flex flex-wrap items-center gap-2 pt-1">
            <button
              type="submit"
              disabled={testing}
              className="inline-flex h-8 items-center gap-1.5 rounded-lg bg-cyan-400/15 px-3 text-xs font-medium text-cyan-200 ring-1 ring-inset ring-cyan-400/30 transition hover:bg-cyan-400/25 disabled:opacity-50"
            >
              Save
            </button>
            {signedIn ? (
              <button
                type="button"
                onClick={() => void handleTest()}
                disabled={testing}
                className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-atlas-line bg-atlas-bg px-3 text-xs font-medium text-zinc-300 transition hover:border-zinc-600 hover:text-zinc-100 disabled:opacity-50"
              >
                {testing ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : null}
                Test connection
              </button>
            ) : (
              <a href="/sign-in?next=key" className="inline-flex h-8 items-center rounded-lg border border-atlas-line bg-atlas-bg px-3 text-xs font-medium text-cyan-200 hover:border-cyan-400/60 focus-visible:outline-2 focus-visible:outline-cyan-400">
                Sign in to test connection
              </a>
            )}
            {stored ? (
              <button
                type="button"
                onClick={handleForget}
                disabled={testing}
                className="ml-auto inline-flex h-8 items-center gap-1.5 rounded-lg border border-rose-500/30 bg-rose-500/10 px-3 text-xs font-medium text-rose-200 transition hover:bg-rose-500/20 disabled:opacity-50"
              >
                <Trash2 className="h-3.5 w-3.5" />
                Forget key
              </button>
            ) : null}
          </div>
        </form>
      </div>
    </div>
  );
}
