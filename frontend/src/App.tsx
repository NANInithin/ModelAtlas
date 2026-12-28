import { Suspense, lazy, useCallback, useEffect, useLayoutEffect, useRef, useState, type FormEvent } from 'react';
import {
  Activity,
  AlertTriangle,
  Box,
  Boxes,
  ChevronDown,
  ChevronUp,
  ExternalLink,
  FileText,
  ImageDown,
  KeyRound,
  Loader2,
  LogIn,
  LogOut,
  Network,
  Search,
  Sparkles,
} from 'lucide-react';
import type { ArchitectureSpec } from './types';
import type { Selection } from './components/contracts';
import {
  analyze,
  ApiError,
  fetchHealth,
  fetchSession,
  listPresets,
  loadPreset,
  parseQuery,
  signOut,
  type Health,
  type PresetEntry,
} from './lib/api';
import {
  formatBytes,
  formatContext,
  formatExact,
  formatParams,
  formatPercent,
  isTransformerGroup,
  isUndisclosed,
} from './lib/format';
import { loadLLMConfig, type StoredLLMConfig } from './lib/llmConfig';
import { Badge, StatTile } from './components/ui';
import { MacroMindmap } from './components/MacroMindmap';
import { LayerInspector } from './components/LayerInspector';
import { InfographicPoster } from './components/InfographicPoster';
import { LayerDetailDrawer } from './components/LayerDetailDrawer';
import { LlmSettings } from './components/LlmSettings';
import { PresetMenu } from './components/PresetMenu';

type Mode = 'mindmap' | 'inspector' | 'poster' | '3d';

const MODES: { id: Mode; label: string; icon: typeof Network }[] = [
  { id: 'mindmap', label: 'Mindmap', icon: Network },
  { id: 'inspector', label: 'Forward pass', icon: Activity },
  { id: 'poster', label: 'Poster', icon: ImageDown },
  { id: '3d', label: '3D', icon: Box },
];

// three.js is only downloaded when the 3D view is opened.
const SceneView = lazy(() => import('./components/three/SceneView'));

const SOURCE_LABEL: Record<ArchitectureSpec['source_type'], string> = {
  huggingface: 'Hugging Face',
  paper_url: 'Paper / blog',
  hybrid: 'HF + paper',
};

const GENERATOR_LABEL: Record<ArchitectureSpec['generator'], string> = {
  llm: 'LLM narrative',
  deterministic: 'Deterministic math',
  preset: 'Pre-cached preset',
};

function message(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

export function App() {
  const [spec, setSpec] = useState<ArchitectureSpec | null>(null);
  const [presets, setPresets] = useState<PresetEntry[]>([]);
  const [activePreset, setActivePreset] = useState<string | null>(null);
  const [query, setQuery] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [mode, setMode] = useState<Mode>('mindmap');
  const [selection, setSelection] = useState<Selection | null>(null);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [health, setHealth] = useState<Health | null>(null);
  const [notesOpen, setNotesOpen] = useState(false);
  const [summaryOpen, setSummaryOpen] = useState(false);
  const [summaryOverflow, setSummaryOverflow] = useState(false);
  const summaryRef = useRef<HTMLParagraphElement>(null);
  const [llm, setLlm] = useState<StoredLLMConfig | null>(() => loadLLMConfig());
  const [settingsOpen, setSettingsOpen] = useState(() => new URLSearchParams(window.location.search).get('settings') === 'key');
  const [email, setEmail] = useState<string | null>(null);
  const [signingOut, setSigningOut] = useState(false);
  const activeLlm = email ? llm : null;

  const applySpec = useCallback((next: ArchitectureSpec) => {
    setSpec(next);
    const first =
      next.layer_groups.find((group) => isTransformerGroup(group.block_type)) ?? next.layer_groups[0];
    setSelection(
      first ? { groupId: first.id, layerIndex: first.layer_indices.length ? first.layer_indices[0] : null } : null,
    );
    setDrawerOpen(false);
    setNotesOpen(false);
    setSummaryOpen(false);
  }, []);

  // The summary collapses to one line; the toggle shows only when it does not fit.
  useLayoutEffect(() => {
    const node = summaryRef.current;
    if (!node || summaryOpen) return;
    const measure = () => setSummaryOverflow(node.scrollWidth > node.clientWidth);
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(node);
    return () => observer.disconnect();
  }, [spec?.summary, summaryOpen]);

  useEffect(() => {
    let cancelled = false;
    void (async () => {
      const [entries, status, session] = await Promise.all([listPresets(), fetchHealth(), fetchSession()]);
      if (cancelled) return;
      setPresets(entries);
      setHealth(status);
      setEmail(session.email);
      if (!entries.length) return;
      try {
        const first = await loadPreset(entries[0].id);
        if (cancelled) return;
        applySpec(first);
        setActivePreset(entries[0].id);
      } catch (err) {
        if (!cancelled) setError(message(err));
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [applySpec]);

  const choosePreset = useCallback(
    async (id: string) => {
      setLoading(true);
      setError(null);
      try {
        applySpec(await loadPreset(id));
        setActivePreset(id);
      } catch (err) {
        setError(message(err));
      } finally {
        setLoading(false);
      }
    },
    [applySpec],
  );

  const submit = useCallback(
    async (event?: FormEvent) => {
      event?.preventDefault();
      const request = parseQuery(query);
      if (!request.model_id && !request.url) {
        setError('Enter a Hugging Face model id (Qwen/Qwen3-30B-A3B) or a paper / blog URL.');
        return;
      }
      if (request.url && !email) {
        setError('Sign in before analyzing a paper or blog URL.');
        return;
      }
      setLoading(true);
      setError(null);
      try {
        const next = await analyze({ ...request, llm: activeLlm?.config });
        applySpec(next);
        setActivePreset(null);
        // A narrative was expected but did not come: say so and show the reason.
        if ((activeLlm || (email && health?.llm_configured)) && next.generator !== 'llm') {
          setError(
            (activeLlm ? 'Your LLM endpoint' : 'The LLM endpoint') +
              ' did not produce the narrative, so the explanations are template text. The reason is in the notes below.',
          );
          setNotesOpen(true);
        }
      } catch (err) {
        if (err instanceof ApiError && err.status === 401) setEmail(null);
        setError(message(err));
      } finally {
        setLoading(false);
      }
    },
    [activeLlm, applySpec, email, health?.llm_configured, query],
  );

  async function handleSignOut() {
    setSigningOut(true);
    try {
      await signOut();
      window.location.replace('/');
    } catch (err) {
      setError(message(err));
      setSigningOut(false);
    }
  }

  const handleSelect = useCallback((next: Selection) => {
    setSelection(next);
    setDrawerOpen(true);
  }, []);

  const handleInspect = useCallback((next: Selection) => {
    setSelection(next);
    setDrawerOpen(false);
    setMode('inspector');
  }, []);

  const handleInspectorChange = useCallback((next: Selection) => {
    setSelection(next);
  }, []);

  const handleOpenDetails = useCallback((next: Selection) => {
    setSelection(next);
    setDrawerOpen(true);
  }, []);

  const metrics = spec?.metrics;
  const narrativeReady = activeLlm !== null || (email !== null && health?.llm_configured === true);
  const statusText = activeLlm
    ? 'Using your key · ' + activeLlm.config.model
    : health === null
      ? 'Backend offline - showing bundled presets'
      : email && health.llm_configured
        ? health.model + ' narrative enabled' + (health.api_key_set ? '' : ' (no API key)')
        : 'No LLM endpoint configured - deterministic mode';
  const sourceHref = spec?.source.model_id
    ? 'https://huggingface.co/' + spec.source.model_id
    : (spec?.source.url ?? null);

  return (
    <div className="flex h-full min-h-0 flex-col bg-atlas-bg text-zinc-200">
      {/* top bar: brand, search, mode switcher */}
      <header className="flex flex-wrap items-center gap-3 border-b border-atlas-line bg-atlas-panel/80 px-4 py-2.5">
        <div className="flex items-center gap-2.5">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-gradient-to-br from-cyan-400/20 via-violet-400/20 to-emerald-400/20 ring-1 ring-white/10">
            <Boxes className="h-4 w-4 text-cyan-300" />
          </div>
          <div className="leading-tight">
            <div className="text-sm font-semibold tracking-tight text-zinc-100">ModelAtlas</div>
            <div className="hidden text-[11px] text-zinc-500 sm:block">Architecture atlas for language models</div>
          </div>
        </div>

        <form onSubmit={submit} className="flex min-w-0 flex-1 items-center gap-2">
          <div className="relative min-w-0 flex-1">
            <Search className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-zinc-500" />
            <input
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              placeholder="Hugging Face id (Qwen/Qwen3-30B-A3B) or paper / blog URL (arxiv.org/abs/...)"
              aria-label="Model id or URL"
              className="h-9 w-full rounded-lg border border-atlas-line bg-atlas-bg pl-9 pr-3 text-sm text-zinc-100 placeholder:text-zinc-600 focus:border-cyan-400/60 focus:outline-none"
            />
          </div>
          <button
            type="submit"
            disabled={loading}
            className="inline-flex h-9 shrink-0 items-center gap-1.5 rounded-lg bg-cyan-400/15 px-3 text-sm font-medium text-cyan-200 ring-1 ring-inset ring-cyan-400/30 transition hover:bg-cyan-400/25 disabled:opacity-50"
          >
            {loading ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Sparkles className="h-3.5 w-3.5" />}
            Analyze
          </button>
        </form>

        <nav className="flex items-center rounded-lg border border-atlas-line bg-atlas-bg p-0.5" aria-label="View mode">
          {MODES.map((item) => {
            const Icon = item.icon;
            const active = mode === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setMode(item.id)}
                aria-pressed={active}
                className={
                  'inline-flex items-center gap-1.5 rounded-md px-2.5 py-1.5 text-xs font-medium transition ' +
                  (active ? 'bg-zinc-800 text-zinc-100 shadow-sm' : 'text-zinc-500 hover:text-zinc-300')
                }
              >
                <Icon className="h-3.5 w-3.5" />
                {item.label}
              </button>
            );
          })}
        </nav>

        <PresetMenu
          presets={presets}
          activePreset={activePreset}
          onChoose={(id) => void choosePreset(id)}
        />

        {email ? (
          <button
            type="button"
            onClick={() => void handleSignOut()}
            disabled={signingOut}
            title={email}
            className="inline-flex h-9 shrink-0 items-center gap-1.5 rounded-lg border border-atlas-line bg-atlas-bg px-2.5 text-xs font-medium text-zinc-300 hover:border-zinc-600 focus-visible:outline-2 focus-visible:outline-cyan-400 disabled:opacity-50"
          >
            <LogOut aria-hidden="true" className="h-3.5 w-3.5" />
            Sign out
          </button>
        ) : (
          <a
            href="/sign-in"
            className="inline-flex h-9 shrink-0 items-center gap-1.5 rounded-lg border border-atlas-line bg-atlas-bg px-2.5 text-xs font-medium text-zinc-300 hover:border-zinc-600 focus-visible:outline-2 focus-visible:outline-cyan-400"
          >
            <LogIn aria-hidden="true" className="h-3.5 w-3.5" />
            Sign in
          </a>
        )}

        <button
          type="button"
          onClick={() => setSettingsOpen(true)}
          aria-label="LLM settings"
          title={statusText}
          className={
            'inline-flex h-9 shrink-0 items-center gap-1.5 rounded-lg border px-2.5 text-xs font-medium transition ' +
            (activeLlm
              ? 'border-emerald-400/30 bg-emerald-400/10 text-emerald-200 hover:bg-emerald-400/20'
              : 'border-atlas-line bg-atlas-bg text-zinc-400 hover:border-zinc-600 hover:text-zinc-200')
          }
        >
          <KeyRound className="h-3.5 w-3.5" />
          <span className="hidden lg:inline">{activeLlm ? 'Your key' : 'API key'}</span>
          <span
            aria-hidden="true"
            className={'h-1.5 w-1.5 shrink-0 rounded-full ' + (narrativeReady ? 'bg-emerald-400' : 'bg-zinc-600')}
          />
        </button>
      </header>

      {error ? (
        <div className="flex items-start gap-2 border-b border-rose-500/20 bg-rose-500/10 px-4 py-2 text-xs text-rose-200">
          <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
          <span className="min-w-0 flex-1">{error}</span>
          <button type="button" onClick={() => setError(null)} className="text-rose-300/70 hover:text-rose-200">
            dismiss
          </button>
        </div>
      ) : null}

      {/* model header */}
      {spec && metrics ? (
        <section className="border-b border-atlas-line bg-atlas-panel/40 px-4 py-3">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div className="min-w-0 max-w-3xl">
              <div className="flex flex-wrap items-center gap-2">
                <h1 className="truncate text-lg font-semibold tracking-tight text-zinc-100">{spec.model_name}</h1>
                <Badge accent="attention">{SOURCE_LABEL[spec.source_type]}</Badge>
                <Badge accent={spec.generator === 'llm' ? 'moe' : 'neutral'}>
                  {GENERATOR_LABEL[spec.generator] +
                    (spec.generator === 'llm' && spec.generator_model ? ' · ' + spec.generator_model : '')}
                </Badge>
                {spec.cache_hit ? <Badge accent="dense">cache hit</Badge> : null}
                {sourceHref ? (
                  <a
                    href={sourceHref}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-1 text-[11px] text-zinc-500 hover:text-zinc-300"
                  >
                    <FileText className="h-3 w-3" />
                    source
                    <ExternalLink className="h-2.5 w-2.5" />
                  </a>
                ) : null}
              </div>
              <p
                ref={summaryRef}
                title={summaryOpen ? undefined : spec.summary}
                className={'mt-1 text-xs text-zinc-400' + (summaryOpen ? '' : ' truncate')}
              >
                {spec.summary}
              </p>
              {summaryOverflow ? (
                <button
                  type="button"
                  onClick={() => setSummaryOpen((open) => !open)}
                  aria-expanded={summaryOpen}
                  className="mt-0.5 text-[11px] font-medium text-cyan-300/80 hover:text-cyan-200"
                >
                  {summaryOpen ? 'Show less' : 'Read more'}
                </button>
              ) : null}
            </div>

            <div className="grid grid-cols-3 gap-2 sm:grid-cols-6">
              <StatTile
                label="Total"
                value={formatParams(metrics.total_params)}
                sub={formatExact(metrics.total_params)}
                accent="neutral"
                title={'Parameters in the checkpoint. Source: ' + metrics.params_source}
              />
              <StatTile
                label="Active"
                value={formatParams(metrics.active_params)}
                sub={formatPercent(metrics.active_params, metrics.total_params) + ' per token'}
                accent="moe"
              />
              <StatTile
                label="Layers"
                value={metrics.num_layers}
                sub={
                  metrics.moe_layers
                    ? metrics.moe_layers + ' MoE / ' + (metrics.dense_layers ?? 0) + ' dense'
                    : 'all dense'
                }
                accent="attention"
              />
              <StatTile label="Hidden" value={formatExact(metrics.hidden_size)} sub={'vocab ' + (isUndisclosed(metrics.vocab_size) ? 'n/a' : formatExact(metrics.vocab_size))} accent="dense" />
              <StatTile label="Context" value={formatContext(metrics.context_length)} sub={metrics.dtype ?? undefined} accent="norm" />
              <StatTile
                label="KV / token"
                value={formatBytes(metrics.kv_cache_bytes_per_token)}
                sub={
                  metrics.context_length
                    ? formatBytes(metrics.kv_cache_bytes_per_token * metrics.context_length) + ' at full ctx'
                    : undefined
                }
                accent="attention"
                title={metrics.kv_cache_formula}
              />
            </div>
          </div>

          {spec.warnings.length ? (
            <div className="mt-2">
              <button
                type="button"
                onClick={() => setNotesOpen((open) => !open)}
                className="inline-flex items-center gap-1 text-[11px] text-amber-300/80 hover:text-amber-200"
              >
                <AlertTriangle className="h-3 w-3" />
                {spec.warnings.length} note{spec.warnings.length === 1 ? '' : 's'}
                {notesOpen ? <ChevronUp className="h-3 w-3" /> : <ChevronDown className="h-3 w-3" />}
              </button>
              {notesOpen ? (
                <ul className="mt-1.5 space-y-1 rounded-lg border border-amber-400/20 bg-amber-400/5 px-3 py-2 text-[11px] leading-relaxed text-amber-100/80">
                  {spec.warnings.map((warning, index) => (
                    <li key={index}>{warning}</li>
                  ))}
                </ul>
              ) : null}
            </div>
          ) : null}
        </section>
      ) : null}

      {/* main view */}
      <main className="relative min-h-0 flex-1">
        {!spec ? (
          <div className="flex h-full items-center justify-center p-8 text-sm text-zinc-500">
            {loading ? 'Loading architecture...' : 'Enter a model id or pick a preset to begin.'}
          </div>
        ) : mode === 'mindmap' ? (
          <MacroMindmap
            spec={spec}
            selection={selection}
            onSelect={handleSelect}
            onInspect={handleInspect}
          />
        ) : mode === 'inspector' ? (
          <LayerInspector
            spec={spec}
            selection={selection}
            onChangeSelection={handleInspectorChange}
            onOpenDetails={handleOpenDetails}
          />
        ) : mode === '3d' ? (
          <Suspense
            fallback={<div className="flex h-full items-center justify-center text-sm text-zinc-500">Loading the 3D view...</div>}
          >
            <SceneView
              spec={spec}
              selection={selection}
              onChangeSelection={handleInspectorChange}
              onOpenDetails={handleOpenDetails}
              onInspect={handleInspect}
              presets={presets}
              activePreset={activePreset}
            />
          </Suspense>
        ) : (
          <InfographicPoster spec={spec} />
        )}

        {spec ? (
          <LayerDetailDrawer
            spec={spec}
            selection={selection}
            open={drawerOpen}
            onClose={() => setDrawerOpen(false)}
            onInspect={handleInspect}
            onSelect={handleSelect}
          />
        ) : null}
      </main>

      {settingsOpen ? (
        <LlmSettings
          stored={llm}
          signedIn={email !== null}
          onSessionExpired={() => setEmail(null)}
          onClose={() => setSettingsOpen(false)}
          onChange={setLlm}
        />
      ) : null}
    </div>
  );
}
