/**
 * Mode 4 - the architecture in 3D.
 *
 * Three levels, each a scene of its own: the tower (one floor per layer),
 * the block (the inside of one layer) and the dot product (one weight matrix
 * times one token's vector).  React owns this HUD and the selection; the
 * scenes are plain three.js objects driven by SceneEngine.
 */

import { useCallback, useEffect, useMemo, useRef, useState, type PointerEvent as ReactPointerEvent } from 'react';
import { ArrowLeft, Camera, ChevronRight, Info, Pause, Play, RotateCcw, Send, Square, Video } from 'lucide-react';
import type { SceneViewProps } from '../contracts';
import type { ArchitectureSpec, LayerGroup, ToyBundle, WeightMatrix } from '../../types';
import { loadPreset, loadRegistryEntry, loadToy } from '../../lib/api';
import { formatBytes, formatParams, groupForLayer, stackLayerCount } from '../../lib/format';
import { architectureSignature } from '../../lib/signature';
import { BLOCK_LABEL, accentForBlock } from '../../lib/theme';
import { buildSteps } from '../inspector/pipeline';
import { FlowStrip } from '../inspector/FlowStrip';
import { LayerPicker } from '../inspector/LayerPicker';
import { Badge, FullScreenButton } from '../ui';
import { SceneEngine, type Pick } from './engine';
import { composeFrame, download, drawFrame, recordCanvas, recordingSupported, type Frame, type Recording } from './capture';
import { buildBlock, slabTooltip, type BlockModel } from './block';
import { buildLocator, MINI_TAG, type LocatorModel } from './locator';
import { buildMicro, cellTooltip, type MicroModel } from './micro';
import {
  DTYPE_LABEL,
  buildSkyline,
  matrixBytes,
  matrixParams,
  matrixShape,
  type DtypeKey,
  type SkylineModel,
} from './skyline';
import { buildTower, floorSummary, layoutTower, mergeTowers, towerScale, type TowerModel } from './tower';

type Level = 'tower' | 'block' | 'micro';
type Macro = 'tower' | 'skyline';

interface HoverInfo {
  title: string;
  lines?: string[];
  hint?: string;
}

interface LayerPick {
  groupId: string;
  layerIndex: number;
}

/** What a view says about itself: the HUD legend, and the text of every PNG and video frame. */
interface ViewDetails {
  title: string;
  subtitle: string;
  lines: string[];
}

/** A recording in progress: what is being recorded, and which part of the play is running. */
interface RecordingState {
  /** One layer: its forward pass.  End to end: one token through the whole model. */
  mode: 'layer' | 'e2e';
  phase: 'tower' | 'block';
}

/** Milliseconds per pipeline step while the block plays. */
const STEP_MS = 1600;

const PRIMARY =
  'inline-flex items-center gap-1.5 rounded-md border border-cyan-400/30 bg-cyan-400/10 px-2 py-1 text-[11px] font-medium text-cyan-200 transition hover:bg-cyan-400/20 disabled:opacity-40';
const SECONDARY =
  'inline-flex items-center gap-1 rounded-md border border-atlas-line bg-atlas-bg px-2 py-1 text-[11px] font-medium text-zinc-300 transition hover:border-cyan-400/40 hover:text-cyan-200 disabled:opacity-40';
const SELECT = 'h-7 rounded-md border border-atlas-line bg-atlas-bg px-2 text-[11px] text-zinc-300';

function message(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function paramsLine(group: LayerGroup): string {
  const total = group.param_count > 0 ? formatParams(group.param_count) : 'n/a';
  const active = group.active_param_count > 0 ? formatParams(group.active_param_count) : 'n/a';
  return total + ' total / ' + active + ' active';
}

function shortLabel(matrix: WeightMatrix): string {
  return matrix.label.replace(/\s*\(.*\)$/, '');
}

/** Screen space the scene is framed clear of: the legend bar along the top. */
const INSETS = { top: 44 };

/** One line of context above the scene; "More" opens the rest. */
function Legend({ title, lines }: { title: string; lines: string[] }) {
  const [open, setOpen] = useState(false);
  const text = lines.filter(Boolean);
  return (
    <div className="absolute left-2 right-2 top-2 z-10 flex items-start gap-2 rounded-md border border-atlas-line bg-atlas-panel/85 px-2.5 py-1 text-[11px] leading-relaxed text-zinc-400">
      <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-zinc-500" />
      <div className={'min-w-0 flex-1 ' + (open ? '' : 'truncate')}>
        <span className="font-medium text-zinc-200">{title}</span>
        {text.map((line, index) => (
          <span key={index} className={open || index === 0 ? '' : 'hidden'}>
            {' · '}
            {line}
          </span>
        ))}
      </div>
      {text.length > 1 ? (
        <button
          type="button"
          onClick={() => setOpen((value) => !value)}
          aria-expanded={open}
          className="shrink-0 text-cyan-300/80 hover:text-cyan-200"
        >
          {open ? 'Less' : 'More'}
        </button>
      ) : null}
    </div>
  );
}

export default function SceneView({
  spec,
  selection,
  onChangeSelection,
  onOpenDetails,
  onInspect,
  presets,
  activePreset,
  registry,
  fullscreen,
  onFullscreen,
}: SceneViewProps) {
  const [level, setLevel] = useState<Level>('tower');
  const [macro, setMacro] = useState<Macro>('tower');
  const [toy, setToy] = useState<ToyBundle | null>(null);
  const [toyStatus, setToyStatus] = useState<'loading' | 'ready' | 'none'>('loading');
  const [token, setToken] = useState(0);
  const [head, setHead] = useState(0);
  const [stepIndex, setStepIndex] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [journey, setJourney] = useState(false);
  const [contextTokens, setContextTokens] = useState(() => (spec.metrics.context_length > 0 ? Math.min(spec.metrics.context_length, 4096) : 4096));
  const [dtype, setDtype] = useState<DtypeKey>('bf16');
  const [compareId, setCompareId] = useState('');
  const [compareSpec, setCompareSpec] = useState<ArchitectureSpec | null>(null);
  const [matrix, setMatrix] = useState<{ key: string; copy: number } | null>(null);
  const [check, setCheck] = useState<{ deviation: number; scale: number } | null>(null);
  const [hover, setHover] = useState<HoverInfo | null>(null);
  const [webglError, setWebglError] = useState<string | null>(null);
  const [recording, setRecording] = useState<RecordingState | null>(null);
  const [recordOpen, setRecordOpen] = useState(false);
  const [recordError, setRecordError] = useState<string | null>(null);
  const [recordSeconds, setRecordSeconds] = useState(0);
  /** True while a recording runs: time flows even when the visitor asked for reduced motion. */
  const [animate, setAnimate] = useState(false);

  const hostRef = useRef<HTMLDivElement | null>(null);
  const tooltipRef = useRef<HTMLDivElement | null>(null);
  const engineRef = useRef<SceneEngine | null>(null);
  const towerRef = useRef<TowerModel | null>(null);
  const skylineRef = useRef<SkylineModel | null>(null);
  const blockRef = useRef<BlockModel | null>(null);
  /** The block with the tower beside it: which floor the block belongs to. */
  const locatorRef = useRef<LocatorModel | null>(null);
  const microRef = useRef<MicroModel | null>(null);
  const pointerRef = useRef({ x: 0, y: 0 });
  const hoverKeyRef = useRef('');
  const recordingRef = useRef<RecordingState | null>(null);
  const recorderRef = useRef<Recording | null>(null);
  const frameRef = useRef<Frame | null>(null);
  /** Whether the video of a finished recording is saved (it is not when the view is left). */
  const saveRef = useRef(true);
  const recordMenuRef = useRef<HTMLDivElement | null>(null);
  /** The latest describeView, for the frames a recording draws while React is not rendering. */
  const describeRef = useRef<() => ViewDetails>(() => ({ title: '', subtitle: '', lines: [] }));

  const group = useMemo(() => spec.layer_groups.find((item) => item.id === selection?.groupId) ?? null, [spec, selection]);
  const trace = useMemo(() => toy?.traces.find((item) => item.group_id === group?.id) ?? null, [toy, group]);
  const steps = useMemo(() => (group ? buildSteps(group) : []), [group]);
  const step = steps[Math.min(stepIndex, Math.max(0, steps.length - 1))] ?? null;
  const layerCount = useMemo(() => stackLayerCount(spec.layer_groups), [spec]);
  const selectedMatrix = matrix ? group?.weights.find((item) => item.key === matrix.key) ?? null : null;
  const maxContext = Math.max(spec.metrics.context_length, 1);
  const sliderToTokens = (value: number): number => Math.max(1, Math.round(Math.pow(maxContext, value / 1000)));
  const tokensToSlider = (tokens: number): number => (maxContext > 1 ? Math.round((1000 * Math.log(Math.max(tokens, 1))) / Math.log(maxContext)) : 0);

  // --- data ----------------------------------------------------------------
  useEffect(() => {
    let cancelled = false;
    setToyStatus('loading');
    void loadToy(spec, activePreset).then((bundle) => {
      if (cancelled) return;
      setToy(bundle);
      setToyStatus(bundle ? 'ready' : 'none');
    });
    return () => {
      cancelled = true;
    };
  }, [spec, activePreset]);

  useEffect(() => {
    setLevel('tower');
    setMatrix(null);
    setStepIndex(0);
    setPlaying(false);
    setCompareId('');
    setCompareSpec(null);
    setContextTokens(spec.metrics.context_length > 0 ? Math.min(spec.metrics.context_length, 4096) : 4096);
  }, [spec]);

  useEffect(() => {
    setToken(trace ? trace.tokens - 1 : 0);
    setHead(0);
  }, [trace]);

  useEffect(() => {
    setStepIndex((index) => Math.min(index, Math.max(0, steps.length - 1)));
  }, [steps.length]);

  useEffect(() => {
    if (level !== 'tower' && !group) setLevel('tower');
  }, [level, group]);

  // A new view starts without a hover: the tooltip of the previous one no
  // longer describes what is under the pointer.
  useEffect(() => {
    hoverKeyRef.current = '';
    setHover(null);
  }, [level, macro, group?.id]);

  useEffect(() => {
    if (!compareId) {
      setCompareSpec(null);
      return;
    }
    // "preset:<id>" or "registry:<id>": where the comparison is loaded from.
    const split = compareId.indexOf(':');
    const kind = compareId.slice(0, split);
    const id = compareId.slice(split + 1);
    let cancelled = false;
    void (kind === 'registry' ? loadRegistryEntry(id) : loadPreset(id))
      .then((next) => {
        if (!cancelled) setCompareSpec(next);
      })
      .catch(() => {
        if (!cancelled) setCompareId('');
      });
    return () => {
      cancelled = true;
    };
  }, [compareId]);

  // --- picking -------------------------------------------------------------
  const describe = (pick: Pick): HoverInfo | null => {
    const data = pick.data as {
      kind?: string;
      tag?: string | null;
      groupId?: string;
      layers?: LayerPick[] | (number | null)[];
      matrices?: WeightMatrix[];
      token?: number;
      key?: string;
      copy?: number;
    };
    const other = data.tag === 'compare' && compareSpec ? compareSpec : spec;
    if (level === 'tower' && macro === 'tower') {
      if (data.kind === 'layer') {
        const layers = (data.layers ?? []) as LayerPick[];
        const floor = pick.instanceId !== null ? layers[pick.instanceId] : undefined;
        if (!floor) return null;
        const owner = other.layer_groups.find((item) => item.id === floor.groupId);
        return {
          title: 'Layer ' + floor.layerIndex,
          lines: [owner ? BLOCK_LABEL[owner.block_type] : '', owner ? paramsLine(owner) : '', ...(owner ? floorSummary(owner) : [])],
          hint: data.tag === 'compare' ? undefined : 'Double-click to open the block',
        };
      }
      if (data.kind === 'group') {
        const owner = other.layer_groups.find((item) => item.id === data.groupId);
        return owner ? { title: owner.name, lines: [BLOCK_LABEL[owner.block_type], paramsLine(owner)] } : null;
      }
      if (data.kind === 'kv') {
        const perToken = other.metrics.kv_cache_bytes_per_token;
        return {
          title: 'KV cache',
          lines: [
            formatBytes(perToken) + ' per token',
            formatBytes(perToken * contextTokens) + ' at ' + contextTokens.toLocaleString('en-US') + ' tokens',
            other.metrics.kv_cache_formula,
          ],
        };
      }
      return null;
    }
    if (level === 'tower') {
      if (data.kind !== 'matrix' || pick.instanceId === null) return null;
      const item = data.matrices?.[pick.instanceId];
      if (!item) return null;
      const layers = (data.layers ?? []) as (number | null)[];
      const layer = layers[pick.instanceId] ?? null;
      return {
        title: item.label + (layer !== null ? ' · layer ' + layer : ''),
        lines: [
          matrixShape(item) + ' · ' + matrixParams(item) + ' params',
          formatBytes(matrixBytes(item, dtype)) + ' at ' + DTYPE_LABEL[dtype],
          item.stored ? '' : 'shares storage with another matrix',
          item.note,
        ],
        hint: 'Click to select',
      };
    }
    if (level === 'block') {
      if (data.tag === MINI_TAG) {
        if (data.kind === 'layer') {
          const floor = pick.instanceId !== null ? (data.layers as LayerPick[])[pick.instanceId] : undefined;
          const owner = floor ? spec.layer_groups.find((item) => item.id === floor.groupId) : undefined;
          if (!floor || !owner) return null;
          const current = selection?.groupId === floor.groupId && selection?.layerIndex === floor.layerIndex;
          return {
            title: 'Layer ' + floor.layerIndex,
            lines: [BLOCK_LABEL[owner.block_type], paramsLine(owner)],
            hint: current ? 'The block on the right is this layer' : 'Click to open this layer',
          };
        }
        if (data.kind === 'group') {
          const owner = spec.layer_groups.find((item) => item.id === data.groupId);
          if (!owner) return null;
          const current = selection?.groupId === owner.id;
          return {
            title: owner.name,
            lines: [BLOCK_LABEL[owner.block_type], paramsLine(owner)],
            hint: current ? 'The block on the right is this group' : 'Click to open this group',
          };
        }
        if (data.kind === 'kv') {
          const perToken = spec.metrics.kv_cache_bytes_per_token;
          return {
            title: 'KV cache',
            lines: [
              formatBytes(perToken) + ' per token',
              formatBytes(perToken * contextTokens) + ' at ' + contextTokens.toLocaleString('en-US') + ' tokens',
            ],
          };
        }
        return null;
      }
      if (data.kind === 'token' && typeof data.token === 'number') {
        return {
          title: 'Token t' + data.token,
          lines: ['key of head ' + head + (data.token === token ? ' · also the query' : '')],
          hint: 'Click to follow this token',
        };
      }
      if (data.kind === 'scores') {
        return { title: 'Attention weights', lines: ['head ' + head + ' · query t' + token, 'row = query, column = key'] };
      }
      if (data.kind === 'slab' && typeof data.key === 'string') {
        const slab = blockRef.current?.slabs.find((item) => item.key === data.key);
        if (!slab) return null;
        const routed = slab.key.startsWith('expert_');
        const copy = typeof data.copy === 'number' ? data.copy : pick.instanceId ?? 0;
        const rank = routed ? trace?.topk[token]?.indexOf(copy) ?? -1 : -1;
        const lines = slabTooltip(slab.matrix);
        if (routed) {
          lines.push(
            rank >= 0
              ? 'expert ' + copy + ' · gate ' + (trace?.topk_weights[token]?.[rank] ?? 0).toFixed(2) + ' for t' + token
              : 'expert ' + copy + ' · not routed for t' + token,
          );
        } else if (slab.matrix.count > 1) {
          lines.push('shared expert ' + copy + ' · always on');
        }
        return { title: slab.matrix.label, lines, hint: slab.hasToy && rank >= 0 ? 'Click for the dot product' : undefined };
      }
      return null;
    }
    const io = microRef.current?.io;
    const text = io ? cellTooltip(io, pick) : null;
    return text ? { title: text } : null;
  };

  const handlePick = (pick: Pick | null): void => {
    if (!pick) return;
    const data = pick.data as {
      kind?: string;
      tag?: string | null;
      groupId?: string;
      layers?: LayerPick[] | (number | null)[];
      token?: number;
      key?: string;
      copy?: number;
    };
    if (level === 'tower' && macro === 'tower') {
      if (data.tag === 'compare') return;
      if (data.kind === 'layer') {
        const layers = (data.layers ?? []) as LayerPick[];
        const floor = pick.instanceId !== null ? layers[pick.instanceId] : undefined;
        if (floor && spec.layer_groups.some((item) => item.id === floor.groupId)) onChangeSelection(floor);
      } else if (data.kind === 'group' && typeof data.groupId === 'string') {
        onChangeSelection({ groupId: data.groupId, layerIndex: null });
      }
      return;
    }
    if (level === 'tower') {
      if (data.kind !== 'matrix' || pick.instanceId === null || typeof data.groupId !== 'string') return;
      const layers = (data.layers ?? []) as (number | null)[];
      onChangeSelection({ groupId: data.groupId, layerIndex: layers[pick.instanceId] ?? null });
      return;
    }
    if (level === 'block') {
      if (data.tag === MINI_TAG) {
        // Another part of the small tower: open its block.
        const floor = data.kind === 'layer' && pick.instanceId !== null ? (data.layers as LayerPick[])[pick.instanceId] : undefined;
        if (floor && spec.layer_groups.some((item) => item.id === floor.groupId)) onChangeSelection(floor);
        else if (data.kind === 'group' && typeof data.groupId === 'string' && spec.layer_groups.some((item) => item.id === data.groupId)) {
          onChangeSelection({ groupId: data.groupId, layerIndex: null });
        }
        return;
      }
      if (data.kind === 'token' && typeof data.token === 'number') {
        setToken(data.token);
      } else if (data.kind === 'slab' && typeof data.key === 'string') {
        const slab = blockRef.current?.slabs.find((item) => item.key === data.key);
        if (!slab?.hasToy) return;
        const copy = typeof data.copy === 'number' ? data.copy : pick.instanceId ?? 0;
        // Only the experts this token routed to have a row in the trace.
        if (slab.key.startsWith('expert_') && !(trace?.topk[token] ?? []).includes(copy)) return;
        setPlaying(false);
        setMatrix({ key: slab.key, copy });
        setLevel('micro');
      }
    }
  };

  const handleDouble = (pick: Pick | null): void => {
    if (level !== 'tower' || macro !== 'tower' || !pick) return;
    const data = pick.data as { kind?: string; tag?: string | null; layers?: LayerPick[] };
    if (data.kind !== 'layer' || data.tag === 'compare') return;
    const floor = pick.instanceId !== null ? data.layers?.[pick.instanceId] : undefined;
    if (!floor || !spec.layer_groups.some((item) => item.id === floor.groupId)) return;
    onChangeSelection(floor);
    setLevel('block');
  };

  const handleHover = (pick: Pick | null): void => {
    if (pick && tooltipRef.current && hostRef.current) {
      const rect = hostRef.current.getBoundingClientRect();
      tooltipRef.current.style.transform =
        'translate(' + Math.round(pick.clientX - rect.left + 14) + 'px,' + Math.round(pick.clientY - rect.top + 14) + 'px)';
    }
    const key = pick ? JSON.stringify([level, macro, pick.data, pick.instanceId]) : '';
    if (key === hoverKeyRef.current) return;
    hoverKeyRef.current = key;
    setHover(pick ? describe(pick) : null);

    const data = (pick?.data ?? {}) as { kind?: string; tag?: string | null; layers?: LayerPick[]; key?: string };
    if (level === 'tower' && macro === 'tower') {
      const floor = data.kind === 'layer' && data.tag !== 'compare' && pick && pick.instanceId !== null ? data.layers?.[pick.instanceId] : undefined;
      towerRef.current?.setHovered(floor ? floor.layerIndex : null);
    } else if (level === 'block') {
      const mini = data.tag === MINI_TAG;
      const floor = mini && data.kind === 'layer' && pick && pick.instanceId !== null ? data.layers?.[pick.instanceId] : undefined;
      locatorRef.current?.setHovered(floor ? floor.layerIndex : null);
      blockRef.current?.setHovered(!mini && data.kind === 'slab' && typeof data.key === 'string' ? data.key : null);
    } else if (level === 'micro') {
      microRef.current?.setHovered(pick);
    }
  };

  const handlersRef = useRef({
    pick: (_pick: Pick | null) => {},
    hover: (_pick: Pick | null) => {},
    double: (_pick: Pick | null) => {},
  });
  handlersRef.current = { pick: handlePick, hover: handleHover, double: handleDouble };

  // --- engine --------------------------------------------------------------
  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;
    let engine: SceneEngine;
    try {
      engine = new SceneEngine(host);
    } catch (error) {
      setWebglError(message(error));
      return;
    }
    engineRef.current = engine;
    engine.onPick = (pick) => handlersRef.current.pick(pick);
    engine.onHover = (pick) => handlersRef.current.hover(pick);
    const canvas = engine.canvas;
    const onDouble = (): void => handlersRef.current.double(engine.pickAt(pointerRef.current.x, pointerRef.current.y));
    canvas.addEventListener('dblclick', onDouble);
    return () => {
      canvas.removeEventListener('dblclick', onDouble);
      engine.dispose();
      engineRef.current = null;
    };
  }, []);

  useEffect(() => {
    engineRef.current?.canvas.setAttribute('aria-label', '3D view of ' + spec.model_name + ': ' + level);
  }, [spec, level]);

  // --- scenes --------------------------------------------------------------
  useEffect(() => {
    const engine = engineRef.current;
    if (!engine || level !== 'tower') return;
    if (macro === 'skyline') {
      const model = buildSkyline(spec, { selection, dtype });
      skylineRef.current = model;
      engine.setContent(model.content, { insets: INSETS });
      return () => {
        skylineRef.current = null;
      };
    }
    const scale = towerScale(compareSpec ? [spec, compareSpec] : [spec]);
    const own = layoutTower(spec, scale);
    let model: TowerModel;
    if (compareSpec) {
      const other = layoutTower(compareSpec, scale);
      const footprint = Math.max(own.footprint, other.footprint);
      // Each tower's KV column (0.97 footprint + 0.9 from the centre) and any
      // vision wing stand on its outer side; the layer numbers face each other.
      const half = (2.17 * footprint + 1.8 + 2) / 2;
      model = mergeTowers(
        buildTower(own, {
          name: spec.model_name,
          selection,
          contextTokens,
          offsetX: -half,
          mirror: true,
          labelTicks: 8,
          compact: true,
          reducedMotion: engine.reducedMotion && !animate,
        }),
        buildTower(other, {
          name: compareSpec.model_name,
          selection: null,
          contextTokens,
          offsetX: half,
          tag: 'compare',
          labelTicks: 8,
          compact: true,
          reducedMotion: engine.reducedMotion && !animate,
        }),
      );
    } else {
      model = buildTower(own, {
        name: spec.model_name,
        selection,
        contextTokens,
        reducedMotion: engine.reducedMotion && !animate,
      });
    }
    towerRef.current = model;
    engine.setContent(model.content, { insets: INSETS });
    return () => {
      model.stopJourney();
      towerRef.current = null;
      setJourney(false);
    };
  }, [level, macro, spec, compareSpec, dtype, animate]);

  useEffect(() => {
    towerRef.current?.setSelected(selection);
    skylineRef.current?.setSelected(selection);
    locatorRef.current?.setSelected(selection);
  }, [selection, level, macro, spec, compareSpec, dtype]);

  useEffect(() => {
    towerRef.current?.setContextTokens(contextTokens);
    locatorRef.current?.setContextTokens(contextTokens);
  }, [contextTokens, level, macro, spec, compareSpec]);

  useEffect(() => {
    const engine = engineRef.current;
    if (!engine || level !== 'block' || !group) return;
    const model = buildBlock({ group, trace, state: { token, head, step: step?.id ?? '' } });
    blockRef.current = model;
    // The whole tower stands to the left of the block, with the layer's floor picked out.
    const locator = buildLocator(spec, model, {
      selection,
      contextTokens,
      reducedMotion: engine.reducedMotion && !animate,
    });
    locatorRef.current = locator;
    engine.setContent(locator.content, { insets: INSETS });
    return () => {
      blockRef.current = null;
      locatorRef.current = null;
    };
  }, [level, group, trace, spec]);

  useEffect(() => {
    blockRef.current?.setState({ token, head, step: step?.id ?? '' });
  }, [token, head, step?.id, level, group, trace]);

  useEffect(() => {
    const engine = engineRef.current;
    if (!engine || level !== 'micro' || !group || !trace || !matrix) return;
    const model = buildMicro({ group, trace, key: matrix.key, copy: matrix.copy, token });
    if (!model) {
      setLevel('block');
      return;
    }
    microRef.current = model;
    setCheck({ deviation: model.deviation, scale: model.scale });
    engine.setContent(model.content, { insets: INSETS });
    return () => {
      microRef.current = null;
    };
  }, [level, group, trace, matrix, token]);

  // --- stepping and keys ---------------------------------------------------
  useEffect(() => {
    // A recording drives the steps itself, so that it can tell when the play is over.
    if (!playing || recording || level !== 'block' || steps.length < 2) return;
    const timer = window.setTimeout(() => setStepIndex((index) => (index + 1) % steps.length), STEP_MS);
    return () => window.clearTimeout(timer);
  }, [playing, recording, level, stepIndex, steps.length]);

  useEffect(() => {
    const onKey = (event: KeyboardEvent): void => {
      const target = event.target as HTMLElement | null;
      const tag = target?.tagName ?? '';
      if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA' || target?.isContentEditable) return;
      if (recordingRef.current) return;
      if (event.key === 'Escape') {
        if (level === 'micro') setLevel('block');
        else if (level === 'block') setLevel('tower');
        return;
      }
      if (level === 'block') {
        if ((event.key === ' ' || event.code === 'Space') && tag !== 'BUTTON') {
          event.preventDefault();
          setPlaying((value) => !value);
        } else if (event.key === 'ArrowRight') {
          event.preventDefault();
          setPlaying(false);
          setStepIndex((index) => Math.min(index + 1, Math.max(0, steps.length - 1)));
        } else if (event.key === 'ArrowLeft') {
          event.preventDefault();
          setPlaying(false);
          setStepIndex((index) => Math.max(index - 1, 0));
        }
        return;
      }
      if (level === 'tower' && macro === 'tower' && (event.key === 'ArrowUp' || event.key === 'ArrowDown')) {
        const current = selection?.layerIndex ?? null;
        if (current === null || layerCount === 0) return;
        event.preventDefault();
        const next = Math.min(layerCount - 1, Math.max(0, current + (event.key === 'ArrowUp' ? 1 : -1)));
        const owner = groupForLayer(spec.layer_groups, next);
        if (owner) onChangeSelection({ groupId: owner.id, layerIndex: next });
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [level, macro, steps.length, selection, layerCount, spec, onChangeSelection]);

  // --- actions -------------------------------------------------------------
  const openBlock = (): void => {
    setPlaying(false);
    setMatrix(null);
    setLevel('block');
  };
  const openTower = (): void => {
    setPlaying(false);
    setMatrix(null);
    setLevel('tower');
  };
  const sendToken = (): void => {
    const model = towerRef.current;
    if (!model) return;
    if (journey) {
      model.stopJourney();
      setJourney(false);
      return;
    }
    setJourney(true);
    model.playJourney((layer) => {
      if (layer === null) {
        setJourney(false);
        return;
      }
      const owner = groupForLayer(spec.layer_groups, layer);
      if (owner) onChangeSelection({ groupId: owner.id, layerIndex: layer });
    });
  };
  // --- capture and recording ----------------------------------------------
  const fileBase = (): string => spec.model_name.replace(/[^\w.-]+/g, '-');

  /** PNG of the current view: the scene, its labels, the details and the site link. */
  const capture = (): void => {
    const engine = engineRef.current;
    if (!engine) return;
    setRecordError(null);
    try {
      const frame = composeFrame(engine, describeView());
      frame.canvas.toBlob((blob) => {
        if (!blob) {
          setRecordError('The PNG could not be encoded.');
          return;
        }
        download(blob, fileBase() + '-' + (level === 'tower' ? macro : level) + '.png');
      }, 'image/png');
    } catch (err) {
      setRecordError(message(err));
    }
  };

  const finishRecording = useCallback((save: boolean): void => {
    const recorder = recorderRef.current;
    recordingRef.current = null;
    recorderRef.current = null;
    frameRef.current = null;
    const engine = engineRef.current;
    if (engine) {
      engine.onFrame = null;
      engine.setForcedMotion(false);
    }
    towerRef.current?.stopJourney();
    saveRef.current = save;
    recorder?.stop();
    setRecording(null);
    setAnimate(false);
    setJourney(false);
  }, []);

  // Leaving the view in the middle of a recording drops it.  Declared before
  // the effects that drive the play, so that it runs first on unmount.
  useEffect(() => () => finishRecording(false), [finishRecording]);
  const startRecording = (mode: 'layer' | 'e2e'): void => {
    const engine = engineRef.current;
    setRecordOpen(false);
    if (!engine) return;
    if (mode === 'layer' && !group) {
      setRecordError('Select a layer first: its forward pass is what gets recorded.');
      return;
    }
    if (!recordingSupported()) {
      setRecordError('This browser cannot record video (MediaRecorder is unavailable).');
      return;
    }
    setRecordError(null);
    saveRef.current = true;
    try {
      // The play switches to the view it records: size the frames for that one.
      const frame = composeFrame(
        engine,
        describeView(mode === 'e2e' ? { level: 'tower', macro: 'tower' } : { level: 'block', macro }),
      );
      frameRef.current = frame;
      recorderRef.current = recordCanvas(frame.canvas, (blob, extension) => {
        if (saveRef.current) {
          download(blob, fileBase() + '-' + (mode === 'e2e' ? 'end-to-end' : 'layer') + '.' + extension);
        }
      });
      engine.onFrame = () => {
        const current = frameRef.current;
        if (current) drawFrame(current.context, engine, describeRef.current(), current.layout);
      };
      engine.setForcedMotion(true);
    } catch (err) {
      saveRef.current = false;
      recorderRef.current?.stop();
      recorderRef.current = null;
      frameRef.current = null;
      engine.onFrame = null;
      engine.setForcedMotion(false);
      setRecordError(message(err));
      return;
    }
    setPlaying(false);
    setMatrix(null);
    setStepIndex(0);
    setAnimate(true);
    const next: RecordingState = { mode, phase: mode === 'e2e' ? 'tower' : 'block' };
    recordingRef.current = next;
    setRecording(next);
    if (mode === 'e2e') {
      setMacro('tower');
      setLevel('tower');
    } else {
      setLevel('block');
    }
  };

  // End to end: the token's journey up the tower is the play that gets recorded.
  useEffect(() => {
    if (!recording || recording.phase !== 'tower' || level !== 'tower' || macro !== 'tower') return;
    const model = towerRef.current;
    if (!model) return;
    // Every kind of layer is presented once: the rest of its kind is run over.
    model.playJourney((layer) => {
      if (layer === null) {
        if (recordingRef.current) finishRecording(true);
        else setJourney(false);
        return;
      }
      const owner = groupForLayer(spec.layer_groups, layer);
      if (owner) onChangeSelection({ groupId: owner.id, layerIndex: layer });
    }, 'kinds');
    setJourney(true);
    return () => model.stopJourney();
  }, [recording, level, macro, spec, onChangeSelection, finishRecording]);

  // One layer: the pipeline steps play once, from the first to the last.
  useEffect(() => {
    if (!recording || recording.phase !== 'block' || level !== 'block') return;
    const last = Math.max(0, steps.length - 1);
    if (stepIndex >= last) {
      const timer = window.setTimeout(() => finishRecording(true), STEP_MS);
      return () => window.clearTimeout(timer);
    }
    const timer = window.setTimeout(() => setStepIndex((index) => Math.min(index + 1, last)), STEP_MS);
    return () => window.clearTimeout(timer);
  }, [recording, level, stepIndex, steps.length, finishRecording]);

  useEffect(() => {
    if (!recording) return;
    const started = Date.now();
    setRecordSeconds(0);
    const timer = window.setInterval(() => setRecordSeconds(Math.floor((Date.now() - started) / 1000)), 500);
    return () => window.clearInterval(timer);
  }, [recording]);

  useEffect(() => {
    if (!recordOpen) return;
    const onPointerDown = (event: PointerEvent) => {
      if (!recordMenuRef.current?.contains(event.target as Node)) setRecordOpen(false);
    };
    document.addEventListener('pointerdown', onPointerDown);
    return () => document.removeEventListener('pointerdown', onPointerDown);
  }, [recordOpen]);

  const onPointerMove = (event: ReactPointerEvent<HTMLDivElement>): void => {
    pointerRef.current = { x: event.clientX, y: event.clientY };
  };

  if (webglError) {
    return (
      <div className="flex h-full items-center justify-center p-8 text-center">
        <div>
          <p className="text-sm text-zinc-300">The 3D view needs WebGL, which this browser could not start.</p>
          <p className="mt-1 font-mono text-[11px] text-zinc-500">{webglError}</p>
        </div>
      </div>
    );
  }

  // What kind of model this is, named next to the view switch and in every frame.
  const signature = architectureSignature(spec);
  const compareSignature = compareSpec ? architectureSignature(compareSpec) : '';

  /**
   * What a view shows: the HUD legend, and the text of every PNG and video
   * frame.  `where` is the view itself unless a recording asks about the
   * view it is about to switch to, so that its frames are sized for it.
   */
  const describeView = (where: { level: Level; macro: Macro } = { level, macro }): ViewDetails => {
    if (where.level === 'tower' && where.macro === 'tower') {
      const perToken = spec.metrics.kv_cache_bytes_per_token;
      return {
        title: 'One floor per layer',
        subtitle:
          'Tower · ' +
          spec.model_name +
          (compareSpec ? ' vs ' + compareSpec.model_name : '') +
          (signature ? ' · ' + signature : '') +
          (compareSignature ? ' vs ' + compareSignature : ''),
        lines: [
          "Floor thickness is the layer's parameter count: cyan is attention, violet or green is feed-forward. The bright core is what one token reads, the dim flanks what it skips.",
          'The thin line under a floor is how far its attention reaches: the whole width for full attention, a short line for a sliding window, dashes for sparse attention, none for linear.',
          'Click a floor to select it, double-click to step inside. Drag to orbit, scroll to zoom.',
          'KV cache: ' +
            formatBytes(perToken) +
            ' per token, ' +
            formatBytes(perToken * contextTokens) +
            ' at ' +
            contextTokens.toLocaleString('en-US') +
            ' tokens.',
          selection && selection.layerIndex !== null && group
            ? 'Selected: layer ' + selection.layerIndex + ' · ' + BLOCK_LABEL[group.block_type] + ' · ' + paramsLine(group)
            : '',
        ],
      };
    }
    if (where.level === 'tower') {
      return {
        title: 'Every weight matrix as a building',
        subtitle: 'Parameter skyline · ' + DTYPE_LABEL[dtype] + ' · ' + spec.model_name,
        lines: [
          'Height is its size at the chosen dtype (square-root scale), footprint its shape (log scale).',
          'The bright core is the part one token reads. Click a building to select its layer.',
          group
            ? 'Selected: ' +
              group.name +
              (selection?.layerIndex != null ? ' · layer ' + selection.layerIndex : '') +
              ' · ' +
              paramsLine(group)
            : '',
        ],
      };
    }
    if (where.level === 'block') {
      return {
        title: 'Inside one block',
        subtitle: group
          ? 'Block · ' +
            (selection?.layerIndex != null ? 'layer ' + selection.layerIndex + ' of ' + Math.max(0, layerCount - 1) + ' · ' : '') +
            group.name +
            ' · ' +
            BLOCK_LABEL[group.block_type] +
            ' · ' +
            paramsLine(group)
          : 'Block',
        lines: [
          toyStatus === 'loading'
            ? 'Running the toy-scale forward pass…'
            : trace
              ? trace.scale_note
              : 'No toy forward pass for this model (paper-only models and an offline backend have none): geometry only.',
          trace?.planted_note ?? '',
          'The tower on the left marks the floor this block belongs to; click another floor to open that layer.',
          trace
            ? "A slab's side is log₁₀ of its parameters; bright rows are the token's strongest inputs."
            : "A slab's side is log₁₀ of its parameters.",
          trace ? 'Click a slab for its dot product, a token to follow it.' : '',
          step
            ? 'Step ' +
              (stepIndex + 1) +
              ' of ' +
              steps.length +
              ' · ' +
              step.stage +
              ' · ' +
              step.inputShape +
              ' → ' +
              step.outputShape
            : '',
        ],
      };
    }
    return {
      title: 'One dot product',
      subtitle:
        'Dot product · ' +
        (selectedMatrix
          ? selectedMatrix.label + (matrix && selectedMatrix.count > 1 ? ' · expert ' + matrix.copy : '') + ' · token t' + token + ' · '
          : '') +
        spec.model_name,
      lines: [
        trace?.scale_note ?? '',
        'Each cell is one toy weight; the sweep multiplies the input by a column and accumulates the output.',
        selectedMatrix
          ? matrixShape(selectedMatrix) +
            ' · ' +
            matrixParams(selectedMatrix) +
            ' params · ' +
            formatBytes(matrixBytes(selectedMatrix, dtype)) +
            ' at ' +
            DTYPE_LABEL[dtype]
          : '',
        check
          ? 'Recomputed here: x·W differs from the Python trace by at most ' +
            check.deviation.toFixed(4) +
            ' (largest output ' +
            check.scale.toFixed(2) +
            ').'
          : '',
      ],
    };
  };
  const view = describeView();
  describeRef.current = describeView;

  const layerIndex = selection?.layerIndex ?? null;
  const tokenCount = trace?.tokens ?? 0;
  const headCount = trace?.toy.num_heads ?? 0;
  const routedCopies = matrix && selectedMatrix && matrix.key.startsWith('expert_') ? trace?.topk[token] ?? [] : [];
  const sharedCopies =
    matrix && selectedMatrix && matrix.key.startsWith('shared_') && trace ? Array.from({ length: trace.toy.shared_experts }, (_, i) => i) : [];

  return (
    <div className="relative flex h-full min-h-0 flex-col overflow-hidden">
      {recording ? (
        <>
          {/* the play runs by itself: clicks wait until the recording is stopped */}
          <div className="absolute inset-0 z-20" aria-hidden="true" />
          <div className="pointer-events-none absolute bottom-2 right-2 z-30 flex items-center gap-1.5 rounded-md border border-atlas-line bg-zinc-950/90 px-2 py-1 text-[11px] text-zinc-300">
            <span className="h-2 w-2 animate-pulse rounded-full bg-rose-500" />
            Recording {recording.mode === 'e2e' ? 'end to end' : 'one layer'}
          </div>
        </>
      ) : null}

      {/* header: where am I, and what can I do here */}
      <header className="flex flex-wrap items-center gap-2 border-b border-atlas-line bg-atlas-panel/70 px-3 py-2">
        <nav className="flex min-w-0 items-center gap-1 text-xs" aria-label="3D level">
          <button
            type="button"
            onClick={openTower}
            aria-current={level === 'tower' ? 'page' : undefined}
            className={'rounded px-1.5 py-0.5 font-medium ' + (level === 'tower' ? 'text-zinc-100' : 'text-zinc-500 hover:text-zinc-300')}
          >
            {macro === 'skyline' ? 'Skyline' : 'Tower'}
          </button>
          {level !== 'tower' && group ? (
            <>
              <ChevronRight className="h-3 w-3 shrink-0 text-zinc-600" />
              <button
                type="button"
                onClick={openBlock}
                aria-current={level === 'block' ? 'page' : undefined}
                className={'truncate rounded px-1.5 py-0.5 font-medium ' + (level === 'block' ? 'text-zinc-100' : 'text-zinc-500 hover:text-zinc-300')}
              >
                Block{layerIndex !== null ? ' · layer ' + layerIndex : ''} · {BLOCK_LABEL[group.block_type]}
              </button>
            </>
          ) : null}
          {level === 'micro' && selectedMatrix ? (
            <>
              <ChevronRight className="h-3 w-3 shrink-0 text-zinc-600" />
              <span className="truncate px-1.5 py-0.5 font-medium text-zinc-100">
                {shortLabel(selectedMatrix)}
                {matrix && selectedMatrix.count > 1 ? ' · ' + (matrix.key.startsWith('shared_') ? 'shared ' : '') + 'expert ' + matrix.copy : ''}
              </span>
            </>
          ) : null}
        </nav>

        <div className="ml-auto flex flex-wrap items-center gap-2">
          {level === 'tower' && macro === 'tower' ? (
            <>
              <label className="flex items-center gap-2 text-[11px] text-zinc-500">
                Context
                <input
                  type="range"
                  min={0}
                  max={1000}
                  value={tokensToSlider(contextTokens)}
                  disabled={maxContext <= 1}
                  onChange={(event) => setContextTokens(sliderToTokens(Number(event.target.value)))}
                  aria-label="Context length in tokens"
                  className="h-1.5 w-28 accent-cyan-400"
                />
                <span className="w-40 font-mono text-zinc-300">
                  {contextTokens.toLocaleString('en-US')} tok · {formatBytes(spec.metrics.kv_cache_bytes_per_token * contextTokens)}
                </span>
              </label>
              <select value={compareId} onChange={(event) => setCompareId(event.target.value)} aria-label="Compare with another model" className={SELECT}>
                <option value="">Compare with…</option>
                <optgroup label="Presets">
                  {presets
                    .filter((entry) => entry.id !== activePreset)
                    .map((entry) => (
                      <option key={entry.id} value={'preset:' + entry.id}>
                        {entry.id}
                      </option>
                    ))}
                </optgroup>
                {registry.length ? (
                  <optgroup label="My models">
                    {registry.map((entry) => (
                      <option key={entry.id} value={'registry:' + entry.id}>
                        {entry.model_name}
                      </option>
                    ))}
                  </optgroup>
                ) : null}
              </select>
              <button type="button" onClick={sendToken} className={PRIMARY}>
                {journey ? <Square className="h-3 w-3" /> : <Send className="h-3 w-3" />}
                {journey ? 'Stop' : 'Send a token'}
              </button>
            </>
          ) : null}
          {level === 'tower' && macro === 'skyline' ? (
            <select value={dtype} onChange={(event) => setDtype(event.target.value as DtypeKey)} aria-label="Weight dtype" className={SELECT}>
              {(Object.keys(DTYPE_LABEL) as DtypeKey[]).map((key) => (
                <option key={key} value={key}>
                  {DTYPE_LABEL[key]}
                </option>
              ))}
            </select>
          ) : null}
          {level === 'block' && group ? (
            <>
              <button type="button" onClick={openTower} className={SECONDARY}>
                <ArrowLeft className="h-3.5 w-3.5" />
                Tower
              </button>
              <button
                type="button"
                onClick={() => onInspect({ groupId: group.id, layerIndex })}
                className={SECONDARY}
                title="Open this layer in the forward-pass inspector"
              >
                Forward pass
              </button>
              <button type="button" onClick={() => onOpenDetails({ groupId: group.id, layerIndex })} className={SECONDARY}>
                <Info className="h-3.5 w-3.5" />
                Details
              </button>
            </>
          ) : null}
          {level === 'micro' ? (
            <>
              <button type="button" onClick={openBlock} className={SECONDARY}>
                <ArrowLeft className="h-3.5 w-3.5" />
                Block
              </button>
              <button type="button" onClick={() => microRef.current?.restart()} className={SECONDARY}>
                <RotateCcw className="h-3.5 w-3.5" />
                Replay
              </button>
            </>
          ) : null}
          <button type="button" onClick={() => engineRef.current?.resetView()} className={SECONDARY} title="Frame the whole scene">
            <RotateCcw className="h-3.5 w-3.5" />
            Reset view
          </button>
          <button type="button" onClick={capture} className={SECONDARY} title="Save the current view as a PNG, with its names and details">
            <Camera className="h-3.5 w-3.5" />
            PNG
          </button>
          {recording ? (
            <button type="button" onClick={() => finishRecording(true)} className={PRIMARY + ' relative z-30'} title="Stop recording and save the video">
              <Square className="h-3 w-3" />
              Stop · {String(Math.floor(recordSeconds / 60)).padStart(2, '0')}:{String(recordSeconds % 60).padStart(2, '0')}
            </button>
          ) : (
            <div ref={recordMenuRef} className="relative">
              <button
                type="button"
                onClick={() => setRecordOpen((value) => !value)}
                aria-haspopup="menu"
                aria-expanded={recordOpen}
                title="Record a video of the play"
                className={SECONDARY}
              >
                <Video className="h-3.5 w-3.5" />
                Record
              </button>
              {recordOpen ? (
                <div role="menu" aria-label="Record a video" className="absolute right-0 top-full z-50 mt-1 w-72 rounded-lg border border-atlas-line bg-atlas-panel p-1 shadow-xl">
                  <button
                    type="button"
                    role="menuitem"
                    disabled={!group}
                    onClick={() => startRecording('layer')}
                    className="block w-full rounded-md px-2.5 py-2 text-left transition hover:bg-zinc-800/70 disabled:opacity-40"
                  >
                    <div className="text-xs font-medium text-zinc-200">One layer</div>
                    <div className="text-[11px] leading-snug text-zinc-500">
                      The forward pass inside the selected layer, step by step.
                    </div>
                  </button>
                  <button
                    type="button"
                    role="menuitem"
                    onClick={() => startRecording('e2e')}
                    className="block w-full rounded-md px-2.5 py-2 text-left transition hover:bg-zinc-800/70"
                  >
                    <div className="text-xs font-medium text-zinc-200">End to end</div>
                    <div className="text-[11px] leading-snug text-zinc-500">
                      One token up the tower: it stops at the first layer of every kind and runs over the rest.
                    </div>
                  </button>
                </div>
              ) : null}
            </div>
          )}
          {onFullscreen && !fullscreen && !recording ? <FullScreenButton onClick={onFullscreen} /> : null}
        </div>
        {recordError ? <span className="w-full text-right text-[11px] text-rose-300">{recordError}</span> : null}
      </header>

      {level === 'tower' ? (
        <div className="flex flex-wrap items-center gap-2 border-b border-atlas-line bg-atlas-panel/40 px-3 py-1.5">
          <div className="flex items-center rounded-md border border-atlas-line bg-atlas-bg p-0.5" role="group" aria-label="Whole-model view">
            {(['tower', 'skyline'] as Macro[]).map((item) => (
              <button
                key={item}
                type="button"
                onClick={() => setMacro(item)}
                aria-pressed={macro === item}
                className={'rounded px-2 py-1 text-[11px] font-medium transition ' + (macro === item ? 'bg-zinc-800 text-zinc-100' : 'text-zinc-500 hover:text-zinc-300')}
              >
                {item === 'tower' ? 'Tower' : 'Parameter skyline'}
              </button>
            ))}
          </div>
          {macro === 'tower' ? (
            <button type="button" onClick={openBlock} disabled={!group} className={SECONDARY}>
              Open block
            </button>
          ) : null}
          {/* what kind of model this is */}
          {signature ? (
            <span className="font-mono text-[11px] text-zinc-400">
              {signature}
              {compareSignature ? <span className="text-zinc-600">{' vs '}</span> : null}
              {compareSignature}
            </span>
          ) : null}
          {group ? (
            <span className="ml-auto flex items-center gap-2 text-[11px] text-zinc-500">
              <Badge accent={accentForBlock(group.block_type)}>{BLOCK_LABEL[group.block_type]}</Badge>
              {layerIndex !== null ? 'layer ' + layerIndex + ' of ' + Math.max(0, layerCount - 1) : group.name}
              <span className="font-mono">{paramsLine(group)}</span>
            </span>
          ) : null}
        </div>
      ) : null}

      {level === 'block' && group ? <LayerPicker spec={spec} selection={selection} group={group} onChangeSelection={onChangeSelection} /> : null}
      {level === 'block' && group && trace && steps.length ? (
        <FlowStrip
          steps={steps}
          stepIndex={Math.min(stepIndex, steps.length - 1)}
          onPick={(index) => {
            setPlaying(false);
            setStepIndex(index);
          }}
        />
      ) : null}

      {/* the scene */}
      <div className="relative min-h-0 flex-1" onPointerMove={onPointerMove}>
        <div ref={hostRef} className="absolute inset-0" />

        <Legend key={level + macro + (group?.id ?? '')} title={view.title} lines={view.lines} />

        {level === 'block' && !group ? (
          <div className="pointer-events-none absolute inset-0 flex items-center justify-center text-sm text-zinc-500">
            Select a layer to step inside it.
          </div>
        ) : null}

        <div
          ref={tooltipRef}
          role="tooltip"
          className={
            'pointer-events-none absolute left-0 top-0 z-10 max-w-xs rounded-lg border border-atlas-line bg-zinc-950/95 px-2.5 py-2 text-[11px] leading-snug shadow-lg ' +
            (hover ? '' : 'hidden')
          }
        >
          {hover ? (
            <>
              <div className="font-medium text-zinc-100">{hover.title}</div>
              {(hover.lines ?? []).filter(Boolean).map((line, index) => (
                <div key={index} className="text-zinc-400">
                  {line}
                </div>
              ))}
              {hover.hint ? <div className="mt-0.5 text-cyan-300/80">{hover.hint}</div> : null}
            </>
          ) : null}
        </div>
      </div>

      {/* controls of the current level */}
      {level === 'block' && group && trace ? (
        <div className="flex flex-wrap items-center gap-3 border-t border-atlas-line bg-atlas-panel/70 px-3 py-2">
          <button type="button" onClick={() => setPlaying((value) => !value)} className={PRIMARY} disabled={steps.length < 2}>
            {playing ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
            {playing ? 'Pause' : 'Play'}
          </button>
          <div className="flex items-center gap-1" role="group" aria-label="Token">
            <span className="mr-1 text-[11px] text-zinc-500">Token</span>
            {Array.from({ length: tokenCount }, (_, index) => (
              <button
                key={index}
                type="button"
                onClick={() => setToken(index)}
                aria-pressed={token === index}
                className={
                  'rounded px-1.5 py-0.5 font-mono text-[10px] transition ' +
                  (token === index ? 'bg-cyan-400/15 text-cyan-200 ring-1 ring-inset ring-cyan-400/40' : 'text-zinc-500 hover:text-zinc-300')
                }
              >
                t{index}
              </button>
            ))}
          </div>
          <label className="flex items-center gap-1.5 text-[11px] text-zinc-500">
            Head
            <select value={head} onChange={(event) => setHead(Number(event.target.value))} className={SELECT}>
              {Array.from({ length: headCount }, (_, index) => (
                <option key={index} value={index}>
                  {index + ' · ' + (trace.heads[index]?.label ?? '')}
                </option>
              ))}
            </select>
          </label>
          {step ? <span className="ml-auto truncate text-[11px] text-zinc-500">{step.stage}</span> : null}
        </div>
      ) : null}

      {level === 'micro' && trace && matrix ? (
        <div className="flex flex-wrap items-center gap-3 border-t border-atlas-line bg-atlas-panel/70 px-3 py-2">
          <div className="flex items-center gap-1" role="group" aria-label="Token">
            <span className="mr-1 text-[11px] text-zinc-500">Token</span>
            {Array.from({ length: tokenCount }, (_, index) => (
              <button
                key={index}
                type="button"
                onClick={() => setToken(index)}
                aria-pressed={token === index}
                className={
                  'rounded px-1.5 py-0.5 font-mono text-[10px] transition ' +
                  (token === index ? 'bg-cyan-400/15 text-cyan-200 ring-1 ring-inset ring-cyan-400/40' : 'text-zinc-500 hover:text-zinc-300')
                }
              >
                t{index}
              </button>
            ))}
          </div>
          {routedCopies.length || sharedCopies.length ? (
            <div className="flex items-center gap-1" role="group" aria-label="Expert">
              <span className="mr-1 text-[11px] text-zinc-500">{sharedCopies.length ? 'Shared expert' : 'Expert'}</span>
              {(sharedCopies.length ? sharedCopies : routedCopies).map((expert) => (
                <button
                  key={expert}
                  type="button"
                  onClick={() => setMatrix({ key: matrix.key, copy: expert })}
                  aria-pressed={matrix.copy === expert}
                  className={
                    'rounded px-1.5 py-0.5 font-mono text-[10px] transition ' +
                    (matrix.copy === expert ? 'bg-violet-400/15 text-violet-200 ring-1 ring-inset ring-violet-400/40' : 'text-zinc-500 hover:text-zinc-300')
                  }
                >
                  e{expert}
                </button>
              ))}
            </div>
          ) : null}
          <span className="ml-auto text-[11px] text-zinc-500">
            {trace.toy.hidden_size} of {trace.real.hidden_size.toLocaleString('en-US')} channels, {trace.tokens} tokens
          </span>
        </div>
      ) : null}
    </div>
  );
}
