import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { motion, useReducedMotion } from 'framer-motion';
import { Check, Info, Layers, Pause, Play, Repeat, RotateCcw, StepBack, StepForward } from 'lucide-react';
import type { LayerInspectorProps } from './contracts';
import type { LayerGroup } from '../types';
import { buildSteps, stepExplanation } from './inspector/pipeline';
import { LayerPicker } from './inspector/LayerPicker';
import { FlowStrip } from './inspector/FlowStrip';
import { StageView } from './inspector/StageView';
import { Packet, ShapeChip } from './inspector/primitives';
import { Badge, FullScreenButton } from './ui';
import { formatParams, isUndisclosed, stackLayerCount } from '../lib/format';
import { ACCENT_HEX, BLOCK_LABEL, accentAlpha, accentForBlock } from '../lib/theme';

/** Milliseconds per pipeline step at 1x. */
const STEP_MS = 1600;

function paramsLine(group: LayerGroup | null): string {
  if (!group) return '';
  const total = isUndisclosed(group.param_count) ? 'Not disclosed' : formatParams(group.param_count);
  const active = isUndisclosed(group.active_param_count) ? 'Not disclosed' : formatParams(group.active_param_count);
  return total + ' total / ' + active + ' active';
}

export function LayerInspector({
  spec,
  selection,
  onChangeSelection,
  onOpenDetails,
  fullscreen,
  onFullscreen,
}: LayerInspectorProps) {
  const group = useMemo(
    () => spec.layer_groups.find((item) => item.id === selection?.groupId) ?? null,
    [spec, selection],
  );
  const steps = useMemo(() => (group ? buildSteps(group) : []), [group]);

  const [stepIndex, setStepIndex] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [loop, setLoop] = useState(true);
  const reduced = useReducedMotion() ?? false;

  const rowRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const [packetY, setPacketY] = useState(0);

  // Height of the stage area, so the visuals can size themselves to fit.
  const [vizHeight, setVizHeight] = useState(0);
  const observerRef = useRef<ResizeObserver | null>(null);
  const setVizRef = useCallback((element: HTMLDivElement | null) => {
    observerRef.current?.disconnect();
    observerRef.current = null;
    if (!element) return;
    setVizHeight(element.clientHeight);
    const observer = new ResizeObserver(() => setVizHeight(element.clientHeight));
    observer.observe(element);
    observerRef.current = observer;
  }, []);
  useEffect(() => () => observerRef.current?.disconnect(), []);

  // A new group restarts the animation from the top of the pipeline.
  useEffect(() => {
    setStepIndex(0);
  }, [group?.id]);

  useEffect(() => {
    setStepIndex((index) => Math.min(index, Math.max(0, steps.length - 1)));
  }, [steps.length]);

  // Auto advance.
  useEffect(() => {
    if (!playing || steps.length === 0) return;
    const timer = window.setTimeout(() => {
      if (stepIndex + 1 >= steps.length) {
        if (loop) setStepIndex(0);
        else setPlaying(false);
      } else {
        setStepIndex(stepIndex + 1);
      }
    }, STEP_MS / speed);
    return () => window.clearTimeout(timer);
  }, [playing, stepIndex, speed, steps.length, loop]);

  // Keyboard: space toggles play, arrows step.
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      if (target) {
        const tag = target.tagName;
        if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || target.isContentEditable) return;
      }
      if (event.key === ' ' || event.code === 'Space') {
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
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [steps.length]);

  // Keep the travelling packet aligned with the active rail row.
  useLayoutEffect(() => {
    const row = rowRefs.current[stepIndex];
    if (!row) return;
    setPacketY(row.offsetTop + row.offsetHeight / 2 - 5);
  }, [stepIndex, steps.length]);

  const step = steps[stepIndex];
  const accent = step?.accent ?? 'attention';
  const totalLayers = stackLayerCount(spec.layer_groups);
  const layerLabel =
    selection && selection.layerIndex !== null
      ? 'Layer ' + selection.layerIndex + ' of ' + (totalLayers - 1)
      : null;

  const goto = (index: number) => {
    setPlaying(false);
    setStepIndex(Math.min(Math.max(index, 0), Math.max(0, steps.length - 1)));
  };

  return (
    <div className="flex h-full min-h-0 flex-col overflow-hidden">
      {/* header */}
      <header className="flex flex-wrap items-center gap-2 border-b border-atlas-line bg-atlas-panel/70 px-3 py-2">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-2">
            <h2 className="truncate text-sm font-semibold text-zinc-100">
              {group ? group.name : 'Forward pass inspector'}
            </h2>
            {group ? (
              <Badge accent={accentForBlock(group.block_type)}>{BLOCK_LABEL[group.block_type]}</Badge>
            ) : null}
            {layerLabel ? <span className="font-mono text-[11px] text-zinc-500">{layerLabel}</span> : null}
          </div>
        </div>
        <span className="text-[11px] text-zinc-500">{paramsLine(group)}</span>
        <button
          type="button"
          onClick={() => selection && onOpenDetails(selection)}
          disabled={!selection}
          className="ml-auto inline-flex items-center gap-1 rounded-md border border-atlas-line bg-atlas-bg px-2 py-1 text-[11px] font-medium text-zinc-300 transition hover:border-cyan-400/40 hover:text-cyan-200 disabled:opacity-40"
        >
          <Info className="h-3.5 w-3.5" />
          Details
        </button>
        {onFullscreen && !fullscreen ? <FullScreenButton onClick={onFullscreen} /> : null}
      </header>

      <LayerPicker spec={spec} selection={selection} group={group} onChangeSelection={onChangeSelection} />

      {group && steps.length > 0 ? (
        <FlowStrip steps={steps} stepIndex={stepIndex} onPick={goto} />
      ) : null}

      {/* rail + stage */}
      <div className="flex min-h-0 flex-1 gap-3 overflow-hidden p-3">
        {group && steps.length > 0 ? (
          <div className="w-[340px] shrink-0 overflow-y-auto pr-1">
            <div className="relative flex flex-col gap-1.5 pl-4">
              <motion.div
                className="absolute left-0 top-0"
                initial={false}
                animate={{ y: packetY }}
                transition={reduced ? { duration: 0 } : { type: 'spring', stiffness: 240, damping: 28 }}
              >
                <Packet accent={accent} size={10} />
              </motion.div>
              {steps.map((item, index) => {
                const done = index < stepIndex;
                const isCurrent = index === stepIndex;
                const hex = ACCENT_HEX[item.accent];
                return (
                  <button
                    key={item.id}
                    ref={(element) => {
                      rowRefs.current[index] = element;
                    }}
                    type="button"
                    data-rail={item.id}
                    onClick={() => goto(index)}
                    title={item.stage + ' - ' + item.inputShape + ' -> ' + item.outputShape}
                    className="w-full rounded-lg border px-2 py-1.5 text-left transition"
                    style={{
                      borderColor: isCurrent ? accentAlpha(item.accent, 0.5) : '#27272a',
                      backgroundColor: isCurrent ? accentAlpha(item.accent, 0.09) : 'rgba(14,14,17,0.7)',
                    }}
                  >
                    <div className="flex items-center gap-1.5">
                      <span
                        className="shrink-0 font-mono text-[10px]"
                        style={{ color: isCurrent ? hex : '#52525b' }}
                      >
                        {String(index + 1).padStart(2, '0')}
                      </span>
                      <span
                        className="min-w-0 flex-1 truncate text-[11px] font-medium"
                        style={{ color: isCurrent ? '#e4e4e7' : '#a1a1aa' }}
                      >
                        {item.stage}
                      </span>
                      {done ? <Check className="h-3 w-3 shrink-0 text-emerald-400/80" /> : null}
                    </div>
                    <div className="mt-1 flex items-center gap-1 font-mono text-[9px] text-zinc-500">
                      <span className="truncate">{item.inputShape}</span>
                      <span className="shrink-0 text-zinc-700">&rarr;</span>
                      <span className="truncate">{item.outputShape}</span>
                    </div>
                  </button>
                );
              })}
            </div>
          </div>
        ) : null}

        <div className="flex min-w-0 flex-1 flex-col overflow-hidden rounded-xl border border-atlas-line bg-atlas-panel/60">
          {step && group ? (
            <>
              <div className="flex items-center gap-2 border-b border-atlas-line px-3 py-2">
                <span className="font-mono text-[10px]" style={{ color: ACCENT_HEX[accent] }}>
                  {String(stepIndex + 1).padStart(2, '0')}
                </span>
                <h3 className="truncate text-[13px] font-semibold text-zinc-100">{step.stage}</h3>
                <Badge accent={accent}>{step.label}</Badge>
              </div>
              <div className="flex min-h-0 flex-1 overflow-hidden">
                <div className="min-h-0 flex-1 overflow-y-auto p-4" data-viz="1" ref={setVizRef}>
                  <div className="mx-auto flex min-h-full w-full max-w-[820px] flex-col items-center justify-center">
                    <StageView
                      key={group.id + ':' + step.id + ':' + (selection?.layerIndex ?? 'x')}
                      group={group}
                      step={step}
                      layerIndex={selection?.layerIndex ?? null}
                      active
                      durationMs={STEP_MS / speed}
                      reduced={reduced}
                      maxHeight={Math.max(120, vizHeight - 32)}
                    />
                  </div>
                </div>
                <div className="w-[220px] shrink-0 overflow-y-auto border-l border-atlas-line p-3 xl:w-[280px]">
                  <div className="mb-2 flex flex-wrap items-center gap-1.5">
                    <ShapeChip text={step.inputShape} accent={accent} subtle />
                    <span className="text-zinc-600">&rarr;</span>
                    <ShapeChip text={step.outputShape} accent={accent} />
                  </div>
                  {step.note ? (
                    <div className="text-[11px] leading-relaxed text-zinc-400">{step.note}</div>
                  ) : null}
                  {stepExplanation(group, step.id) ? (
                    <div className="mt-1.5 text-[11px] leading-relaxed text-zinc-500">
                      {stepExplanation(group, step.id)}
                    </div>
                  ) : null}
                </div>
              </div>
            </>
          ) : (
            <div className="flex flex-1 items-center justify-center px-6 text-center">
              <div>
                <Layers className="mx-auto h-5 w-5 text-zinc-700" />
                <p className="mt-2 text-sm text-zinc-400">Select a layer to inspect its forward pass.</p>
                <p className="mt-1 text-[11px] text-zinc-600">
                  Pick a group above, or open the mindmap and choose a layer.
                </p>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* controls */}
      {group && steps.length > 0 ? (
        <div className="flex flex-wrap items-center gap-2 border-t border-atlas-line bg-atlas-panel/70 px-3 py-2">
          <button
            type="button"
            onClick={() => setPlaying((value) => !value)}
            className="inline-flex items-center gap-1.5 rounded-md border border-cyan-400/30 bg-cyan-400/10 px-2 py-1 text-[11px] font-medium text-cyan-200 transition hover:bg-cyan-400/20"
          >
            {playing ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
            {playing ? 'Pause' : 'Play'}
          </button>
          <button
            type="button"
            onClick={() => goto(stepIndex - 1)}
            disabled={stepIndex === 0}
            title="Step back (left arrow)"
            className="inline-flex h-6 w-6 items-center justify-center rounded border border-atlas-line bg-atlas-bg text-zinc-400 transition hover:text-zinc-200 disabled:opacity-30"
          >
            <StepBack className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={() => goto(stepIndex + 1)}
            disabled={stepIndex >= steps.length - 1}
            title="Step forward (right arrow)"
            className="inline-flex h-6 w-6 items-center justify-center rounded border border-atlas-line bg-atlas-bg text-zinc-400 transition hover:text-zinc-200 disabled:opacity-30"
          >
            <StepForward className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={() => goto(0)}
            title="Restart"
            className="inline-flex h-6 w-6 items-center justify-center rounded border border-atlas-line bg-atlas-bg text-zinc-400 transition hover:text-zinc-200"
          >
            <RotateCcw className="h-3.5 w-3.5" />
          </button>

          <div className="ml-2 flex items-center gap-2">
            <span className="text-[10px] uppercase tracking-[0.12em] text-zinc-500">speed</span>
            <input
              type="range"
              min={0.25}
              max={3}
              step={0.25}
              value={speed}
              onChange={(event) => setSpeed(Number(event.target.value))}
              aria-label="Playback speed"
              className="h-4 w-28 cursor-pointer accent-cyan-400"
            />
            <span className="w-10 font-mono text-[11px] text-zinc-300">{speed.toFixed(2)}x</span>
          </div>

          <button
            type="button"
            onClick={() => setLoop((value) => !value)}
            aria-pressed={loop}
            title="Loop the animation"
            className="inline-flex items-center gap-1 rounded-md border px-2 py-1 text-[11px] font-medium transition"
            style={{
              color: loop ? '#a78bfa' : '#71717a',
              backgroundColor: loop ? 'rgba(167,139,250,0.12)' : 'transparent',
              boxShadow: loop ? 'inset 0 0 0 1px rgba(167,139,250,0.35)' : 'inset 0 0 0 1px #27272a',
            }}
          >
            <Repeat className="h-3.5 w-3.5" />
            loop
          </button>

          <span className="ml-auto font-mono text-[11px] text-zinc-500">
            step {stepIndex + 1} / {steps.length}
          </span>
          <span className="hidden text-[10px] text-zinc-600 sm:inline">
            space = play/pause, arrows = step
          </span>
        </div>
      ) : null}
    </div>
  );
}
