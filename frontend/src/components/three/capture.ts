/**
 * PNG and video frames of the 3D view.
 *
 * The WebGL canvas holds the scene only: the names, the descriptions and the
 * site link live in HTML around it.  Every frame is therefore composed on a
 * 2D canvas: a title band, the scene with its labels (engine.drawTo), a band
 * with the descriptions of what is on screen, and the footer.
 */

import { SITE_LABEL } from '../../lib/site';
import { ACCENT_HEX, FONT_MONO, FONT_SANS, UI } from '../../lib/theme';
import type { SceneEngine } from './engine';

/** What a frame says about itself. */
export interface FrameDetails {
  /** The model. */
  title: string;
  /** Where the view is, e.g. "Block · layer 12 · MoE transformer". */
  subtitle: string;
  /** What the picture shows, one sentence per line. */
  lines: string[];
}

export interface FrameLayout {
  /** Size of the frame in CSS pixels; it is drawn at `scale` times this. */
  width: number;
  height: number;
  /** Height of the title band: taller when the subtitle takes a second line. */
  header: number;
  /** The subtitle, wrapped to the width. */
  subtitle: string[];
  /** Size of the scene inside the frame, in CSS pixels. */
  sceneWidth: number;
  sceneHeight: number;
  scale: number;
  /** The description lines, wrapped to the width. */
  lines: string[];
}

export interface Frame {
  canvas: HTMLCanvasElement;
  context: CanvasRenderingContext2D;
  layout: FrameLayout;
}

const PAD = 20;
const HEADER = 62;
/** Distance between the subtitle's lines when it wraps. */
const SUBTITLE_LINE = 16;
const FOOTER = 34;
const BAND_PAD = 12;
const LINE = 19;
const MAX_LINES = 7;
/** Widest frame in pixels: a larger view is scaled down to it. */
const WIDEST = 1920;

let measureContext: CanvasRenderingContext2D | null = null;

/** Greedy word wrap at the context's current font. */
function wrap(context: CanvasRenderingContext2D, content: string, maxWidth: number): string[] {
  const lines: string[] = [];
  let current = '';
  for (const word of content.split(/\s+/).filter(Boolean)) {
    const candidate = current ? current + ' ' + word : word;
    if (!current || context.measureText(candidate).width <= maxWidth) {
      current = candidate;
    } else {
      lines.push(current);
      current = word;
    }
  }
  if (current) lines.push(current);
  return lines;
}

/** Cuts `content` to one line that fits. */
function fit(context: CanvasRenderingContext2D, content: string, maxWidth: number): string {
  if (context.measureText(content).width <= maxWidth) return content;
  let cut = content;
  while (cut.length > 1 && context.measureText(cut + '…').width > maxWidth) cut = cut.slice(0, -1);
  return cut.trimEnd() + '…';
}

function even(value: number): number {
  return Math.max(2, Math.round(value / 2) * 2);
}

/** Measure a frame for the current view and its details. */
export function planFrame(engine: SceneEngine, details: FrameDetails): FrameLayout {
  if (!measureContext) measureContext = document.createElement('canvas').getContext('2d');
  const context = measureContext;
  if (!context) throw new Error('This browser did not provide a 2D canvas context.');
  const { width, height } = engine.size();
  // The brand sits at the right of the title band's first line.
  const textWidth = width - PAD * 2 - 120;
  context.font = '400 12px ' + FONT_SANS;
  // A long subtitle wraps instead of being cut: it names the architecture.
  const wrapped = wrap(context, details.subtitle, textWidth);
  const subtitle = wrapped.slice(0, 2);
  if (wrapped.length > 2) subtitle[1] = fit(context, wrapped.slice(1).join(' '), textWidth);
  const header = HEADER + (subtitle.length - 1) * SUBTITLE_LINE;
  const lines = details.lines
    .filter(Boolean)
    .flatMap((line) => wrap(context, line, width - PAD * 2))
    .slice(0, MAX_LINES);
  const band = lines.length ? BAND_PAD * 2 + lines.length * LINE : 0;
  return {
    width,
    height: header + height + band + FOOTER,
    header,
    subtitle,
    sceneWidth: width,
    sceneHeight: height,
    scale: Math.min(2, Math.max(1, WIDEST / Math.max(width, 1))),
    lines,
  };
}

/** Draw one frame: the title band, the scene with its labels, the descriptions and the footer. */
export function drawFrame(
  context: CanvasRenderingContext2D,
  engine: SceneEngine,
  details: FrameDetails,
  layout: FrameLayout,
): void {
  const { width, height, scale, lines, header, subtitle } = layout;
  context.setTransform(scale, 0, 0, scale, 0, 0);
  context.fillStyle = UI.bg;
  context.fillRect(0, 0, width, height);
  context.textBaseline = 'middle';
  context.textAlign = 'left';

  // Title band: the model, where the view is, and the brand.
  const textWidth = width - PAD * 2 - 120;
  context.font = '700 20px ' + FONT_SANS;
  context.fillStyle = UI.text;
  context.fillText(fit(context, details.title, textWidth), PAD, 24);
  context.font = '400 12px ' + FONT_SANS;
  context.fillStyle = UI.textMuted;
  subtitle.forEach((line, index) => context.fillText(line, PAD, 46 + index * SUBTITLE_LINE));
  context.font = '700 11px ' + FONT_SANS;
  context.fillStyle = ACCENT_HEX.attention;
  context.textAlign = 'right';
  context.fillText('MODELATLAS', width - PAD, 24);

  // The scene, with the labels it shows on screen.
  engine.drawTo(context, 0, header, layout.sceneWidth, layout.sceneHeight);

  // What the picture shows.  The lines are wrapped again for the current text
  // (a step's name changes while a recording runs) and cut to the planned band.
  context.font = '400 12px ' + FONT_SANS;
  context.fillStyle = UI.textMuted;
  context.textAlign = 'left';
  const wrapped = details.lines
    .filter(Boolean)
    .flatMap((line) => wrap(context, line, width - PAD * 2))
    .slice(0, lines.length);
  let y = header + layout.sceneHeight + BAND_PAD;
  for (const line of wrapped) {
    context.fillText(fit(context, line, width - PAD * 2), PAD, y + LINE / 2);
    y += LINE;
  }

  // Footer: who made it and where it lives.
  const footerTop = height - FOOTER;
  context.strokeStyle = UI.line;
  context.lineWidth = 1;
  context.beginPath();
  context.moveTo(0, footerTop + 0.5);
  context.lineTo(width, footerTop + 0.5);
  context.stroke();
  context.font = '400 11px ' + FONT_SANS;
  context.fillStyle = UI.textFaint;
  context.fillText('Generated by ModelAtlas', PAD, footerTop + FOOTER / 2);
  context.font = '400 11px ' + FONT_MONO;
  context.fillStyle = ACCENT_HEX.attention;
  context.textAlign = 'right';
  context.fillText(SITE_LABEL, width - PAD, footerTop + FOOTER / 2);
}

/** A new canvas holding the current view, its labels and its details. */
export function composeFrame(engine: SceneEngine, details: FrameDetails): Frame {
  const layout = planFrame(engine, details);
  const canvas = document.createElement('canvas');
  canvas.width = even(layout.width * layout.scale);
  canvas.height = even(layout.height * layout.scale);
  const context = canvas.getContext('2d');
  if (!context) throw new Error('This browser did not provide a 2D canvas context.');
  drawFrame(context, engine, details, layout);
  return { canvas, context, layout };
}

/** Save a blob under a file name. */
export function download(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 5000);
}

/** True when this browser can turn the frames of a canvas into a video. */
export function recordingSupported(): boolean {
  return typeof MediaRecorder !== 'undefined' && typeof HTMLCanvasElement.prototype.captureStream === 'function';
}

export interface Recording {
  /** Stop recording; the video is handed to the callback given to recordCanvas. */
  stop(): void;
}

const MIME_TYPES = ['video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/webm', 'video/mp4'];

/** Record whatever is drawn on `canvas` from now on, 30 frames a second. */
export function recordCanvas(
  canvas: HTMLCanvasElement,
  onDone: (blob: Blob, extension: string) => void,
): Recording {
  const stream = canvas.captureStream(30);
  const mimeType = MIME_TYPES.find((type) => MediaRecorder.isTypeSupported(type));
  let recorder: MediaRecorder;
  try {
    recorder = new MediaRecorder(stream, { ...(mimeType ? { mimeType } : {}), videoBitsPerSecond: 8_000_000 });
  } catch (error) {
    stream.getTracks().forEach((track) => track.stop());
    throw error;
  }
  const chunks: BlobPart[] = [];
  recorder.ondataavailable = (event) => {
    if (event.data.size) chunks.push(event.data);
  };
  recorder.onstop = () => {
    stream.getTracks().forEach((track) => track.stop());
    const type = recorder.mimeType || mimeType || 'video/webm';
    onDone(new Blob(chunks, { type }), type.includes('mp4') ? 'mp4' : 'webm');
  };
  recorder.start(250);
  return {
    stop() {
      if (recorder.state !== 'inactive') recorder.stop();
    },
  };
}
