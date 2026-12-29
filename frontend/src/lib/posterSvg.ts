/**
 * Poster builder: turns an ArchitectureSpec into a self-contained SVG poster.
 *
 * The output has no external dependencies (no fonts, images, stylesheets or
 * foreignObject), so the exported file opens identically in browsers, Figma
 * and Inkscape. Text is wrapped with a canvas measurement when one is
 * available and with a character-width estimate otherwise.
 */

import type { ArchitectureSpec, LayerGroup } from '../types';
import { SITE_LABEL, SITE_URL } from './site';
import { ACCENT_HEX, FONT_MONO, FONT_SANS, UI, accentForBlock, type AccentName } from './theme';
import {
  formatBytes,
  formatContext,
  formatExact,
  formatLayerRanges,
  formatParams,
  formatPercent,
  isTransformerGroup,
  isUndisclosed,
  stackLayerCount,
} from './format';

export interface PosterSvg {
  /** Full SVG document, including the XML prolog. */
  svg: string;
  width: number;
  height: number;
}

const WIDTH = 1200;
const PAD = 56;
const CONTENT_W = WIDTH - PAD * 2;
const TARGET_HEIGHT = 1700;
const MIN_GAP = 22;
const MAX_GAP = 64;
const FOOTER_GAP = 24;

/** How much prose each card may show before the poster gets too tall. */
interface Density {
  attentionLines: number;
  ffnLines: number;
  trainingLines: number;
}

const DENSITIES: Density[] = [
  { attentionLines: 8, ffnLines: 8, trainingLines: 4 },
  { attentionLines: 7, ffnLines: 7, trainingLines: 4 },
  { attentionLines: 6, ffnLines: 6, trainingLines: 3 },
  { attentionLines: 6, ffnLines: 6, trainingLines: 2 },
];

const SANS = FONT_SANS;
const MONO = FONT_MONO;

const SANS_RATIO = 0.52;
const MONO_RATIO = 0.602;

type Family = 'sans' | 'mono';

interface TextOptions {
  size?: number;
  weight?: number;
  fill?: string;
  family?: Family;
  anchor?: 'start' | 'middle' | 'end';
  spacing?: number;
  opacity?: number;
  italic?: boolean;
}

interface Block {
  height: number;
  render: (y: number) => string;
}

/* ------------------------------------------------------------------ text -- */

function familyStack(family: Family): string {
  return family === 'mono' ? MONO : SANS;
}

function num(value: number): string {
  return String(Math.round(value * 100) / 100);
}

export function escapeXml(value: string): string {
  return value
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&apos;');
}

function text(content: string, x: number, y: number, options: TextOptions = {}): string {
  const size = options.size ?? 12;
  const weight = options.weight ?? 400;
  const family = options.family ?? 'sans';
  const attrs = [
    `x="${num(x)}"`,
    `y="${num(y)}"`,
    `font-family="${familyStack(family)}"`,
    `font-size="${num(size)}"`,
    `font-weight="${weight}"`,
    `fill="${options.fill ?? UI.text}"`,
  ];
  if ((options.anchor ?? 'start') !== 'start') attrs.push(`text-anchor="${options.anchor}"`);
  if (options.spacing) attrs.push(`letter-spacing="${num(options.spacing)}"`);
  if (options.opacity !== undefined) attrs.push(`opacity="${num(options.opacity)}"`);
  if (options.italic) attrs.push('font-style="italic"');
  return `<text ${attrs.join(' ')}>${escapeXml(content)}</text>`;
}

let measureContext: CanvasRenderingContext2D | null | undefined;

function context2d(): CanvasRenderingContext2D | null {
  if (measureContext !== undefined) return measureContext;
  measureContext = null;
  if (typeof document !== 'undefined') {
    try {
      measureContext = document.createElement('canvas').getContext('2d');
    } catch {
      measureContext = null;
    }
  }
  return measureContext;
}

/** Width of `content` in pixels for the given font. */
export function measureText(
  content: string,
  size: number,
  weight = 400,
  family: Family = 'sans',
): number {
  const context = context2d();
  if (context) {
    context.font = `${weight} ${size}px ${familyStack(family)}`;
    if (context.font.includes(String(size))) {
      return context.measureText(content).width;
    }
  }
  const ratio = family === 'mono' ? MONO_RATIO : SANS_RATIO;
  return content.length * size * ratio;
}

/** Greedy word wrap. */
export function wrapText(
  content: string,
  maxWidth: number,
  size: number,
  weight = 400,
  family: Family = 'sans',
): string[] {
  const words = content.split(/\s+/).filter((word) => word.length > 0);
  const lines: string[] = [];
  let current = '';
  for (const word of words) {
    const candidate = current ? current + ' ' + word : word;
    if (!current || measureText(candidate, size, weight, family) <= maxWidth) {
      current = candidate;
    } else {
      lines.push(current);
      current = word;
    }
  }
  if (current) lines.push(current);
  return lines;
}

/** Cuts `content` so that it fits, without adding an ellipsis. */
function cutToWidth(
  content: string,
  maxWidth: number,
  size: number,
  weight = 400,
  family: Family = 'sans',
): string {
  if (measureText(content, size, weight, family) <= maxWidth) return content;
  let cut = content;
  while (cut.length > 0 && measureText(cut, size, weight, family) > maxWidth) {
    cut = cut.slice(0, -1);
  }
  return cut.replace(/\s+$/, '');
}

function ellipsize(
  content: string,
  maxWidth: number,
  size: number,
  weight = 400,
  family: Family = 'sans',
): string {
  if (measureText(content, size, weight, family) <= maxWidth) return content;
  return clipWithEllipsis(content, maxWidth, size, weight, family);
}

/** Truncates a line that was cut off and marks it with an ellipsis. */
function clipWithEllipsis(
  content: string,
  maxWidth: number,
  size: number,
  weight = 400,
  family: Family = 'sans',
): string {
  const budget = maxWidth - measureText('…', size, weight, family);
  return cutToWidth(content, Math.max(0, budget), size, weight, family) + '…';
}

/** Keeps at most `maxLines` lines and ellipsises the last one. */
function clipLines(
  lines: string[],
  maxLines: number,
  maxWidth: number,
  size: number,
  weight = 400,
  family: Family = 'sans',
): string[] {
  if (lines.length <= maxLines) return lines;
  const kept = lines.slice(0, maxLines);
  kept[maxLines - 1] = clipWithEllipsis(kept[maxLines - 1], maxWidth, size, weight, family);
  return kept;
}

/** Largest size (<= `size`) at which `content` still fits in `maxWidth`. */
function fitSize(content: string, maxWidth: number, size: number, weight = 700, min = 12): number {
  let current = size;
  while (current > min && measureText(content, current, weight) > maxWidth) {
    current -= 1;
  }
  return current;
}

/* ------------------------------------------------------------- primitives -- */

function rect(
  x: number,
  y: number,
  w: number,
  h: number,
  rx: number,
  fill: string,
  stroke?: string,
  opacity?: number,
): string {
  const attrs = [
    `x="${num(x)}"`,
    `y="${num(y)}"`,
    `width="${num(Math.max(0, w))}"`,
    `height="${num(Math.max(0, h))}"`,
    `rx="${num(rx)}"`,
    `fill="${fill}"`,
  ];
  if (stroke) attrs.push(`stroke="${stroke}"`);
  if (opacity !== undefined) attrs.push(`opacity="${num(opacity)}"`);
  return `<rect ${attrs.join(' ')} />`;
}

function line(x1: number, y1: number, x2: number, y2: number, stroke: string, width = 1, opacity?: number): string {
  const attrs = [
    `x1="${num(x1)}"`,
    `y1="${num(y1)}"`,
    `x2="${num(x2)}"`,
    `y2="${num(y2)}"`,
    `stroke="${stroke}"`,
    `stroke-width="${num(width)}"`,
  ];
  if (opacity !== undefined) attrs.push(`opacity="${num(opacity)}"`);
  return `<line ${attrs.join(' ')} />`;
}

/** Colour with an alpha channel, used for translucent fills. */
function alpha(hex: string, value: number): string {
  const raw = hex.replace('#', '');
  const r = parseInt(raw.slice(0, 2), 16);
  const g = parseInt(raw.slice(2, 4), 16);
  const b = parseInt(raw.slice(4, 6), 16);
  return `rgba(${r}, ${g}, ${b}, ${value})`;
}

/* ------------------------------------------------------------ label helpers -- */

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

const PATTERN_LABEL: Record<string, string> = {
  causal: 'Causal',
  sliding_window: 'Sliding window',
  sparse: 'Sparse',
  full: 'Full (bidirectional)',
  linear: 'Linear',
  none: 'None',
};

const PARAMS_SOURCE_LABEL: Record<string, string> = {
  safetensors_index: 'safetensors index',
  config_formula: 'config formula',
  reported: 'reported by the source',
};

function isoDate(value: string): string {
  const match = /^(\d{4}-\d{2}-\d{2})/.exec(value);
  return match ? match[1] : value;
}

function cleanGroupName(group: LayerGroup): string {
  return group.name.replace(/\s*\((?:layers?|layer)[^)]*\)\s*$/i, '').trim() || group.name;
}

/** Group name, disambiguated with the layer range when two groups share a name. */
function legendLabel(group: LayerGroup, all: LayerGroup[]): string {
  const name = cleanGroupName(group);
  const duplicated = all.filter((other) => cleanGroupName(other) === name).length > 1;
  if (!duplicated) return name;
  const range = groupRangeLabel(group);
  return range.startsWith('L') ? name + ' (' + range + ')' : name;
}

function groupRangeLabel(group: LayerGroup): string {
  if (isTransformerGroup(group.block_type)) {
    const ranges = formatLayerRanges(group.layer_indices);
    return ranges ? 'L' + ranges : 'L-';
  }
  if (group.block_type === 'vision_encoder') {
    return group.repeat > 1 ? group.repeat + ' blocks' : 'vision encoder';
  }
  if (group.block_type === 'embedding') return 'input stage';
  return 'output stage';
}

/** "Not disclosed" when the value is missing, otherwise the formatted number. */
function numberOrUndisclosed(value: number | null | undefined, format: (n: number) => string): string {
  if (value === null || value === undefined || isUndisclosed(value)) return 'Not disclosed';
  return format(value);
}

function textOrUndisclosed(value: string | null | undefined): string {
  if (value === null || value === undefined || isUndisclosed(value)) return 'Not disclosed';
  return value;
}

/* ------------------------------------------------------------------ blocks -- */

function sectionTitle(x: number, y: number, label: string, right?: string): string {
  const parts = [
    rect(x, y - 9, 3, 13, 1.5, ACCENT_HEX.attention),
    text(label, x + 11, y, { size: 11, weight: 700, fill: UI.textMuted, spacing: 2 }),
  ];
  if (right) {
    parts.push(text(right, x + CONTENT_W, y, { size: 11, fill: UI.textFaint, anchor: 'end' }));
  }
  return parts.join('');
}

interface Tile {
  label: string;
  value: string;
  sub: string;
  accent: AccentName;
  muted: boolean;
}

function buildTiles(spec: ArchitectureSpec): Tile[] {
  const m = spec.metrics;
  const layerSplit = m.moe_layers
    ? m.moe_layers + ' MoE / ' + (m.dense_layers ?? 0) + ' dense'
    : 'all dense';
  const kvFull = m.context_length
    ? formatBytes(m.kv_cache_bytes_per_token * m.context_length) + ' at full ctx'
    : 'not disclosed';
  return [
    {
      label: 'Total params',
      value: formatParams(m.total_params),
      sub: formatExact(m.total_params),
      accent: 'neutral',
      muted: false,
    },
    {
      label: 'Active params',
      value: formatParams(m.active_params),
      sub: formatPercent(m.active_params, m.total_params) + ' per token',
      accent: 'moe',
      muted: false,
    },
    {
      label: 'Layers',
      value: String(m.num_layers),
      sub: layerSplit,
      accent: 'attention',
      muted: false,
    },
    {
      label: 'Hidden size',
      value: formatExact(m.hidden_size),
      sub: 'vocab ' + (isUndisclosed(m.vocab_size) ? 'n/a' : formatExact(m.vocab_size)),
      accent: 'dense',
      muted: false,
    },
    {
      label: 'Context',
      value: formatContext(m.context_length),
      sub: m.dtype ?? 'not disclosed',
      accent: 'norm',
      muted: isUndisclosed(m.context_length),
    },
    {
      label: 'KV cache / token',
      value: formatBytes(m.kv_cache_bytes_per_token),
      sub: kvFull,
      accent: 'attention',
      muted: isUndisclosed(m.kv_cache_bytes_per_token),
    },
  ];
}

function headerBlock(spec: ArchitectureSpec): Block {
  const m = spec.metrics;
  const nameSize = fitSize(spec.model_name, CONTENT_W, 42, 800, 20);
  const summaryLines = clipLines(wrapText(spec.summary, CONTENT_W, 15), 4, CONTENT_W, 15);
  const tiles = buildTiles(spec);
  const tileGap = 12;
  const tileW = (CONTENT_W - tileGap * (tiles.length - 1)) / tiles.length;
  const tileH = 84;
  const tilesTop = 214;

  const meta =
    SOURCE_LABEL[spec.source_type] +
    ' · ' +
    GENERATOR_LABEL[spec.generator] +
    (spec.generator === 'llm' && spec.generator_model ? ' (' + spec.generator_model + ')' : '');

  return {
    height: tilesTop + tileH,
    render: (y) => {
      const parts: string[] = [];
      parts.push(text('MODELATLAS', PAD, y + 12, { size: 13, weight: 700, fill: ACCENT_HEX.attention, spacing: 3.2 }));
      const brandW = measureText('MODELATLAS', 13, 700) + 3.2 * 9;
      parts.push(line(PAD + brandW + 12, y + 2, PAD + brandW + 12, y + 14, UI.line, 1));
      parts.push(
        text('ARCHITECTURE POSTER', PAD + brandW + 24, y + 12, { size: 10.5, weight: 600, fill: UI.textFaint, spacing: 2.4 }),
      );
      parts.push(
        text(isoDate(spec.generated_at), PAD + CONTENT_W, y + 12, {
          size: 11,
          family: 'mono',
          fill: UI.textFaint,
          anchor: 'end',
        }),
      );

      parts.push(
        text(spec.model_name, PAD, y + 62, { size: nameSize, weight: 800, fill: '#fafafa', spacing: -0.6 }),
      );
      parts.push(text(meta, PAD, y + 88, { size: 12.5, fill: UI.textMuted }));

      summaryLines.forEach((lineText, index) => {
        parts.push(
          text(lineText, PAD, y + 122 + index * 23, { size: 15, fill: UI.textMuted }),
        );
      });

      tiles.forEach((tile, index) => {
        const x = PAD + index * (tileW + tileGap);
        const top = y + tilesTop;
        parts.push(rect(x, top, tileW, tileH, 9, UI.panel, UI.line));
        parts.push(
          text(tile.label.toUpperCase(), x + 13, top + 19, {
            size: 9.5,
            weight: 700,
            fill: UI.textFaint,
            spacing: 1.3,
          }),
        );
        parts.push(
          text(ellipsize(tile.value, tileW - 26, 19, 700, 'mono'), x + 13, top + 47, {
            size: 19,
            weight: 700,
            fill: ACCENT_HEX[tile.accent],
            family: 'mono',
          }),
        );
        parts.push(
          text(ellipsize(tile.sub, tileW - 26, 10.5, 400, 'mono'), x + 13, top + 67, {
            size: 10.5,
            fill: tile.muted ? UI.textFaint : UI.textMuted,
            family: 'mono',
          }),
        );
      });

      void m;
      return parts.join('');
    },
  };
}

interface Chip {
  label: string;
  accent: AccentName;
  width: number;
}

function chipWidth(label: string): number {
  return Math.ceil(measureText(label, 10.5, 700) + label.length * 1.2 + 26);
}

function layerMapBlock(spec: ArchitectureSpec): Block {
  const groups = spec.layer_groups;
  const transformerGroups = groups
    .filter((group) => isTransformerGroup(group.block_type))
    .sort((a, b) => (a.layer_indices[0] ?? 0) - (b.layer_indices[0] ?? 0));
  const layerCount = stackLayerCount(groups);
  const stripeH = 40;

  const leftChips: Chip[] = [];
  const embedding = groups.find((group) => group.block_type === 'embedding');
  if (embedding) {
    const label = 'EMBEDDING';
    leftChips.push({ label, accent: 'norm', width: chipWidth(label) });
  }
  const vision = groups.find((group) => group.block_type === 'vision_encoder');
  if (vision) {
    const label = vision.repeat > 1 ? 'VISION x' + vision.repeat : 'VISION';
    leftChips.push({ label, accent: 'vision', width: chipWidth(label) });
  }
  const rightChips: Chip[] = [];
  const head = groups.find((group) => group.block_type === 'lm_head');
  if (head) {
    const label = 'LM HEAD';
    rightChips.push({ label, accent: 'norm', width: chipWidth(label) });
  }

  const leftWidth = leftChips.reduce((sum, chip) => sum + chip.width + 8, 0);
  const rightWidth = rightChips.reduce((sum, chip) => sum + chip.width + 8, 0);
  const stripeX = PAD + leftWidth;
  const stripeW = Math.max(120, CONTENT_W - leftWidth - rightWidth - 12);

  const owners: AccentName[] = new Array(Math.max(layerCount, 0)).fill('neutral');
  for (const group of groups) {
    const accent = accentForBlock(group.block_type);
    for (const index of group.layer_indices) {
      if (index >= 0 && index < owners.length) owners[index] = accent;
    }
  }

  let gap = layerCount > 1 ? 2 : 0;
  let barW = (stripeW - gap * Math.max(layerCount - 1, 0)) / Math.max(layerCount, 1);
  if (barW < 3 && gap > 0) {
    gap = 1;
    barW = (stripeW - gap * Math.max(layerCount - 1, 0)) / Math.max(layerCount, 1);
  }
  if (barW < 1.2) {
    gap = 0;
    barW = stripeW / Math.max(layerCount, 1);
  }

  const legend = groups;
  const legendRows = Math.ceil(legend.length / 2);
  const legendRowH = 24;
  const legendTop = stripeH + 46;

  const bracketBottom = stripeH + 20;
  const height = legendTop + legendRows * legendRowH + 6;

  return {
    height,
    render: (y) => {
      const parts: string[] = [];
      parts.push(
        sectionTitle(
          PAD,
          y,
          'LAYER MAP',
          layerCount ? layerCount + ' numbered layers · ' + transformerGroups.length + ' block group(s)' : '',
        ),
      );

      const top = y + 18;

      // chips on the ends of the rail
      let chipX = PAD;
      for (const chip of leftChips) {
        parts.push(
          rect(chipX, top, chip.width - 8, stripeH, 8, alpha(ACCENT_HEX[chip.accent], 0.12), alpha(ACCENT_HEX[chip.accent], 0.42)),
        );
        parts.push(
          text(chip.label, chipX + (chip.width - 8) / 2, top + stripeH / 2 + 3.5, {
            size: 10.5,
            weight: 700,
            fill: ACCENT_HEX[chip.accent],
            spacing: 1.2,
            anchor: 'middle',
          }),
        );
        chipX += chip.width;
      }

      let rightX = PAD + CONTENT_W;
      for (const chip of rightChips) {
        rightX -= chip.width - 8;
        parts.push(
          rect(rightX, top, chip.width - 8, stripeH, 8, alpha(ACCENT_HEX[chip.accent], 0.12), alpha(ACCENT_HEX[chip.accent], 0.42)),
        );
        parts.push(
          text(chip.label, rightX + (chip.width - 8) / 2, top + stripeH / 2 + 3.5, {
            size: 10.5,
            weight: 700,
            fill: ACCENT_HEX[chip.accent],
            spacing: 1.2,
            anchor: 'middle',
          }),
        );
      }

      // one bar per transformer layer
      for (let index = 0; index < layerCount; index += 1) {
        const accent = owners[index] ?? 'neutral';
        parts.push(
          rect(stripeX + index * (barW + gap), top, barW, stripeH, Math.min(2.5, barW / 2), ACCENT_HEX[accent], undefined, 0.88),
        );
      }

      // brackets per group
      for (const group of transformerGroups) {
        if (!group.layer_indices.length) continue;
        const first = Math.min(...group.layer_indices);
        const last = Math.max(...group.layer_indices);
        const x0 = stripeX + first * (barW + gap);
        const x1 = stripeX + (last + 1) * (barW + gap) - gap;
        const accent = ACCENT_HEX[accentForBlock(group.block_type)];
        const by = top + bracketBottom;
        parts.push(
          `<path d="M ${num(x0)} ${num(by - 6)} V ${num(by)} H ${num(x1)} V ${num(by - 6)}" fill="none" stroke="${accent}" stroke-width="1.4" opacity="0.6" />`,
        );
        const tag = first === last ? String(first) : first + '-' + last;
        const tagW = measureText(tag, 10, 600, 'mono');
        if (x1 - x0 >= tagW + 8) {
          parts.push(
            text(tag, (x0 + x1) / 2, by - 4, {
              size: 10,
              weight: 600,
              fill: accent,
              family: 'mono',
              anchor: 'middle',
            }),
          );
        }
      }

      // legend: one row per group, name + layer range
      const colW = CONTENT_W / 2;
      legend.forEach((group, index) => {
        const col = index % 2;
        const row = Math.floor(index / 2);
        const x = PAD + col * colW;
        const rowY = y + legendTop + row * legendRowH;
        const accent = ACCENT_HEX[accentForBlock(group.block_type)];
        parts.push(rect(x, rowY + 4, 10, 10, 2.5, accent));
        const nameW = colW - 150;
        parts.push(
          text(ellipsize(legendLabel(group, legend), nameW, 12, 400), x + 18, rowY + 13, {
            size: 12,
            fill: UI.text,
          }),
        );
        parts.push(
          text(groupRangeLabel(group), x + colW - 16, rowY + 13, {
            size: 10.5,
            fill: UI.textFaint,
            family: 'mono',
            anchor: 'end',
          }),
        );
      });

      return parts.join('');
    },
  };
}

function paramBlock(spec: ArchitectureSpec): Block {
  const m = spec.metrics;
  const groups = spec.layer_groups;
  const maxParams = groups.reduce((max, group) => Math.max(max, group.param_count), 0);
  const barH = 44;
  const rowH = 30;
  const labelW = 250;
  const valueW = 110;
  const chartW = CONTENT_W - labelW - valueW - 24;
  const chartTop = 144;

  return {
    height: chartTop + groups.length * rowH + 8,
    render: (y) => {
      const parts: string[] = [];
      parts.push(sectionTitle(PAD, y, 'PARAMETER BREAKDOWN'));

      parts.push(
        text('ACTIVE PER TOKEN', PAD, y + 22, { size: 10, weight: 700, fill: ACCENT_HEX.moe, spacing: 1.6 }),
      );
      parts.push(
        text(
          formatParams(m.active_params) + ' of ' + formatParams(m.total_params) + ' · ' + formatPercent(m.active_params, m.total_params),
          PAD + CONTENT_W,
          y + 22,
          { size: 11.5, fill: UI.text, family: 'mono', anchor: 'end' },
        ),
      );

      const barY = y + 32;
      parts.push(rect(PAD, barY, CONTENT_W, barH, 7, '#15151a', UI.line));
      const ratio = m.total_params > 0 ? Math.min(1, m.active_params / m.total_params) : 0;
      const activeW = CONTENT_W * ratio;
      if (activeW > 1) {
        parts.push(
          rect(PAD, barY, activeW, barH, 7, ACCENT_HEX.moe, undefined, 0.92),
        );
      }

      parts.push(
        text('Active = parameters read per token', PAD, barY + barH + 20, {
          size: 11.5,
          fill: UI.textFaint,
          italic: true,
        }),
      );
      const inactive = m.total_params - m.active_params;
      if (inactive > 0) {
        parts.push(
          text(formatParams(inactive) + ' resident but not read per token', PAD + CONTENT_W, barY + barH + 20, {
            size: 11,
            fill: UI.textFaint,
            family: 'mono',
            anchor: 'end',
          }),
        );
      }

      parts.push(
        text('WHERE THE PARAMETERS LIVE', PAD, y + 124, { size: 10, weight: 700, fill: UI.textFaint, spacing: 1.6 }),
      );

      groups.forEach((group, index) => {
        const rowY = y + chartTop + index * rowH;
        const accent = ACCENT_HEX[accentForBlock(group.block_type)];
        parts.push(
          text(ellipsize(legendLabel(group, groups), labelW - 12, 11.5, 400), PAD, rowY + 15, {
            size: 11.5,
            fill: UI.textMuted,
          }),
        );
        const barX = PAD + labelW + 12;
        parts.push(rect(barX, rowY + 4, chartW, 14, 3, '#121215'));
        if (maxParams > 0 && group.param_count > 0) {
          const full = chartW * (group.param_count / maxParams);
          parts.push(rect(barX, rowY + 4, full, 14, 3, accent, undefined, 0.32));
          const activeCore = chartW * (group.active_param_count / maxParams);
          if (activeCore > 1) {
            parts.push(rect(barX, rowY + 4, activeCore, 14, 3, ACCENT_HEX.moe, undefined, 0.95));
          }
        }
        parts.push(
          text(
            group.param_count > 0 ? formatParams(group.param_count) : 'Not disclosed',
            PAD + CONTENT_W,
            rowY + 15,
            {
              size: 11.5,
              fill: group.param_count > 0 ? UI.text : UI.textFaint,
              family: 'mono',
              anchor: 'end',
            },
          ),
        );
      });

      parts.push(
        text('bar = total parameters in the group · violet = active per token', PAD, y + chartTop + groups.length * rowH + 4, {
          size: 10.5,
          fill: UI.textFaint,
        }),
      );

      return parts.join('');
    },
  };
}

interface KvRow {
  label: string;
  value: string;
  muted?: boolean;
  mono?: boolean;
  size?: number;
  maxLines?: number;
}

function renderRows(
  rows: KvRow[],
  x: number,
  y: number,
  width: number,
  labelW: number,
): { svg: string; height: number } {
  const parts: string[] = [];
  let cursor = y;
  for (const row of rows) {
    const size = row.size ?? 12;
    const lineH = Math.round(size * 1.45);
    const valueX = x + labelW + 12;
    const valueW = width - labelW - 12;
    const muted = row.muted ?? isUndisclosed(row.value);
    const lines = clipLines(
      wrapText(row.value, valueW, size, 400, row.mono ? 'mono' : 'sans'),
      row.maxLines ?? 2,
      valueW,
      size,
      400,
      row.mono ? 'mono' : 'sans',
    );
    const rowH = Math.max(19, lines.length * lineH + 3);
    parts.push(
      text(row.label.toUpperCase(), x, cursor + 12, {
        size: 9.5,
        weight: 700,
        fill: UI.textFaint,
        spacing: 1.2,
      }),
    );
    lines.forEach((lineText, index) => {
      parts.push(
        text(lineText, valueX, cursor + 12 + index * lineH, {
          size,
          fill: muted ? UI.textFaint : UI.text,
          family: row.mono ? 'mono' : 'sans',
          italic: muted,
        }),
      );
    });
    cursor += rowH;
  }
  return { svg: parts.join(''), height: cursor - y };
}

/** Rows rendered in the attention card - shared by the renderer and the height pass. */
function attentionRows(spec: ArchitectureSpec, group: LayerGroup): KvRow[] {
  const m = spec.metrics;
  const att = group.attention;
  return [
    { label: 'Type', value: textOrUndisclosed(att.type), maxLines: 2 },
    { label: 'Pattern', value: PATTERN_LABEL[att.pattern] ?? att.pattern },
    { label: 'Heads', value: numberOrUndisclosed(att.num_heads, (n) => formatExact(n)), mono: true },
    { label: 'KV heads', value: numberOrUndisclosed(att.num_kv_heads, (n) => formatExact(n)), mono: true },
    { label: 'Head dim', value: numberOrUndisclosed(att.head_dim, (n) => formatExact(n)), mono: true },
    { label: 'RoPE', value: textOrUndisclosed(att.rope_type), maxLines: 2 },
    {
      label: 'KV / token',
      value:
        (isUndisclosed(m.kv_cache_bytes_per_token) ? 'Not disclosed' : formatBytes(m.kv_cache_bytes_per_token)) +
        (m.kv_cache_dtype ? ' · ' + m.kv_cache_dtype : ''),
      mono: true,
    },
  ];
}

/** Rows rendered in the MoE / dense feed-forward card. */
function ffnRows(group: LayerGroup): KvRow[] {
  const ffn = group.ffn;
  if (ffn.type === 'moe') {
    return [
      { label: 'Type', value: 'Mixture-of-Experts', maxLines: 2 },
      { label: 'Routed experts', value: numberOrUndisclosed(ffn.num_experts, (n) => formatExact(n)), mono: true },
      { label: 'Active experts', value: numberOrUndisclosed(ffn.active_experts, (n) => formatExact(n)), mono: true },
      { label: 'Shared experts', value: numberOrUndisclosed(ffn.shared_experts, (n) => formatExact(n)), mono: true },
      { label: 'Intermediate', value: numberOrUndisclosed(ffn.intermediate_size, (n) => formatExact(n)), mono: true },
      { label: 'Activation', value: textOrUndisclosed(ffn.activation) },
    ];
  }
  return [
    { label: 'Type', value: 'Dense feed-forward', maxLines: 2 },
    { label: 'Intermediate', value: numberOrUndisclosed(ffn.intermediate_size, (n) => formatExact(n)), mono: true },
    { label: 'Activation', value: textOrUndisclosed(ffn.activation) },
    { label: 'Params / layer', value: formatParams(group.param_count / Math.max(group.repeat, 1)), mono: true },
  ];
}

function attentionCard(
  spec: ArchitectureSpec,
  group: LayerGroup,
  x: number,
  y: number,
  width: number,
  height: number,
  density: Density,
): string {
  const m = spec.metrics;
  const att = group.attention;
  const inner = width - 36;
  const labelW = 112;
  const parts: string[] = [];
  parts.push(rect(x, y, width, height, 12, UI.panel, UI.line));
  parts.push(rect(x, y, 3, height, 1.5, ACCENT_HEX.attention, undefined, 0.9));

  parts.push(text('ATTENTION', x + 18, y + 26, { size: 12.5, weight: 700, fill: ACCENT_HEX.attention, spacing: 2 }));
  parts.push(
    text(PATTERN_LABEL[att.pattern] ?? att.pattern, x + width - 18, y + 26, {
      size: 11,
      fill: UI.textFaint,
      anchor: 'end',
    }),
  );

  const rowsOut = renderRows(attentionRows(spec, group), x + 18, y + 44, inner, labelW);
  parts.push(rowsOut.svg);
  let cursor = y + 44 + rowsOut.height + 6;

  const formula = m.kv_cache_formula;
  const formulaLines = clipLines(wrapText(formula, inner - 24, 10, 400, 'mono'), 3, inner - 24, 10, 400, 'mono');
  const formulaH = formulaLines.length * 15 + 16;
  parts.push(rect(x + 18, cursor, inner, formulaH, 7, '#121215', UI.lineSoft));
  formulaLines.forEach((lineText, index) => {
    parts.push(
      text(lineText, x + 30, cursor + 16 + index * 15, { size: 10, fill: UI.textMuted, family: 'mono' }),
    );
  });
  cursor += formulaH + 12;

  parts.push(line(x + 18, cursor - 4, x + width - 18, cursor - 4, UI.lineSoft, 1));
  cursor += 8;

  const explanation = att.explanation ?? '';
  const explanationLines = clipLines(
    wrapText(explanation, inner, 11.5),
    density.attentionLines,
    inner,
    11.5,
  );
  explanationLines.forEach((lineText, index) => {
    parts.push(
      text(lineText, x + 18, cursor + 10 + index * 17, { size: 11.5, fill: UI.textMuted }),
    );
  });

  return parts.join('');
}

function moeCard(
  spec: ArchitectureSpec,
  group: LayerGroup,
  x: number,
  y: number,
  width: number,
  height: number,
  density: Density,
): string {
  const ffn = group.ffn;
  const isMoe = ffn.type === 'moe';
  const inner = width - 36;
  const labelW = 112;
  const accent: AccentName = isMoe ? 'moe' : 'dense';
  const parts: string[] = [];
  parts.push(rect(x, y, width, height, 12, UI.panel, UI.line));
  parts.push(rect(x, y, 3, height, 1.5, ACCENT_HEX[accent], undefined, 0.9));

  parts.push(
    text(isMoe ? 'MIXTURE OF EXPERTS' : 'FEED-FORWARD', x + 18, y + 26, {
      size: 12.5,
      weight: 700,
      fill: ACCENT_HEX[accent],
      spacing: 2,
    }),
  );
  parts.push(
    text(isMoe ? 'per layer' : 'dense', x + width - 18, y + 26, {
      size: 11,
      fill: UI.textFaint,
      anchor: 'end',
    }),
  );

  const rowsOut = renderRows(ffnRows(group), x + 18, y + 44, inner, labelW);
  parts.push(rowsOut.svg);
  let cursor = y + 44 + rowsOut.height + 6;

  parts.push(line(x + 18, cursor, x + width - 18, cursor, UI.lineSoft, 1));
  cursor += 12;

  const explanation = ffn.explanation ?? '';
  const explanationLines = clipLines(
    wrapText(explanation, inner, 11.5),
    density.ffnLines,
    inner,
    11.5,
  );
  explanationLines.forEach((lineText, index) => {
    parts.push(
      text(lineText, x + 18, cursor + 10 + index * 17, { size: 11.5, fill: UI.textMuted }),
    );
  });

  void spec;
  return parts.join('');
}

function calloutBlock(spec: ArchitectureSpec, density: Density): Block {
  const groups = spec.layer_groups;
  const transformerGroups = groups.filter((group) => isTransformerGroup(group.block_type));
  const attentionGroup =
    transformerGroups.slice().sort((a, b) => b.layer_indices.length - a.layer_indices.length)[0] ??
    groups[0];
  const moeGroup =
    groups.find((group) => group.ffn.type === 'moe') ?? transformerGroups[0] ?? groups[0];

  const gap = 20;
  const cardW = (CONTENT_W - gap) / 2;

  const attRows = attentionGroup ? attentionRows(spec, attentionGroup) : [];
  const attHeight = attRows.length ? renderRows(attRows, 0, 0, cardW - 36, 112).height : 0;
  const attFormulaLines = clipLines(
    wrapText(spec.metrics.kv_cache_formula, cardW - 60, 10, 400, 'mono'),
    3,
    cardW - 60,
    10,
    400,
    'mono',
  );
  const attExplanationLines = clipLines(
    wrapText(attentionGroup?.attention.explanation ?? '', cardW - 36, 11.5),
    density.attentionLines,
    cardW - 36,
    11.5,
  );
  const attCardH = 44 + attHeight + 6 + (attFormulaLines.length * 15 + 16) + 12 + 12 + attExplanationLines.length * 17 + 18;

  const ffn = moeGroup?.ffn;
  const feedRows = moeGroup ? ffnRows(moeGroup) : [];
  const ffnHeight = renderRows(feedRows, 0, 0, cardW - 36, 112).height;
  const ffnExplanationLines = clipLines(
    wrapText(ffn?.explanation ?? '', cardW - 36, 11.5),
    density.ffnLines,
    cardW - 36,
    11.5,
  );
  const ffnCardH = 44 + ffnHeight + 6 + 12 + 12 + ffnExplanationLines.length * 17 + 18;

  const cardH = Math.max(attCardH, ffnCardH);

  return {
    height: 18 + cardH,
    render: (y) => {
      const parts: string[] = [];
      parts.push(sectionTitle(PAD, y, 'MECHANICS'));
      const top = y + 18;
      parts.push(attentionCard(spec, attentionGroup, PAD, top, cardW, cardH, density));
      parts.push(moeCard(spec, moeGroup, PAD + cardW + gap, top, cardW, cardH, density));
      return parts.join('');
    },
  };
}

function trainingBlock(spec: ArchitectureSpec, density: Density): Block {
  const t = spec.training_specs;
  const labelW = 132;
  const valueW = CONTENT_W - 36 - labelW - 16;
  const entries: { label: string; value: string }[] = [
    { label: 'Optimizer', value: t.optimizer },
    { label: 'Precision', value: t.precision },
    { label: 'Schedule', value: t.schedule },
    { label: 'Post-training', value: t.post_training },
    { label: 'Notes', value: t.notes },
  ];
  const lineH = 18;
  const rowGap = 12;
  let bodyH = 0;
  const rows = entries.map((entry) => {
    const muted = isUndisclosed(entry.value);
    const lines = muted
      ? ['Not disclosed']
      : clipLines(wrapText(entry.value, valueW, 12), density.trainingLines, valueW, 12);
    const height = lines.length * lineH + rowGap;
    bodyH += height;
    return { ...entry, muted, lines, height };
  });

  const cardPad = 16;
  const height = 18 + cardPad * 2 + bodyH;

  return {
    height,
    render: (y) => {
      const parts: string[] = [];
      parts.push(sectionTitle(PAD, y, 'TRAINING SPECS', 'values as reported by the source'));
      const top = y + 18;
      parts.push(rect(PAD, top, CONTENT_W, height - 18, 12, UI.panel, UI.line));
      let cursor = top + cardPad;
      for (const row of rows) {
        parts.push(
          text(row.label.toUpperCase(), PAD + 18, cursor + 12, {
            size: 9.5,
            weight: 700,
            fill: UI.textFaint,
            spacing: 1.2,
          }),
        );
        row.lines.forEach((lineText, index) => {
          parts.push(
            text(lineText, PAD + 18 + labelW + 16, cursor + 12 + index * lineH, {
              size: 12,
              fill: row.muted ? UI.textFaint : UI.text,
              italic: row.muted,
            }),
          );
        });
        cursor += row.height;
      }
      return parts.join('');
    },
  };
}

function footerBlock(spec: ArchitectureSpec): Block {
  const source = spec.source.model_id ?? spec.source.url ?? spec.model_name;
  const sourceLabel = spec.source.model_id ? 'Model: ' + spec.source.model_id : 'Source: ' + source;
  const paramsLabel = PARAMS_SOURCE_LABEL[spec.metrics.params_source] ?? spec.metrics.params_source;
  return {
    height: 46,
    render: (y) => {
      const parts: string[] = [];
      parts.push(line(PAD, y, PAD + CONTENT_W, y, UI.line, 1));
      const brand = 'GENERATED BY MODELATLAS';
      parts.push(text(brand, PAD, y + 20, { size: 10, weight: 700, fill: UI.textFaint, spacing: 1.6 }));
      // The site, right beside the brand line: a real link in the SVG, plain text in the PNG.
      const brandWidth = measureText(brand, 10, 700) + 1.6 * (brand.length - 1);
      parts.push(
        '<a href="' + SITE_URL + '" target="_blank" rel="noreferrer">' +
          text(SITE_LABEL, PAD + brandWidth + 14, y + 20, { size: 11, fill: ACCENT_HEX.attention, family: 'mono' }) +
          '</a>',
      );
      parts.push(
        text(ellipsize(sourceLabel, CONTENT_W * 0.55, 11, 400, 'mono'), PAD + CONTENT_W, y + 20, {
          size: 11,
          fill: UI.textMuted,
          family: 'mono',
          anchor: 'end',
        }),
      );
      parts.push(
        text('Parameter counts: ' + paramsLabel, PAD, y + 38, { size: 11, fill: UI.textFaint }),
      );
      parts.push(
        text(
          formatParams(spec.metrics.total_params) +
            ' total · ' +
            formatParams(spec.metrics.active_params) +
            ' active · ' +
            isoDate(spec.generated_at),
          PAD + CONTENT_W,
          y + 38,
          { size: 11, fill: UI.textFaint, family: 'mono', anchor: 'end' },
        ),
      );
      return parts.join('');
    },
  };
}

/* ----------------------------------------------------------------- export -- */

export function buildPosterSvg(spec: ArchitectureSpec): PosterSvg {
  const footer = footerBlock(spec);
  const available = TARGET_HEIGHT - PAD * 2 - footer.height - FOOTER_GAP;
  const minContent = available - MIN_GAP * 5;

  // Pick the richest layout that still fits the target poster height.
  let blocks: Block[] = [];
  for (const candidate of DENSITIES) {
    const attempt: Block[] = [
      headerBlock(spec),
      layerMapBlock(spec),
      paramBlock(spec),
      calloutBlock(spec, candidate),
      trainingBlock(spec, candidate),
    ];
    const attemptHeight = attempt.reduce((sum, block) => sum + block.height, 0);
    blocks = attempt;
    if (attemptHeight <= minContent) break;
  }

  const contentHeight = blocks.reduce((sum, block) => sum + block.height, 0);
  const gap = Math.min(MAX_GAP, Math.max(MIN_GAP, (available - contentHeight) / blocks.length));

  const parts: string[] = [];
  let y = PAD;
  for (const block of blocks) {
    parts.push(block.render(y));
    y += block.height + gap;
  }
  const contentBottom = y - gap;
  const height = Math.max(TARGET_HEIGHT, Math.round(contentBottom + FOOTER_GAP + footer.height + PAD));
  parts.push(footer.render(height - PAD - footer.height));

  const body = [
    `<svg xmlns="http://www.w3.org/2000/svg" width="${WIDTH}" height="${num(height)}" viewBox="0 0 ${WIDTH} ${num(height)}" role="img" aria-label="${escapeXml(spec.model_name)} architecture poster">`,
    `<title>${escapeXml(spec.model_name)} - ModelAtlas architecture poster</title>`,
    `<desc>${escapeXml(spec.summary)}</desc>`,
    '<defs>',
    '<radialGradient id="atlas-glow" cx="0.18" cy="0.02" r="0.85">',
    '<stop offset="0" stop-color="#22d3ee" stop-opacity="0.10" />',
    '<stop offset="0.55" stop-color="#a78bfa" stop-opacity="0.05" />',
    '<stop offset="1" stop-color="#09090b" stop-opacity="0" />',
    '</radialGradient>',
    '</defs>',
    rect(0, 0, WIDTH, height, 0, UI.bg),
    rect(0, 0, WIDTH, 420, 0, 'url(#atlas-glow)'),
    parts.join(''),
    '</svg>',
  ].join('\n');

  const svg = '<?xml version="1.0" encoding="UTF-8"?>\n' + body;
  return { svg, width: WIDTH, height };
}

/** Removes the XML prolog so the markup can be injected into the DOM. */
export function inlinePosterMarkup(svg: string): string {
  return svg.replace(/^<\?xml[^?]*\?>\s*/, '');
}
