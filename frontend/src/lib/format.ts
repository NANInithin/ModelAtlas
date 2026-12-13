/** Number and shape formatting shared by every view. */

function trim(value: number, digits: number): string {
  const text = value.toFixed(digits);
  return text.includes('.') ? text.replace(/0+$/, '').replace(/\.$/, '') : text;
}

/** 30532123648 -> "30.53B", 66000000000 -> "66B". */
export function formatParams(n: number): string {
  if (!Number.isFinite(n) || n <= 0) return '0';
  if (n >= 1e12) return trim(n / 1e12, 2) + 'T';
  if (n >= 1e9) return trim(n / 1e9, 2) + 'B';
  if (n >= 1e6) return trim(n / 1e6, 1) + 'M';
  if (n >= 1e3) return trim(n / 1e3, 1) + 'K';
  return String(Math.round(n));
}

/** 30532123624 -> "30,532,122,624". */
export function formatExact(n: number): string {
  return Math.round(n).toLocaleString('en-US');
}

/** 98304 -> "96.0 KiB", 4294967296 -> "4.00 GiB". */
export function formatBytes(n: number): string {
  if (!Number.isFinite(n) || n <= 0) return '0 B';
  const units = ['B', 'KiB', 'MiB', 'GiB', 'TiB'];
  let value = n;
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit += 1;
  }
  return (unit === 0 ? String(Math.round(value)) : value.toFixed(value >= 100 ? 0 : value >= 10 ? 1 : 2)) + ' ' + units[unit];
}

/** [0,1,2,5,6] -> "0-2, 5-6". Empty list -> "". */
export function formatLayerRanges(indices: number[]): string {
  const idx = Array.from(new Set(indices)).sort((a, b) => a - b);
  if (idx.length === 0) return '';
  const parts: string[] = [];
  let start = idx[0];
  let prev = idx[0];
  for (let i = 1; i <= idx.length; i += 1) {
    const cur = idx[i];
    if (cur === prev + 1) {
      prev = cur;
      continue;
    }
    parts.push(prev > start ? start + '-' + prev : String(start));
    start = cur;
    prev = cur;
  }
  return parts.join(', ');
}

/** 40960 -> "40,960"; 1000000 -> "1M". */
export function formatContext(n: number): string {
  if (!n) return 'n/a';
  if (n >= 1e6 && n % 1e6 === 0) return trim(n / 1e6, 1) + 'M';
  if (n >= 1e3 && n % 1e3 === 0) return trim(n / 1e3, 0) + 'K';
  return n.toLocaleString('en-US');
}

export function formatPercent(part: number, total: number, digits = 1): string {
  if (!total) return '0%';
  const p = (100 * part) / total;
  return (p > 0 && p < 0.1 ? '<0.1' : p.toFixed(digits)) + '%';
}

/** "Not disclosed" and friends are rendered in a muted style by callers. */
export function isUndisclosed(value: string | number | null | undefined): boolean {
  if (value === null || value === undefined) return true;
  if (typeof value === 'number') return value === 0;
  const v = value.trim().toLowerCase();
  return v === '' || v === 'not disclosed' || v === 'unknown' || v === 'n/a' || v === 'none';
}

/** True for groups that belong to the numbered transformer stack. */
export function isTransformerGroup(blockType: string): boolean {
  return blockType === 'dense_transformer' || blockType === 'moe_transformer' || blockType === 'sparse_attention';
}

/** Total number of transformer layers in the numbered stack. */
export function stackLayerCount(groups: { layer_indices: number[] }[]): number {
  return groups.reduce((max, g) => (g.layer_indices.length ? Math.max(max, Math.max(...g.layer_indices) + 1) : max), 0);
}

/** The group that owns a given layer number. */
export function groupForLayer<T extends { layer_indices: number[] }>(groups: T[], layer: number): T | undefined {
  return groups.find((g) => g.layer_indices.includes(layer));
}
