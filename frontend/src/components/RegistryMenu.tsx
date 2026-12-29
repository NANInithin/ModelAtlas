import { useEffect, useId, useRef, useState, type KeyboardEvent } from 'react';
import { BookmarkCheck, BookmarkPlus, ChevronDown, Loader2, Trash2 } from 'lucide-react';
import type { PresetEntry, RegistryEntry } from '../lib/api';
import { formatParams } from '../lib/format';

export interface RegistryMenuProps {
  presets: PresetEntry[];
  /** Id of the preset on screen, when one is. */
  activePreset: string | null;
  /** The signed-in account's saved models. */
  registry: RegistryEntry[];
  /** Id of the registry entry on screen, when one is. */
  activeEntry: string | null;
  signedIn: boolean;
  /** True when the model on screen is already in the account's registry. */
  saved: boolean;
  /** True while a model is being saved, loaded or removed. */
  busy: boolean;
  onChoosePreset: (id: string) => void;
  onChooseEntry: (id: string) => void;
  onSave: () => void;
  onDelete: (id: string) => void;
}

const ITEM = 'block w-full px-3 py-2 text-left transition';
const ACTIVE = 'bg-cyan-400/10 text-cyan-200';
const IDLE = 'text-zinc-300 hover:bg-zinc-800/70';

/** "29 Dec 2026" in the visitor's locale. */
function savedOn(entry: RegistryEntry): string {
  const date = new Date(entry.saved_at);
  return Number.isNaN(date.getTime())
    ? ''
    : date.toLocaleDateString(undefined, { day: 'numeric', month: 'short', year: 'numeric' });
}

/**
 * The model registry in the top bar: the account's own saved models, with
 * the bundled presets as one section of the same list.
 */
export function RegistryMenu({
  presets,
  activePreset,
  registry,
  activeEntry,
  signedIn,
  saved,
  busy,
  onChoosePreset,
  onChooseEntry,
  onSave,
  onDelete,
}: RegistryMenuProps) {
  const menuId = useId();
  const rootRef = useRef<HTMLDivElement>(null);
  const buttonRef = useRef<HTMLButtonElement>(null);
  const [open, setOpen] = useState(false);

  useEffect(() => {
    if (!open) return;
    const onPointerDown = (event: PointerEvent) => {
      if (!rootRef.current?.contains(event.target as Node)) setOpen(false);
    };
    document.addEventListener('pointerdown', onPointerDown);
    return () => document.removeEventListener('pointerdown', onPointerDown);
  }, [open]);

  useEffect(() => {
    if (!open) return;
    // Runs on open only, so moving through the list never steals focus.
    const items = menuItems(rootRef.current);
    const current = items.find((item) => item.dataset.current === 'true');
    (current ?? items[0])?.focus();
  }, [open]);

  const close = (returnFocus: boolean) => {
    setOpen(false);
    if (returnFocus) buttonRef.current?.focus();
  };

  const handleKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (event.key === 'Escape') {
      event.stopPropagation();
      close(true);
      return;
    }
    if (!open) return;
    const items = menuItems(rootRef.current);
    if (!items.length) return;
    const index = items.indexOf(document.activeElement as HTMLButtonElement);
    if (event.key === 'ArrowDown') {
      event.preventDefault();
      items[index < 0 ? 0 : (index + 1) % items.length]?.focus();
    } else if (event.key === 'ArrowUp') {
      event.preventDefault();
      items[index <= 0 ? items.length - 1 : index - 1]?.focus();
    } else if (event.key === 'Home') {
      event.preventDefault();
      items[0]?.focus();
    } else if (event.key === 'End') {
      event.preventDefault();
      items[items.length - 1]?.focus();
    }
  };

  const current =
    registry.find((entry) => entry.id === activeEntry)?.model_name ?? activePreset ?? 'none';

  return (
    <div ref={rootRef} className="relative shrink-0" onKeyDown={handleKeyDown}>
      <button
        ref={buttonRef}
        type="button"
        onClick={() => setOpen((value) => !value)}
        aria-haspopup="menu"
        aria-expanded={open}
        aria-controls={menuId}
        title="Your saved models and the bundled presets"
        className="inline-flex h-9 items-center gap-1.5 rounded-lg border border-atlas-line bg-atlas-bg px-2.5 text-xs font-medium text-zinc-300 hover:border-zinc-600 focus-visible:outline-2 focus-visible:outline-cyan-400"
      >
        <span className="text-zinc-500">Registry</span>
        <span className="max-w-[10rem] truncate text-zinc-200">{current}</span>
        <ChevronDown className={'h-3.5 w-3.5 text-zinc-500 transition ' + (open ? 'rotate-180' : '')} />
      </button>
      {open ? (
        <div
          id={menuId}
          role="menu"
          aria-label="Registry"
          className="absolute right-0 top-full z-50 mt-1 max-h-[70vh] w-80 overflow-y-auto rounded-lg border border-atlas-line bg-atlas-panel shadow-xl"
        >
          {signedIn ? (
            <button
              type="button"
              role="menuitem"
              disabled={busy}
              onClick={() => {
                onSave();
                close(true);
              }}
              className="flex w-full items-center gap-2 border-b border-atlas-line px-3 py-2 text-left text-xs font-medium text-cyan-200 transition hover:bg-cyan-400/10 disabled:text-zinc-500 disabled:hover:bg-transparent"
            >
              {busy ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : saved ? (
                <BookmarkCheck className="h-3.5 w-3.5" />
              ) : (
                <BookmarkPlus className="h-3.5 w-3.5" />
              )}
              {saved ? 'Update the saved copy' : 'Save the current model'}
            </button>
          ) : (
            <div className="border-b border-atlas-line px-3 py-2 text-[11px] leading-relaxed text-zinc-500">
              <a href="/sign-in" className="text-cyan-300/80 hover:text-cyan-200">
                Sign in
              </a>{' '}
              to save models to your own registry and reuse them.
            </div>
          )}

          <div role="presentation" className="px-3 pb-1 pt-2 text-[10px] font-semibold uppercase tracking-[0.14em] text-zinc-500">
            My models{registry.length ? ' · ' + registry.length : ''}
          </div>
          {registry.length ? (
            registry.map((entry) => (
              <div key={entry.id} className="flex items-stretch">
                <button
                  type="button"
                  role="menuitem"
                  data-current={entry.id === activeEntry ? 'true' : undefined}
                  onClick={() => {
                    onChooseEntry(entry.id);
                    close(true);
                  }}
                  className={'min-w-0 flex-1 ' + ITEM + ' ' + (entry.id === activeEntry ? ACTIVE : IDLE)}
                >
                  <div className="truncate text-xs font-medium">{entry.model_name}</div>
                  <div className="truncate text-[11px] text-zinc-500">
                    {formatParams(entry.total_params) + ' params · ' + entry.num_layers + ' layers'}
                    {savedOn(entry) ? ' · ' + savedOn(entry) : ''}
                  </div>
                </button>
                <button
                  type="button"
                  role="menuitem"
                  aria-label={'Remove ' + entry.model_name + ' from your registry'}
                  title="Remove from your registry"
                  disabled={busy}
                  onClick={() => onDelete(entry.id)}
                  className="shrink-0 px-2.5 text-zinc-600 transition hover:text-rose-300 disabled:opacity-40"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              </div>
            ))
          ) : (
            <div role="presentation" className="px-3 pb-2 text-[11px] text-zinc-600">
              {signedIn ? 'Nothing saved yet.' : 'No account signed in.'}
            </div>
          )}

          <div role="presentation" className="border-t border-atlas-line px-3 pb-1 pt-2 text-[10px] font-semibold uppercase tracking-[0.14em] text-zinc-500">
            Presets
          </div>
          {presets.map((preset) => (
            <button
              key={preset.id}
              type="button"
              role="menuitem"
              data-current={preset.id === activePreset ? 'true' : undefined}
              onClick={() => {
                onChoosePreset(preset.id);
                close(true);
              }}
              className={ITEM + ' ' + (preset.id === activePreset ? ACTIVE : IDLE)}
            >
              <div className="truncate text-xs font-medium">{preset.id}</div>
              <div className="truncate text-[11px] text-zinc-500">{preset.description}</div>
            </button>
          ))}
        </div>
      ) : null}
    </div>
  );
}

/** Every enabled menu item of the open panel, in the order they are listed. */
function menuItems(root: HTMLElement | null): HTMLButtonElement[] {
  return Array.from(root?.querySelectorAll<HTMLButtonElement>('[role="menuitem"]:not(:disabled)') ?? []);
}
