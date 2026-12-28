import { useEffect, useId, useRef, useState, type KeyboardEvent } from 'react';
import { ChevronDown } from 'lucide-react';
import type { PresetEntry } from '../lib/api';

export interface PresetMenuProps {
  presets: PresetEntry[];
  activePreset: string | null;
  onChoose: (id: string) => void;
}

/** Preset picker for the top bar: one button, the choices in a dropdown. */
export function PresetMenu({ presets, activePreset, onChoose }: PresetMenuProps) {
  const menuId = useId();
  const rootRef = useRef<HTMLDivElement>(null);
  const buttonRef = useRef<HTMLButtonElement>(null);
  const optionRefs = useRef<Array<HTMLButtonElement | null>>([]);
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
    const index = presets.findIndex((preset) => preset.id === activePreset);
    optionRefs.current[index < 0 ? 0 : index]?.focus();
    // Runs on open only, so moving through the list never steals focus.
  }, [open]);

  const close = (returnFocus: boolean) => {
    setOpen(false);
    if (returnFocus) buttonRef.current?.focus();
  };

  const focusOption = (index: number) => {
    const count = presets.length;
    optionRefs.current[((index % count) + count) % count]?.focus();
  };

  const handleKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (event.key === 'Escape') {
      event.stopPropagation();
      close(true);
      return;
    }
    if (!open) return;
    const index = optionRefs.current.findIndex((option) => option === document.activeElement);
    if (event.key === 'ArrowDown') {
      event.preventDefault();
      focusOption(index + 1);
    } else if (event.key === 'ArrowUp') {
      event.preventDefault();
      focusOption(index <= 0 ? presets.length - 1 : index - 1);
    } else if (event.key === 'Home') {
      event.preventDefault();
      focusOption(0);
    } else if (event.key === 'End') {
      event.preventDefault();
      focusOption(presets.length - 1);
    }
  };

  if (presets.length === 0) return null;

  return (
    <div ref={rootRef} className="relative shrink-0" onKeyDown={handleKeyDown}>
      <button
        ref={buttonRef}
        type="button"
        onClick={() => setOpen((value) => !value)}
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-controls={menuId}
        title="Pre-cached model specs"
        className="inline-flex h-9 items-center gap-1.5 rounded-lg border border-atlas-line bg-atlas-bg px-2.5 text-xs font-medium text-zinc-300 hover:border-zinc-600 focus-visible:outline-2 focus-visible:outline-cyan-400"
      >
        <span className="text-zinc-500">Presets</span>
        <span className="max-w-[10rem] truncate text-zinc-200">{activePreset ?? 'none'}</span>
        <ChevronDown className={'h-3.5 w-3.5 text-zinc-500 transition ' + (open ? 'rotate-180' : '')} />
      </button>
      {open ? (
        <div
          id={menuId}
          role="listbox"
          aria-label="Presets"
          className="absolute right-0 top-full z-50 mt-1 w-64 overflow-hidden rounded-lg border border-atlas-line bg-atlas-panel shadow-xl"
        >
          {presets.map((preset, index) => (
            <button
              key={preset.id}
              ref={(node) => {
                optionRefs.current[index] = node;
              }}
              type="button"
              role="option"
              aria-selected={preset.id === activePreset}
              onClick={() => {
                onChoose(preset.id);
                close(true);
              }}
              className={
                'block w-full px-3 py-2 text-left transition ' +
                (preset.id === activePreset
                  ? 'bg-cyan-400/10 text-cyan-200'
                  : 'text-zinc-300 hover:bg-zinc-800/70')
              }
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
