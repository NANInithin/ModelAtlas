import type { ArchitectureSpec } from '../types';
import type { PresetEntry, RegistryEntry } from '../lib/api';

/** What the user is currently looking at: a group and, optionally, one layer of it. */
export interface Selection {
  groupId: string;
  /** null for groups that are not part of the numbered stack (embedding, vision, lm_head). */
  layerIndex: number | null;
}

/** Mode 1 - React Flow macro mindmap. */
export interface MacroMindmapProps {
  spec: ArchitectureSpec;
  selection: Selection | null;
  /** Node clicked: highlight it and open the detail drawer. */
  onSelect: (selection: Selection) => void;
  /** "Inspect forward pass" requested: App switches to Mode 2 for this selection. */
  onInspect: (selection: Selection) => void;
  /** True while the view is shown full screen: the atlas is fitted to the new size. */
  fullscreen?: boolean;
  /** Show the view full screen: the button in its top-right corner. */
  onFullscreen?: () => void;
}

/** Mode 2 - animated forward-pass inspector. */
export interface LayerInspectorProps {
  spec: ArchitectureSpec;
  selection: Selection | null;
  /** The user picked another group / layer inside the inspector. */
  onChangeSelection: (selection: Selection) => void;
  /** Open the detail drawer for the current selection. */
  onOpenDetails: (selection: Selection) => void;
  /** True while the view is shown full screen. */
  fullscreen?: boolean;
  /** Show the view full screen: the button in its top-right corner. */
  onFullscreen?: () => void;
}

/** Side panel with math, activation curve and tensor shapes. */
export interface LayerDetailDrawerProps {
  spec: ArchitectureSpec;
  selection: Selection | null;
  open: boolean;
  onClose: () => void;
  onInspect: (selection: Selection) => void;
  onSelect: (selection: Selection) => void;
}

/** Mode 3 - dark-mode infographic poster with PNG / SVG export. */
export interface InfographicPosterProps {
  spec: ArchitectureSpec;
  /** True while the view is shown full screen. */
  fullscreen?: boolean;
  /** Show the view full screen: the button in its top-right corner. */
  onFullscreen?: () => void;
}

/** Mode 4 - the architecture in 3D: tower, block interior, dot product. */
export interface SceneViewProps {
  spec: ArchitectureSpec;
  selection: Selection | null;
  /** The user picked another group / layer inside the 3D view. */
  onChangeSelection: (selection: Selection) => void;
  /** Open the detail drawer for the current selection. */
  onOpenDetails: (selection: Selection) => void;
  /** "Forward pass" requested: App switches to Mode 2 for this selection. */
  onInspect: (selection: Selection) => void;
  presets: PresetEntry[];
  activePreset: string | null;
  /** The signed-in account's saved models: they can be compared with as well. */
  registry: RegistryEntry[];
  /** True while the view is shown full screen. */
  fullscreen?: boolean;
  /** Show the view full screen: the button in its top-right corner. */
  onFullscreen?: () => void;
}
