import { createContext, useContext } from 'react';
import type { Selection } from '../contracts';
import type { TipData } from './types';

export type MindmapActions = {
  onHover: (tip: TipData, rect: DOMRect) => void;
  onHoverOut: () => void;
  onSelect: (selection: Selection) => void;
  onInspect: (selection: Selection) => void;
  onToggleGroup: (groupId: string) => void;
};

export const MindmapActionsContext = createContext<MindmapActions | null>(null);

export function useMindmapActions(): MindmapActions {
  const actions = useContext(MindmapActionsContext);
  if (!actions) throw new Error('useMindmapActions must be used within MindmapActionsContext');
  return actions;
}
