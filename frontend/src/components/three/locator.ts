/**
 * The block with the whole tower beside it.
 *
 * The block view shows the floor plan of one layer; this stands the tower to
 * its left, small, with the part the block belongs to picked out and a leader
 * line running from that part to the block.  Clicking another floor opens
 * that layer's block.
 *
 * The tower keeps its own dimensions (every floor is as thick as its
 * parameter count): it is only scaled down uniformly to stand next to the
 * block, which is not drawn to scale.
 */

import * as THREE from 'three';
import type { ArchitectureSpec } from '../../types';
import type { Selection } from '../contracts';
import { accentForBlock, type AccentName } from '../../lib/theme';
import type { BlockModel } from './block';
import type { LabelItem, SceneContent } from './engine';
import { accentColor } from './palette';
import { buildTower, layoutTower, towerScale } from './tower';

/** Pick data of the small tower, so that its floors are told apart from the block's parts. */
export const MINI_TAG = 'mini';

export interface LocatorOptions {
  selection: Selection | null;
  /** Tokens held in the KV cache of the small tower. */
  contextTokens: number;
  reducedMotion?: boolean;
}

export interface LocatorModel {
  content: SceneContent;
  setSelected(selection: Selection | null): void;
  setHovered(layerIndex: number | null): void;
  setContextTokens(tokens: number): void;
}

/** Tallest the tower stands beside the block, in the block's units. */
const MAX_HEIGHT = 8;
/** Widest its plates may be. */
const MAX_WIDTH = 3.2;
/** Space between the tower's floors and the block. */
const GAP = 5;
const LEADER_RADIUS = 0.025;
const PIN_RADIUS = 0.07;
const UP = new THREE.Vector3(0, 1, 0);

/** What a block maps to in the tower: a floor of the stack, or a plate or wing beside it. */
interface Part {
  /** Centre and size of its box, in the tower's own space. */
  centre: THREE.Vector3;
  size: THREE.Vector3;
  accent: AccentName;
  /** Text of the tag on the leader line; empty when the tower already names the part. */
  tag: string;
  /** True when the tower outlines the part itself (its floors). */
  outlined: boolean;
}

export function buildLocator(spec: ArchitectureSpec, block: BlockModel, options: LocatorOptions): LocatorModel {
  const layout = layoutTower(spec, towerScale([spec]));
  // Mirrored: the KV column and any vision wing stand on the side away from
  // the block, and the layer numbers face it.
  const tower = buildTower(layout, {
    name: spec.model_name,
    selection: options.selection,
    contextTokens: options.contextTokens,
    mirror: true,
    compact: true,
    labelTicks: 8,
    reach: false,
    tag: MINI_TAG,
    reducedMotion: options.reducedMotion,
  });

  const bounds = new THREE.Box3().setFromObject(block.content.root);
  const centre = bounds.getCenter(new THREE.Vector3());
  const half = layout.embed.side / 2;
  const scale = Math.min(MAX_HEIGHT / Math.max(layout.height, 1e-6), MAX_WIDTH / layout.embed.side);

  // The tower's own space has its origin at the centre of its base; the
  // holder moves and scales it as a whole.  The block is a floor plan whose
  // floor is y = 0, and the tower is centred on that plane: half of it
  // stands above the plane and half below.
  const origin = new THREE.Vector3(bounds.min.x - GAP - half * scale, (-layout.height * scale) / 2, centre.z);
  const holder = new THREE.Group();
  holder.position.copy(origin);
  holder.scale.setScalar(scale);
  holder.add(tower.content.root);
  // Labels are anchored in world space: their anchors travel with the tower.
  for (const label of tower.content.labels ?? []) label.position.multiplyScalar(scale).add(origin);

  // Outline of a plate or a wing: the tower only outlines its floors.
  const outline = new THREE.LineSegments(
    new THREE.EdgesGeometry(new THREE.BoxGeometry(1, 1, 1)),
    new THREE.LineBasicMaterial({ color: 0xfafafa }),
  );
  outline.visible = false;
  holder.add(outline);

  // --- leader: from the right edge of the part to the block ---------------
  const to = new THREE.Vector3(bounds.min.x, 0.04, centre.z);
  // A leader is always drawn on top: it must stay readable when the visitor
  // orbits the tower in front of the block.
  const leader = new THREE.Mesh(
    new THREE.CylinderGeometry(1, 1, 1, 8, 1, true),
    new THREE.MeshBasicMaterial({ color: 0xffffff, depthTest: false, depthWrite: false }),
  );
  leader.renderOrder = 1;
  leader.visible = false;
  leader.scale.setScalar(0);
  const pin = new THREE.Mesh(
    new THREE.SphereGeometry(PIN_RADIUS, 16, 12),
    new THREE.MeshBasicMaterial({ color: 0xfafafa, depthTest: false, depthWrite: false }),
  );
  pin.renderOrder = 1;
  pin.visible = false;
  // Empty text hides the label, so a block that maps to nothing shows no tag.
  const tag: LabelItem = { text: '', position: new THREE.Vector3(), className: 'empty:hidden' };

  const partOf = (next: Selection | null): Part | null => {
    const group = next ? spec.layer_groups.find((item) => item.id === next.groupId) : undefined;
    if (!next || !group) return null;
    const accent = accentForBlock(group.block_type);
    if (next.layerIndex !== null) {
      const floor = layout.floors.find((item) => item.groupId === next.groupId && item.layerIndex === next.layerIndex);
      return floor
        ? {
            centre: new THREE.Vector3(0, floor.y, 0),
            size: new THREE.Vector3(layout.footprint, floor.thickness, layout.footprint),
            accent: floor.accent,
            tag: 'layer ' + floor.layerIndex,
            outlined: true,
          }
        : null;
    }
    if (group.block_type === 'embedding' || group.block_type === 'lm_head') {
      const plate = group.block_type === 'embedding' ? layout.embed : layout.head;
      return {
        centre: new THREE.Vector3(0, plate.y, 0),
        size: new THREE.Vector3(plate.side, plate.thickness, plate.side),
        accent,
        tag: '',
        outlined: false,
      };
    }
    if (group.block_type === 'vision_encoder' && layout.vision) {
      const wing = layout.vision;
      const top = wing.y0 + wing.floors * (wing.thickness + wing.gap) - wing.gap;
      return {
        centre: new THREE.Vector3(-wing.x, (wing.y0 + top) / 2, 0),
        size: new THREE.Vector3(wing.side, top - wing.y0, wing.side),
        accent,
        tag: '',
        outlined: false,
      };
    }
    return null;
  };

  const setSelected = (next: Selection | null): void => {
    tower.setSelected(next);
    const part = partOf(next);
    leader.visible = part !== null;
    pin.visible = part !== null;
    outline.visible = part !== null && !part.outlined;
    if (!part) {
      tag.text = '';
      return;
    }
    if (outline.visible) {
      outline.position.copy(part.centre);
      outline.scale.set(part.size.x * 1.03, part.size.y * 1.08, part.size.z * 1.03);
    }
    const from = new THREE.Vector3(part.centre.x + part.size.x / 2, part.centre.y, 0).multiplyScalar(scale).add(origin);
    const delta = to.clone().sub(from);
    leader.position.copy(from).addScaledVector(delta, 0.5);
    leader.scale.set(LEADER_RADIUS, delta.length(), LEADER_RADIUS);
    leader.quaternion.setFromUnitVectors(UP, delta.normalize());
    const accent = accentColor(part.accent);
    (leader.material as THREE.MeshBasicMaterial).color.copy(accent);
    pin.position.copy(from);
    tag.text = part.tag;
    tag.color = '#' + accent.getHexString();
    tag.position.copy(leader.position);
    tag.position.y += 0.32;
  };

  const root = new THREE.Group();
  root.add(block.content.root, holder, leader, pin);
  const model: LocatorModel = {
    content: {
      root,
      labels: [...(block.content.labels ?? []), ...(tower.content.labels ?? []), tag],
      tick: (time, dt) => {
        block.content.tick?.(time, dt);
        tower.content.tick?.(time, dt);
      },
      pickables: [...(block.content.pickables ?? []), ...(tower.content.pickables ?? [])],
      view: block.content.view,
      // The ground stays on the block's floor, not under the tower's lower half.
      ground: -0.01,
    },
    setSelected,
    setHovered: (layerIndex) => tower.setHovered(layerIndex),
    setContextTokens: (tokens) => tower.setContextTokens(tokens),
  };
  model.setSelected(options.selection);
  return model;
}
