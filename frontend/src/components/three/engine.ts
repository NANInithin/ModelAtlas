/**
 * Small imperative three.js engine behind the 3D mode.
 *
 * React owns the HUD and the selection; this owns the renderer, the camera,
 * picking, the HTML label overlay and the render loop.  Scene builders hand
 * it a SceneContent (root object, labels, optional per-frame tick) and it
 * takes care of fitting the camera, projecting labels and disposing GPU
 * resources when the content is replaced.
 */

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

/** A raycast hit on a pickable object. */
export interface Pick {
  object: THREE.Object3D;
  /** Instance index when the hit object is an InstancedMesh with its own pick data. */
  instanceId: number | null;
  point: THREE.Vector3;
  /** userData.pick of the hit object (or of its nearest ancestor that has one). */
  data: unknown;
  /** Where the pointer was, in client coordinates. */
  clientX: number;
  clientY: number;
}

/** A text label anchored to a world position and drawn as HTML over the canvas. */
export interface LabelItem {
  text: string;
  position: THREE.Vector3;
  /** Extra classes for the label element. */
  className?: string;
  /** CSS colour of the text (defaults to muted zinc). */
  color?: string;
  /** 'center' (default) centres the text on the anchor, 'left' starts at it, 'right' ends at it. */
  align?: 'center' | 'left' | 'right';
}

/** A label's element, its anchor and the vertical offset the layout gave it. */
interface LabelEntry {
  el: HTMLDivElement;
  item: LabelItem;
  dy: number;
}

/** A label measured for the layout: its box at the anchor, in CSS pixels. */
interface LabelBox {
  entry: LabelEntry;
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

export type Tick = (time: number, dt: number) => void;

/** Screen space (CSS pixels) the framed scene should stay clear of. */
export interface Insets {
  top?: number;
  right?: number;
  bottom?: number;
  left?: number;
}

/** Everything a scene builder hands to the engine. */
export interface SceneContent {
  root: THREE.Object3D;
  labels?: LabelItem[];
  tick?: Tick;
  /** Objects that can be picked; anything carrying userData.pick. */
  pickables?: THREE.Object3D[];
  /** World-space bounds used to frame the camera (computed from the root when absent). */
  bounds?: THREE.Box3;
  /** World-space height the ground grid is drawn at (the bottom of the bounds when absent). */
  ground?: number;
  /** Direction the camera looks from when framing (defaults to a three-quarter view). */
  view?: THREE.Vector3;
}

const LABEL_CLASS =
  'rounded bg-zinc-950/80 px-1.5 py-0.5 font-mono text-[10px] leading-none ring-1 ring-inset ring-zinc-800';

const DEFAULT_VIEW = new THREE.Vector3(0.85, 0.5, 1.25).normalize();

/** Milliseconds the view must stand still before the labels are laid out again. */
const REST_MS = 150;

/** Free the GPU resources of an object and everything under it. */
export function disposeObject(root: THREE.Object3D): void {
  root.traverse((object) => {
    const mesh = object as THREE.Mesh;
    if (mesh.geometry) mesh.geometry.dispose();
    if ((object as THREE.InstancedMesh).isInstancedMesh) (object as THREE.InstancedMesh).dispose();
    const material = mesh.material as THREE.Material | THREE.Material[] | undefined;
    if (!material) return;
    for (const one of Array.isArray(material) ? material : [material]) {
      const map = (one as THREE.MeshBasicMaterial).map;
      if (map) map.dispose();
      one.dispose();
    }
  });
}

export class SceneEngine {
  readonly scene = new THREE.Scene();
  readonly camera = new THREE.PerspectiveCamera(36, 1, 0.1, 6000);
  readonly controls: OrbitControls;
  readonly canvas: HTMLCanvasElement;
  /** True when the visitor asked for reduced motion: time stands still. */
  readonly reducedMotion: boolean;

  onPick: ((pick: Pick | null) => void) | null = null;
  onHover: ((pick: Pick | null) => void) | null = null;
  /** Called after every rendered frame; a recording composes its next frame there. */
  onFrame: (() => void) | null = null;

  private readonly renderer: THREE.WebGLRenderer;
  private readonly host: HTMLElement;
  private readonly labelHost: HTMLDivElement;
  private readonly grid: THREE.GridHelper;
  private readonly observer: ResizeObserver;
  private readonly raycaster = new THREE.Raycaster();
  private readonly pointer = new THREE.Vector2();

  private content: SceneContent | null = null;
  private pickables: THREE.Object3D[] = [];
  private labelEls: LabelEntry[] = [];
  private width = 1;
  private height = 1;
  private raf = 0;
  private last = 0;
  private time = 0;
  private disposed = false;
  private insets: Insets = {};
  private tween: {
    from: THREE.Vector3;
    to: THREE.Vector3;
    fromTarget: THREE.Vector3;
    toTarget: THREE.Vector3;
    start: number;
    ms: number;
  } | null = null;
  private downAt: { x: number; y: number } | null = null;
  /** True once the visitor has orbited or zoomed away from the framed view. */
  private userMoved = false;
  /** True when the labels need laying out again: the view moved or a label's text changed. */
  private labelsDirty = false;
  /** Camera position and target of the previous frame, and when the view last moved. */
  private readonly lastPosition = new THREE.Vector3();
  private readonly lastTarget = new THREE.Vector3();
  private movedAt = 0;
  private hoverAt: { x: number; y: number } | null = null;
  /** True while a recording runs: the reduced-motion preference is overruled. */
  private forcedMotion = false;

  constructor(host: HTMLElement) {
    this.host = host;
    this.reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setClearColor(0x09090b, 1);
    const canvas = this.renderer.domElement;
    canvas.className = 'block h-full w-full touch-none outline-none';
    canvas.setAttribute('role', 'img');
    host.appendChild(canvas);
    this.canvas = canvas;

    this.labelHost = document.createElement('div');
    this.labelHost.className = 'pointer-events-none absolute inset-0 overflow-hidden';
    host.appendChild(this.labelHost);

    this.scene.add(new THREE.AmbientLight(0xffffff, 1.1));
    const key = new THREE.DirectionalLight(0xffffff, 1.6);
    key.position.set(6, 14, 9);
    this.scene.add(key);
    const fill = new THREE.DirectionalLight(0x9bb8ff, 0.6);
    fill.position.set(-9, 5, -7);
    this.scene.add(fill);

    this.grid = new THREE.GridHelper(1, 40, 0x3f3f46, 0x1c1c20);
    this.grid.visible = false;
    this.scene.add(this.grid);

    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.09;
    this.controls.maxPolarAngle = Math.PI * 0.92;
    this.controls.addEventListener('start', () => {
      this.tween = null;
      this.userMoved = true;
    });

    canvas.addEventListener('pointerdown', this.onPointerDown);
    canvas.addEventListener('pointermove', this.onPointerMove);
    canvas.addEventListener('pointerup', this.onPointerUp);
    canvas.addEventListener('pointerleave', this.onPointerLeave);

    this.observer = new ResizeObserver(() => this.resize());
    this.observer.observe(host);
    this.resize();
    this.raf = requestAnimationFrame(this.loop);
  }

  /** Replace the scene content.  The camera is re-framed unless fit is false. */
  setContent(content: SceneContent | null, options: { fit?: boolean; insets?: Insets } = {}): void {
    if (this.content) {
      this.scene.remove(this.content.root);
      disposeObject(this.content.root);
    }
    for (const { el } of this.labelEls) el.remove();
    this.labelEls = [];
    this.content = content;
    this.pickables = content?.pickables ?? [];
    this.insets = options.insets ?? {};
    this.hoverAt = null;
    if (!content) {
      this.grid.visible = false;
      return;
    }
    this.scene.add(content.root);
    for (const item of content.labels ?? []) {
      const el = document.createElement('div');
      el.className = 'absolute left-0 top-0 whitespace-nowrap ' + LABEL_CLASS + ' ' + (item.className ?? '');
      el.textContent = item.text;
      el.style.color = item.color ?? '#a1a1aa';
      this.labelHost.appendChild(el);
      this.labelEls.push({ el, item, dy: 0 });
    }
    const bounds = content.bounds ?? new THREE.Box3().setFromObject(content.root);
    if (!bounds.isEmpty()) {
      const size = bounds.getSize(new THREE.Vector3());
      const centre = bounds.getCenter(new THREE.Vector3());
      const span = Math.max(size.x, size.z) * 2.4;
      this.grid.position.set(centre.x, content.ground ?? bounds.min.y - 0.01, centre.z);
      this.grid.scale.set(span, 1, span);
      this.grid.visible = true;
      if (options.fit !== false) this.frame(bounds);
    }
  }

  /**
   * Move the camera so that the scene fills the view.
   *
   * The fit is made on the corners of every object's own bounding box, not on
   * the scene's bounding box: a wide, flat scene with one tall thing in it
   * would otherwise be framed around empty corners.  Labels count as part of
   * the scene: their boxes are kept in view, not just their anchors.  Each
   * pass recentres the target on what is actually on screen and then moves
   * closer or further.
   */
  frame(bounds: THREE.Box3, immediate = false): void {
    const centre = bounds.getCenter(new THREE.Vector3());
    const sphere = bounds.getBoundingSphere(new THREE.Sphere());
    const radius = Math.max(sphere.radius, 0.001);
    const view = (this.content?.view ?? DEFAULT_VIEW).clone().normalize();
    const fov = THREE.MathUtils.degToRad(this.camera.fov);
    const aspect = Math.max(this.camera.aspect, 0.4);
    const tanV = Math.tan(fov / 2);
    const tanH = tanV * aspect;

    // The part of the screen the scene may use, in normalised coordinates.
    const xMin = -1 + (2 * (this.insets.left ?? 0)) / this.width;
    const xMax = 1 - (2 * (this.insets.right ?? 0)) / this.width;
    const yMin = -1 + (2 * (this.insets.bottom ?? 0)) / this.height;
    const yMax = 1 - (2 * (this.insets.top ?? 0)) / this.height;
    const halfW = Math.max(0.05, (xMax - xMin) / 2) * 0.95;
    const halfH = Math.max(0.05, (yMax - yMin) / 2) * 0.95;
    const centreX = (xMax + xMin) / 2;
    const centreY = (yMax + yMin) / 2;

    const points = this.contentPoints();
    if (points.length < 8) points.push(centre, bounds.min.clone(), bounds.max.clone());
    const labels = this.labelBoxes();
    const target = centre.clone();
    let distance = (radius / Math.sin(Math.min(fov, 2 * Math.atan(tanH)) / 2)) * 1.08;
    const projected = new THREE.Vector3();
    const right = new THREE.Vector3();
    const up = new THREE.Vector3();
    for (let pass = 0; pass < 10; pass += 1) {
      this.camera.position.copy(target).addScaledVector(view, distance);
      this.camera.lookAt(target);
      this.camera.updateMatrixWorld();
      let minX = Infinity;
      let maxX = -Infinity;
      let minY = Infinity;
      let maxY = -Infinity;
      for (const point of points) {
        projected.copy(point).project(this.camera);
        minX = Math.min(minX, projected.x);
        maxX = Math.max(maxX, projected.x);
        minY = Math.min(minY, projected.y);
        maxY = Math.max(maxY, projected.y);
      }
      // The labels are HTML drawn over the canvas: frame their boxes as well.
      for (const label of labels) {
        projected.copy(label.position).project(this.camera);
        if (projected.z < -1 || projected.z > 1) continue;
        minX = Math.min(minX, projected.x + label.left);
        maxX = Math.max(maxX, projected.x + label.right);
        minY = Math.min(minY, projected.y + label.bottom);
        maxY = Math.max(maxY, projected.y + label.top);
      }
      if (!Number.isFinite(minX) || maxX <= minX || maxY <= minY) break;
      right.setFromMatrixColumn(this.camera.matrixWorld, 0);
      up.setFromMatrixColumn(this.camera.matrixWorld, 1);
      target.addScaledVector(right, ((minX + maxX) / 2 - centreX) * distance * tanH);
      target.addScaledVector(up, ((minY + maxY) / 2 - centreY) * distance * tanV);
      distance *= Math.max((maxX - minX) / (2 * halfW), (maxY - minY) / (2 * halfH));
    }
    this.controls.minDistance = radius * 0.12;
    this.controls.maxDistance = radius * 14;
    const position = target.clone().addScaledVector(view, distance);
    // Labels are laid out for the framed view: resolve overlaps with the
    // camera there, then put it back and glide to it.
    const from = this.camera.position.clone();
    const fromTarget = this.controls.target.clone();
    this.camera.position.copy(position);
    this.camera.lookAt(target);
    this.camera.updateMatrixWorld();
    this.resolveLabels();
    this.labelsDirty = false;
    this.userMoved = false;
    this.camera.position.copy(from);
    this.controls.target.copy(fromTarget);
    this.flyTo(position, target, immediate ? 0 : 650);
  }

  /**
   * Lay the labels out for the current view: a label keeps its place unless
   * an earlier one is in the way, in which case it slides to the nearest free
   * place above or below.  The offsets are kept while the camera moves, so
   * orbiting does not make the labels jump about; they are laid out again once
   * the view comes to rest.  Three orders are tried (as listed, from the top
   * down, from the bottom up) and the layout that moves the labels least wins.
   */
  private resolveLabels(): void {
    const boxes: LabelBox[] = [];
    const projected = new THREE.Vector3();
    const ceiling = (this.insets.top ?? 0) + 2;
    const floor = this.height - 2;
    for (const entry of this.labelEls) {
      const { el, item } = entry;
      projected.copy(item.position).project(this.camera);
      if (projected.z < -1 || projected.z > 1) continue;
      const hidden = el.style.display === 'none';
      if (hidden) el.style.display = '';
      const width = el.offsetWidth;
      const height = el.offsetHeight;
      if (hidden) el.style.display = 'none';
      const centreX = (projected.x * 0.5 + 0.5) * this.width;
      const centreY = (-projected.y * 0.5 + 0.5) * this.height;
      const x0 = item.align === 'left' ? centreX : item.align === 'right' ? centreX - width : centreX - width / 2;
      const y0 = centreY - height / 2;
      boxes.push({ entry, x0, y0, x1: x0 + width, y1: centreY + height / 2 });
    }
    // As listed, then from the top down and from the bottom up.
    const listed = boxes.map((_, index) => index);
    const orders = [
      listed,
      [...listed].sort((a, b) => boxes[a].y0 - boxes[b].y0),
      [...listed].sort((a, b) => boxes[b].y0 - boxes[a].y0),
    ];
    let best = listed.map(() => 0);
    let bestCost = Infinity;
    for (const order of orders) {
      const shifts = this.placeLabels(boxes, order, ceiling, floor);
      const cost = this.layoutCost(boxes, shifts);
      if (cost < bestCost) {
        best = shifts;
        bestCost = cost;
      }
    }
    boxes.forEach((box, index) => {
      box.entry.dy = best[index];
    });
  }

  /** Place the labels in one order; each takes the nearest place that is free. */
  private placeLabels(boxes: LabelBox[], order: number[], ceiling: number, floor: number): number[] {
    const placed: { x0: number; y0: number; x1: number; y1: number }[] = [];
    const result = boxes.map(() => 0);
    for (const index of order) {
      const { x0, y0, x1, y1 } = boxes[index];
      const free = (shift: number): boolean =>
        y0 + shift >= ceiling &&
        y1 + shift <= floor &&
        placed.every((other) => x1 <= other.x0 || x0 >= other.x1 || y1 + shift <= other.y0 || y0 + shift >= other.y1);
      // Its own place, then the nearest free place just above or below a label,
      // then the places that bring it inside the top and bottom edges.
      const shifts = [0, ceiling - y0, floor - y1];
      for (const other of placed) {
        if (x1 <= other.x0 || x0 >= other.x1) continue;
        shifts.push(other.y0 - 2 - y1, other.y1 + 2 - y0);
      }
      shifts.sort((a, b) => Math.abs(a) - Math.abs(b));
      const shift = shifts.find(free) ?? 0;
      result[index] = shift;
      placed.push({ x0, y0: y0 + shift, x1, y1: y1 + shift });
    }
    return result;
  }

  /** What a layout costs: how far the labels moved, and whether any two overlap. */
  private layoutCost(boxes: LabelBox[], shifts: number[]): number {
    let cost = 0;
    for (let i = 0; i < boxes.length; i += 1) {
      cost += Math.abs(shifts[i]);
      for (let j = i + 1; j < boxes.length; j += 1) {
        const a = boxes[i];
        const b = boxes[j];
        const across = Math.min(a.x1, b.x1) - Math.max(a.x0, b.x0);
        const down = Math.min(a.y1 + shifts[i], b.y1 + shifts[j]) - Math.max(a.y0 + shifts[i], b.y0 + shifts[j]);
        if (across > 0 && down > 0) cost += 1000;
      }
    }
    return cost;
  }

  /**
   * Every label as a box around its anchor, in normalised screen units, so
   * that framing keeps the text itself in view.
   */
  private labelBoxes(): { position: THREE.Vector3; left: number; right: number; top: number; bottom: number }[] {
    return this.labelEls.map(({ el, item }) => {
      // A label hidden by an earlier frame has no size: show it to measure it.
      const hidden = el.style.display === 'none';
      if (hidden) el.style.display = '';
      const width = el.offsetWidth;
      const height = el.offsetHeight;
      if (hidden) el.style.display = 'none';
      const left = item.align === 'left' ? 0 : item.align === 'right' ? (-2 * width) / this.width : -width / this.width;
      return {
        position: item.position,
        left,
        right: left + (2 * width) / this.width,
        top: height / this.height,
        bottom: -height / this.height,
      };
    });
  }

  /** Corners of the bounding box of every drawn object, in world space. */
  private contentPoints(): THREE.Vector3[] {
    const points: THREE.Vector3[] = [];
    const root = this.content?.root;
    if (!root) return points;
    root.updateMatrixWorld(true);
    const box = new THREE.Box3();
    root.traverse((object) => {
      const mesh = object as THREE.Mesh;
      if (!mesh.geometry) return;
      const instanced = object as THREE.InstancedMesh;
      let local: THREE.Box3 | null = null;
      if (instanced.isInstancedMesh) {
        if (!instanced.boundingBox) instanced.computeBoundingBox();
        local = instanced.boundingBox;
      } else {
        if (!mesh.geometry.boundingBox) mesh.geometry.computeBoundingBox();
        local = mesh.geometry.boundingBox;
      }
      if (!local) return;
      box.copy(local);
      for (let i = 0; i < 8; i += 1) {
        points.push(
          new THREE.Vector3(
            i & 1 ? box.max.x : box.min.x,
            i & 2 ? box.max.y : box.min.y,
            i & 4 ? box.max.z : box.min.z,
          ).applyMatrix4(mesh.matrixWorld),
        );
      }
    });
    return points;
  }

  /** Frame the current content again, at once or with a glide. */
  resetView(immediate = false): void {
    if (!this.content) return;
    this.frame(this.content.bounds ?? new THREE.Box3().setFromObject(this.content.root), immediate);
  }

  /** Glide the camera to a position / target pair. */
  flyTo(position: THREE.Vector3, target: THREE.Vector3, ms = 650): void {
    this.labelsDirty = true;
    if (ms <= 0 || (this.reducedMotion && !this.forcedMotion)) {
      this.tween = null;
      this.camera.position.copy(position);
      this.controls.target.copy(target);
      this.controls.update();
      return;
    }
    this.tween = {
      from: this.camera.position.clone(),
      to: position.clone(),
      fromTarget: this.controls.target.clone(),
      toTarget: target.clone(),
      start: performance.now(),
      ms,
    };
  }

  /** Look at a world point from the current direction, at a given distance. */
  focus(point: THREE.Vector3, distance: number, ms = 650): void {
    const direction = this.camera.position.clone().sub(this.controls.target).normalize();
    this.flyTo(point.clone().addScaledVector(direction, distance), point, ms);
  }

  /** Size of the view in CSS pixels. */
  size(): { width: number; height: number } {
    return { width: this.width, height: this.height };
  }

  /**
   * Draw the current view into a 2D context: the rendered scene with the HTML
   * labels on top of it, scaled to the given box (in the context's units).
   *
   * A capture of the WebGL canvas alone would lose every name, so PNG and
   * video frames go through here.
   */
  drawTo(context: CanvasRenderingContext2D, x: number, y: number, width: number, height: number): void {
    this.renderer.render(this.scene, this.camera);
    context.drawImage(this.renderer.domElement, x, y, width, height);
    const scale = width / this.width;
    const origin = this.host.getBoundingClientRect();
    context.textAlign = 'center';
    context.textBaseline = 'middle';
    for (const { el } of this.labelEls) {
      if (el.style.display === 'none') continue;
      const box = el.getBoundingClientRect();
      if (!box.width || !box.height) continue;
      const left = x + (box.left - origin.left) * scale;
      const top = y + (box.top - origin.top) * scale;
      const boxWidth = box.width * scale;
      const boxHeight = box.height * scale;
      const style = getComputedStyle(el);
      context.font = style.fontWeight + ' ' + parseFloat(style.fontSize) * scale + 'px ' + style.fontFamily;
      context.fillStyle = 'rgba(9, 9, 11, 0.8)';
      context.strokeStyle = '#27272a';
      context.lineWidth = Math.max(0.5, scale);
      context.beginPath();
      if (context.roundRect) context.roundRect(left, top, boxWidth, boxHeight, 4 * scale);
      else context.rect(left, top, boxWidth, boxHeight);
      context.fill();
      context.stroke();
      context.fillStyle = style.color;
      context.fillText(el.textContent ?? '', left + boxWidth / 2, top + boxHeight / 2 + 0.5 * scale);
    }
  }

  /** Let time flow even when the visitor asked for reduced motion: a recording of the play needs it. */
  setForcedMotion(on: boolean): void {
    this.forcedMotion = on;
  }

  dispose(): void {
    this.disposed = true;
    cancelAnimationFrame(this.raf);
    this.observer.disconnect();
    const canvas = this.renderer.domElement;
    canvas.removeEventListener('pointerdown', this.onPointerDown);
    canvas.removeEventListener('pointermove', this.onPointerMove);
    canvas.removeEventListener('pointerup', this.onPointerUp);
    canvas.removeEventListener('pointerleave', this.onPointerLeave);
    this.setContent(null);
    this.controls.dispose();
    this.renderer.dispose();
    canvas.remove();
    this.labelHost.remove();
  }

  private resize(): void {
    const width = Math.max(1, this.host.clientWidth);
    const height = Math.max(1, this.host.clientHeight);
    const changed = width !== this.width || height !== this.height;
    this.width = width;
    this.height = height;
    this.renderer.setSize(width, height, false);
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    if (!changed) return;
    this.labelsDirty = true;
    // A view the visitor has not moved is framed again for the new size.
    if (this.content && !this.userMoved) this.resetView(true);
  }

  private loop = (now: number): void => {
    if (this.disposed) return;
    this.raf = requestAnimationFrame(this.loop);
    const dt = Math.min(0.05, this.last ? (now - this.last) / 1000 : 0.016);
    this.last = now;
    const still = this.reducedMotion && !this.forcedMotion;
    if (!still) this.time += dt;
    this.stepTween(now);
    this.content?.tick?.(this.time, still ? 0 : dt);
    this.controls.update();
    const rested = this.trackRest(now);
    this.stepHover();
    this.updateLabels();
    if (this.labelsDirty && !this.tween && (!this.userMoved || rested)) {
      // A label's text changed, or the visitor's view came to rest: lay them out again.
      this.resolveLabels();
      this.labelsDirty = false;
    }
    this.renderer.render(this.scene, this.camera);
    this.onFrame?.();
  };

  /** True once the view has not moved by a tenth of a pixel for REST_MS. */
  private trackRest(now: number): boolean {
    const reach = Math.max(this.camera.position.distanceTo(this.controls.target), 1e-6);
    const perPixel = reach / (this.height / (2 * Math.tan(THREE.MathUtils.degToRad(this.camera.fov) / 2)));
    const slack = perPixel * 0.1;
    const moved =
      this.camera.position.distanceToSquared(this.lastPosition) > slack * slack ||
      this.controls.target.distanceToSquared(this.lastTarget) > slack * slack;
    this.lastPosition.copy(this.camera.position);
    this.lastTarget.copy(this.controls.target);
    if (moved) {
      this.movedAt = now;
      this.labelsDirty = true;
    }
    return now - this.movedAt >= REST_MS;
  }

  private stepTween(now: number): void {
    const tween = this.tween;
    if (!tween) return;
    const t = Math.min(1, (now - tween.start) / tween.ms);
    const eased = 1 - Math.pow(1 - t, 3);
    this.camera.position.lerpVectors(tween.from, tween.to, eased);
    this.controls.target.lerpVectors(tween.fromTarget, tween.toTarget, eased);
    if (t >= 1) this.tween = null;
  }

  private updateLabels(): void {
    if (!this.labelEls.length) return;
    const projected = new THREE.Vector3();
    for (const { el, item, dy } of this.labelEls) {
      projected.copy(item.position).project(this.camera);
      const visible =
        projected.z > -1 && projected.z < 1 && Math.abs(projected.x) < 1.15 && Math.abs(projected.y) < 1.15;
      if (!visible) {
        if (el.style.display !== 'none') el.style.display = 'none';
        continue;
      }
      if (el.textContent !== item.text) {
        el.textContent = item.text;
        this.labelsDirty = true;
      }
      const x = (projected.x * 0.5 + 0.5) * this.width;
      const y = (-projected.y * 0.5 + 0.5) * this.height + dy;
      const anchor = item.align === 'left' ? '0' : item.align === 'right' ? '-100%' : '-50%';
      el.style.display = '';
      el.style.transform = 'translate(' + x.toFixed(1) + 'px,' + y.toFixed(1) + 'px) translate(' + anchor + ',-50%)';
    }
  }

  /** What is under a screen position (client coordinates). */
  pickAt(clientX: number, clientY: number): Pick | null {
    const rect = this.renderer.domElement.getBoundingClientRect();
    if (!rect.width || !rect.height) return null;
    this.pointer.set(((clientX - rect.left) / rect.width) * 2 - 1, -((clientY - rect.top) / rect.height) * 2 + 1);
    this.raycaster.setFromCamera(this.pointer, this.camera);
    for (const hit of this.raycaster.intersectObjects(this.pickables, true)) {
      let owner: THREE.Object3D | null = hit.object;
      while (owner && owner.userData.pick === undefined) owner = owner.parent;
      if (!owner) continue;
      const own = owner === hit.object;
      return {
        object: owner,
        instanceId: own && hit.instanceId !== undefined ? hit.instanceId : null,
        point: hit.point.clone(),
        data: owner.userData.pick,
        clientX,
        clientY,
      };
    }
    return null;
  }

  private stepHover(): void {
    const at = this.hoverAt;
    if (!at) return;
    this.hoverAt = null;
    const pick = this.pickAt(at.x, at.y);
    this.renderer.domElement.style.cursor = pick ? 'pointer' : '';
    this.onHover?.(pick);
  }

  private onPointerDown = (event: PointerEvent): void => {
    this.downAt = { x: event.clientX, y: event.clientY };
  };

  private onPointerMove = (event: PointerEvent): void => {
    this.hoverAt = { x: event.clientX, y: event.clientY };
  };

  private onPointerUp = (event: PointerEvent): void => {
    const down = this.downAt;
    this.downAt = null;
    if (!down || event.button !== 0) return;
    // A drag orbits the camera; only a click without movement picks.
    if (Math.hypot(event.clientX - down.x, event.clientY - down.y) > 5) return;
    this.onPick?.(this.pickAt(event.clientX, event.clientY));
  };

  private onPointerLeave = (): void => {
    this.hoverAt = null;
    this.renderer.domElement.style.cursor = '';
    this.onHover?.(null);
  };
}
