import initWasm, { PlateWasmEngine } from '../wasm/plate_wasm.js';
import { BatchBuilder, checkImageId } from './protocol.js';
import {
  parseColor,
  type Affine2D,
  type CameraState,
  type Color,
  type EllipseOptions,
  type FontId,
  type FrameOptions,
  type GridOptions,
  type GroupOptions,
  type ImageId,
  type ImageOptions,
  type ImageSource,
  type NodeId,
  type PathOptions,
  type PlateCanvas,
  type ReadPixelsOptions,
  type RectOptions,
  type RenderStats,
  type TextOptions,
  type Vec2,
} from './types.js';

export interface PlateEngineOptions {
  /** Device pixels per CSS pixel. Defaults to `devicePixelRatio`, or 1 for an `OffscreenCanvas`. */
  dpr?: number;
  /** Canvas color. Transparent by default. */
  background?: Color;
  /** Shows the infinite grid. Off by default. */
  grid?: GridOptions;
  /**
   * Where to load `plate_wasm_bg.wasm` from, if your bundler does not pick it up. Only the first
   * engine on the page loads it.
   */
  wasmUrl?: string | URL;
}

/** Offscreen canvases are sized in device pixels, and workers have no `devicePixelRatio`. */
const defaultDpr = (canvas: PlateCanvas) =>
  'clientWidth' in canvas ? globalThis.devicePixelRatio : 1;

let wasmReady: Promise<unknown> | undefined;

/** Loads the WASM module once. A failed load can be tried again. */
function loadWasm(wasmUrl?: string | URL): Promise<unknown> {
  wasmReady ??= initWasm(wasmUrl && { module_or_path: wasmUrl }).catch((error: unknown) => {
    wasmReady = undefined;
    throw error;
  });
  return wasmReady;
}

/** Creates an engine that draws on `canvas`. Rejects when WebGL2 is not available. */
export async function createPlateEngine(
  canvas: PlateCanvas,
  options: PlateEngineOptions = {},
): Promise<PlateEngine> {
  await loadWasm(options.wasmUrl);
  return new PlateEngine(canvas, options);
}

/**
 * A scene and a camera bound to one canvas. Create one with {@link createPlateEngine}.
 *
 * Nothing draws on its own. Call `render` after making changes. Screen coordinates are CSS pixels
 * from the top-left corner of the canvas.
 */
export class PlateEngine {
  readonly canvas: PlateCanvas;
  #wasm: PlateWasmEngine | null;
  /** What was uploaded, to do it again after the GPU context was lost. */
  #images = new Map<ImageId, ImageSource>();

  /** Needs the WASM module to be loaded, which {@link createPlateEngine} takes care of. */
  constructor(canvas: PlateCanvas, options: PlateEngineOptions) {
    const { dpr = defaultDpr(canvas), background, grid } = options;
    this.canvas = canvas;
    this.#wasm = new PlateWasmEngine(canvas, dpr);
    this.#events.addEventListener('webglcontextlost', this.#onContextLost);
    this.#events.addEventListener('webglcontextrestored', this.#onContextRestored);
    if (background) this.setBackground(background);
    if (grid) this.setGrid(grid);
  }

  /** Sets the viewport size in CSS pixels. Clears the canvas, so `render` right after. */
  resize(width: number, height: number, dpr = defaultDpr(this.canvas)): void {
    this.#engine.resize(width, height, dpr);
  }

  getCamera(): CameraState {
    const [x = 0, y = 0, zoom = 1] = this.#engine.get_camera();
    return { x, y, zoom };
  }

  /** Changes the given fields and keeps the rest. */
  setCamera(camera: Partial<CameraState>): void {
    const { x, y, zoom } = { ...this.getCamera(), ...camera };
    this.#engine.set_camera(x, y, zoom);
  }

  /** Drags the canvas, so content follows the pointer. */
  panScreen(dx: number, dy: number): void {
    this.#engine.pan_screen(dx, dy);
  }

  /** Multiplies the zoom, keeping the point under `(screenX, screenY)` in place. */
  zoomAtScreen(factor: number, screenX: number, screenY: number): void {
    this.#engine.zoom_at_screen(factor, screenX, screenY);
  }

  /** Shows every visible node with `padding` CSS pixels around them. */
  fitScene(padding = 40): void {
    this.#engine.fit_scene(padding);
  }

  screenToWorld(screenX: number, screenY: number): Vec2 {
    const [x = 0, y = 0] = this.#engine.screen_to_world(screenX, screenY);
    return { x, y };
  }

  worldToScreen(worldX: number, worldY: number): Vec2 {
    const [x = 0, y = 0] = this.#engine.world_to_screen(worldX, worldY);
    return { x, y };
  }

  setBackground(color: Color): void {
    this.#engine.set_background(...parseColor(color));
  }

  setGrid({ enabled = true, spacing = 10, lines = false }: GridOptions): void {
    this.#engine.set_grid(enabled, spacing);
    this.#engine.set_grid_lines(lines);
  }

  /**
   * Turn on while the user pans or zooms. Scenes that are slow to draw may then come from a stretched
   * copy, which keeps frames smooth but is blurry. Turn off and `render` once more when the camera
   * rests. That goes for thousands of shapes, and for paths covering the screen several times. All
   * other scenes are always sharp.
   */
  setInteractive(interactive: boolean): void {
    this.#engine.set_interactive(interactive);
  }

  /**
   * Call with the nodes the user starts to drag or edit, and with `[]` when they are done. Dense
   * scenes then only redraw those nodes and their descendants, as long as the camera rests and
   * nothing else changes. The first frame takes longer, so wait until a click turns into a drag.
   */
  setActiveNodes(ids: readonly NodeId[]): void {
    this.#engine.set_active_nodes(Float64Array.from(ids));
  }

  /**
   * Adds or replaces an image for `upsertImage`. Any number of nodes can show it. Throws when it is
   * not loaded yet, larger than the GPU allows, or from another origin without CORS.
   *
   * The engine holds on to `source` and uploads it again if the GPU context is lost, so do not
   * change it or close an `ImageBitmap` while the image is in use. Images outlive `clear`.
   */
  uploadImage(imageId: ImageId, source: ImageSource): void {
    checkImageId(imageId);
    this.#upload(imageId, source);
    this.#images.set(imageId, source);
  }

  /** Frees an image. Nodes showing it stay, but draw nothing until it is uploaded again. */
  removeImage(imageId: ImageId): void {
    checkImageId(imageId);
    this.#engine.remove_image(imageId);
    this.#images.delete(imageId);
  }

  /**
   * Registers or replaces a TrueType/OpenType font for `upsertText` nodes. Fonts outlive `clear`
   * and WebGL context loss.
   */
  registerFont(fontId: FontId, data: Uint8Array | ArrayBuffer): void {
    checkImageId(fontId);
    const bytes = data instanceof Uint8Array ? data : new Uint8Array(data);
    this.#engine.register_font(fontId, bytes);
  }

  /** Removes a registered font. Text nodes using it stop drawing until registered again. */
  removeFont(fontId: FontId): void {
    checkImageId(fontId);
    this.#engine.remove_font(fontId);
  }

  /** Adds or replaces a frame. */
  upsertFrame(id: NodeId, options: FrameOptions): void {
    this.batch((batch) => batch.upsertFrame(id, options));
  }

  /** Adds or replaces a rectangle. */
  upsertRect(id: NodeId, options: RectOptions): void {
    this.batch((batch) => batch.upsertRect(id, options));
  }

  /** Adds or replaces an ellipse. */
  upsertEllipse(id: NodeId, options: EllipseOptions): void {
    this.batch((batch) => batch.upsertEllipse(id, options));
  }

  /** Adds or replaces a path. */
  upsertPath(id: NodeId, options: PathOptions): void {
    this.batch((batch) => batch.upsertPath(id, options));
  }

  /** Adds or replaces an image node. The image itself comes from `uploadImage`. */
  upsertImage(id: NodeId, options: ImageOptions): void {
    this.batch((batch) => batch.upsertImage(id, options));
  }

  /** Adds or replaces a group, which other nodes join with `parent`. */
  upsertGroup(id: NodeId, options: GroupOptions = {}): void {
    this.batch((batch) => batch.upsertGroup(id, options));
  }

  /** Adds or replaces a GPU text node laid out from a font registered with `registerFont`. */
  upsertText(id: NodeId, options: TextOptions): void {
    this.batch((batch) => batch.upsertText(id, options));
  }

  /** Moves a node. Returns whether anything changed. */
  setTransform(id: NodeId, transform: Affine2D): boolean {
    return this.#engine.set_node_transform(id, [...transform]);
  }

  /** Removes a node and its descendants. Returns whether it existed. */
  remove(id: NodeId): boolean {
    return this.#engine.remove_node(id);
  }

  /** Removes every node. Uploaded images stay. */
  clear(): void {
    this.#engine.clear();
  }

  /**
   * Applies many changes in one WASM call, which is much faster than one call per node. Changes
   * nothing if `build` throws or a command is invalid.
   */
  batch(build: (batch: BatchBuilder) => void): void {
    const batch = new BatchBuilder();
    build(batch);
    const { ops, floats } = batch.encode();
    this.#engine.apply_commands(ops, floats);
  }

  /**
   * Topmost node under a point, or `null`. Thin strokes are easier to hit with a `tolerance`: how
   * many CSS pixels from the middle of a stroke still count. Fills always have to be hit exactly.
   */
  hitTest(screenX: number, screenY: number, tolerance = 0): NodeId | null {
    return this.#engine.hit_test(screenX, screenY, tolerance) || null;
  }

  /** All nodes under a point, topmost first. Takes the same `tolerance` as `hitTest`. */
  hitTestAll(screenX: number, screenY: number, tolerance = 0): NodeId[] {
    return Array.from(this.#engine.hit_test_all(screenX, screenY, tolerance));
  }

  /** Visible nodes touching a world-space rectangle, in draw order. */
  queryRect(minX: number, minY: number, maxX: number, maxY: number): NodeId[] {
    return Array.from(this.#engine.query_rect(minX, minY, maxX, maxY));
  }

  nodeCount(): number {
    return this.#engine.node_count();
  }

  /** Draws a frame. */
  render(): RenderStats {
    const [
      drawCalls = 0,
      visibleNodes = 0,
      sdfInstances = 0,
      slugInstances = 0,
      curveCount = 0,
      gpuUploads = 0,
    ] = this.#engine.render();
    return { drawCalls, visibleNodes, sdfInstances, slugInstances, curveCount, gpuUploads };
  }

  /**
   * Draws a frame, and returns part of it the way `getImageData` does: straight RGBA bytes, rows from
   * top to bottom. Takes whole device pixels from the top left, so multiply CSS pixels by the `dpr`.
   * Pixels outside of the canvas are transparent. Waits for the GPU, so avoid it in every frame.
   */
  readPixels(
    x: number,
    y: number,
    width: number,
    height: number,
    { background = [0, 0, 0, 0] }: ReadPixelsOptions = {},
  ): Uint8ClampedArray<ArrayBuffer> {
    const color = parseColor(background);
    // Never shared memory, since the bindings return a copy.
    return this.#engine.read_pixels(x, y, width, height, ...color) as Uint8ClampedArray<ArrayBuffer>;
  }

  /** Frees the scene and every GPU resource. Other methods throw afterwards. */
  dispose(): void {
    const wasm = this.#wasm;
    if (!wasm) return;
    this.#wasm = null;
    this.#images.clear();
    this.#events.removeEventListener('webglcontextlost', this.#onContextLost);
    this.#events.removeEventListener('webglcontextrestored', this.#onContextRestored);
    // Consumes the Rust engine, so it must never run twice.
    wasm.dispose();
  }

  get #engine(): PlateWasmEngine {
    if (!this.#wasm) throw new Error('This PlateEngine has been disposed');
    return this.#wasm;
  }

  /** Both kinds of canvas send the same WebGL events, but their types do not agree on it. */
  get #events(): EventTarget {
    return this.canvas;
  }

  #upload(imageId: ImageId, source: ImageSource) {
    const engine = this.#engine;
    if ('data' in source) {
      const { width, height, data } = source;
      const bytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
      engine.upload_image_rgba(imageId, width, height, bytes);
    } else {
      // The layout size of an image element says nothing about its pixels.
      const [width, height] =
        'naturalWidth' in source
          ? [source.naturalWidth, source.naturalHeight]
          : [source.width, source.height];
      engine.upload_image_source(imageId, width, height, source);
    }
  }

  /**
   * Browsers only restore a lost context if the event is canceled. Rendering without a context
   * makes the renderer drop its dead GPU resources, or it would reuse them once restored.
   */
  #onContextLost = (event: Event) => {
    event.preventDefault();
    this.render();
  };

  /** Uploads everything to the new context. */
  #onContextRestored = () => {
    for (const [imageId, source] of this.#images) {
      try {
        this.#upload(imageId, source);
      } catch (error) {
        // One closed bitmap must not take the rest of the scene with it.
        console.warn(`Plate could not restore image ${imageId}`, error);
      }
    }
    this.render();
  };
}
