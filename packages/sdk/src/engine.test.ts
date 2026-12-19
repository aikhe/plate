import { beforeAll, describe, expect, test } from 'bun:test';
import { createPlateEngine } from './engine.js';
import { PathBuilder } from './path.js';
import type { PathData } from './types.js';

// Runs the real WASM module on a WebGL2 context that draws nothing, so this needs `build:wasm`.

class FakeWebGl {
  isLost = false;
  programCount = 0;
  /** `FRAMEBUFFER_COMPLETE` */
  framebufferStatus = 0x8cd5;
  /** Image uploads: the source, or the size of raw ones. */
  uploads: unknown[] = [];
  /** Areas read from the canvas, as `[x, y, width, height]` from the bottom left. */
  reads: number[][] = [];
  /** RGBA of a canvas pixel, with `y` going up. */
  pixelAt: (x: number, y: number) => readonly number[] = () => [0, 0, 0, 0];
}

/** Answers every WebGL call with something truthy, unless `FakeWebGl` defines it. */
const createContext = () => {
  const state = new FakeWebGl();
  const context = new Proxy(state, {
    get: (target, key) => {
      if (key === 'isContextLost') return () => target.isLost;
      if (key === 'getParameter') return () => 4096;
      if (key === 'checkFramebufferStatus') return () => target.framebufferStatus;
      if (key === 'texImage2D') {
        return (...args: unknown[]) => {
          // Data textures are allocated without pixels.
          const source = args.at(-1);
          if (source != null) target.uploads.push(args.length > 6 ? args.slice(3, 5) : source);
        };
      }
      if (key === 'readPixels') {
        return (...args: [number, number, number, number, number, number, Uint8Array]) => {
          const [x, y, width, height, , , pixels] = args;
          target.reads.push([x, y, width, height]);
          for (let i = 0; i < width * height; i++) {
            pixels.set(target.pixelAt(x + (i % width), y + Math.floor(i / width)), i * 4);
          }
        };
      }
      if (key === 'createProgram') return () => ({ id: ++target.programCount });
      if (key === 'drawingBufferWidth' || key === 'drawingBufferHeight') return 100;
      return () => ({});
    },
  });
  return { state, context };
};

const createCanvas = () => {
  const { state, context } = createContext();
  const canvas = Object.assign(new EventTarget(), {
    width: 0,
    height: 0,
    clientWidth: 800,
    clientHeight: 600,
    getContext: () => context,
  });
  return { canvas: canvas as unknown as HTMLCanvasElement, state };
};

/** Has no layout size, unlike `createCanvas`. */
const createOffscreenCanvas = (width: number, height: number) => {
  const { state, context } = createContext();
  const canvas = Object.assign(new EventTarget(), { width, height, getContext: () => context });
  return { canvas: canvas as unknown as OffscreenCanvas, state };
};

beforeAll(() => {
  Object.assign(globalThis, { WebGL2RenderingContext: FakeWebGl });
});

describe('PlateEngine', () => {
  test('sizes the canvas in device pixels', async () => {
    const { canvas } = createCanvas();
    const engine = await createPlateEngine(canvas, { dpr: 2 });
    expect([canvas.width, canvas.height]).toEqual([1600, 1200]);
    engine.resize(300, 200, 1.5);
    expect([canvas.width, canvas.height]).toEqual([450, 300]);
    engine.dispose();
  });

  test('moves the camera', async () => {
    const engine = await createPlateEngine(createCanvas().canvas, { dpr: 1 });
    engine.setCamera({ x: 10, y: 20, zoom: 2 });
    engine.setCamera({ zoom: 4 });
    expect(engine.getCamera()).toEqual({ x: 10, y: 20, zoom: 4 });
    expect(engine.screenToWorld(40, 40)).toEqual({ x: 20, y: 30 });
    engine.zoomAtScreen(2, 40, 40);
    expect(engine.worldToScreen(20, 30)).toEqual({ x: 40, y: 40 });
    engine.panScreen(8, 0);
    expect(engine.worldToScreen(20, 30)).toEqual({ x: 48, y: 40 });
    engine.dispose();
  });

  test('builds, queries, and renders a scene', async () => {
    const engine = await createPlateEngine(createCanvas().canvas, { dpr: 1 });
    const ring = new PathBuilder().circle(50, 50, 40).circle(50, 50, 20).build('evenodd');
    engine.batch((batch) =>
      batch
        .upsertFrame(2 ** 40, { width: 400, height: 400, background: '#fff', clip: true })
        .upsertPath(2, { parent: 2 ** 40, path: ring, fill: '#f00' })
        .upsertEllipse(3, { rx: 10, ry: 10, transform: [1, 0, 0, 1, 600, 100], fill: '#00f' }),
    );
    expect(engine.nodeCount()).toBe(3);
    expect(engine.hitTest(20, 50)).toBe(2);
    expect(engine.hitTest(50, 50)).toBe(2 ** 40);
    expect(engine.hitTest(700, 500)).toBeNull();
    expect(engine.queryRect(0, 0, 800, 600)).toEqual([2 ** 40, 2, 3]);

    expect(engine.render()).toMatchObject({ visibleNodes: 3, sdfInstances: 2, slugInstances: 1 });
    expect(engine.render().gpuUploads).toBe(0);

    expect(engine.setTransform(3, [1, 0, 0, 1, 700, 500])).toBe(true);
    expect(engine.setTransform(99, [1, 0, 0, 1, 0, 0])).toBe(false);
    expect(engine.hitTest(700, 500)).toBe(3);
    expect(engine.remove(2 ** 40)).toBe(true);
    expect(engine.nodeCount()).toBe(1);
    engine.clear();
    expect(engine.nodeCount()).toBe(0);
    engine.dispose();
  });

  test('lists every node under a point, topmost first', async () => {
    const engine = await createPlateEngine(createCanvas().canvas, { dpr: 2 });
    const size = { width: 100, height: 100, fill: '#000' };
    const line = new PathBuilder().moveTo(0, 50).lineTo(100, 50).build();
    engine.batch((batch) =>
      batch
        .upsertRect(1, { ...size, zOrder: 1 })
        .upsertFrame(2, size)
        .upsertPath(3, { parent: 2, path: line, stroke: { paint: '#000', width: 1 } })
        .upsertRect(4, { ...size, visible: false }),
    );
    expect(engine.hitTestAll(20, 20)).toEqual([1, 2]);
    expect(engine.hitTestAll(20, 53)).toEqual([1, 2]);
    expect(engine.hitTestAll(20, 53, 4)).toEqual([1, 3, 2]);
    expect(engine.hitTestAll(500, 500, 4)).toEqual([]);

    engine.remove(1);
    expect(engine.hitTest(20, 53)).toBe(2);
    expect(engine.hitTest(20, 53, 4)).toBe(3);
    // Stays the same size on screen.
    engine.setCamera({ zoom: 0.1 });
    expect(engine.hitTest(5, 8, 4)).toBe(3);
    engine.setCamera({ zoom: 10 });
    expect(engine.hitTest(50, 508, 4)).toBe(2);
    engine.dispose();
  });

  describe('readPixels', () => {
    /** Red grows to the right and green downwards, on the 100x100 pixels of the fake context. */
    const createReadable = async (alpha: number) => {
      const { canvas, state } = createCanvas();
      const engine = await createPlateEngine(canvas, { dpr: 1 });
      const premultiply = (value: number) => Math.round((value * alpha) / 255);
      state.pixelAt = (x, y) => [premultiply(x), premultiply(99 - y), 0, alpha];
      return { engine, state };
    };

    test('returns rows from top to bottom', async () => {
      const { engine, state } = await createReadable(255);
      const pixels = engine.readPixels(10, 20, 2, 2);
      expect(pixels).toBeInstanceOf(Uint8ClampedArray);
      expect([...pixels]).toEqual(
        [[10, 20, 0, 255], [11, 20, 0, 255], [10, 21, 0, 255], [11, 21, 0, 255]].flat(),
      );
      expect(state.reads).toEqual([[10, 78, 2, 2]]);
      engine.dispose();
    });

    test('leaves everything outside of the canvas transparent', async () => {
      const { engine, state } = await createReadable(255);
      const empty = [0, 0, 0, 0];
      expect([...engine.readPixels(-1, -1, 2, 2)]).toEqual([
        ...empty,
        ...empty,
        ...empty,
        ...[0, 0, 0, 255],
      ]);
      expect([...engine.readPixels(99, 99, 2, 1)]).toEqual([99, 99, 0, 255, ...empty]);
      expect(state.reads).toEqual([
        [0, 99, 1, 1],
        [99, 0, 1, 1],
      ]);

      state.reads = [];
      for (const [x, y] of [[100, 0], [0, -5], [1e12, -1e12], [Number.NaN, 200]] as const) {
        expect([...engine.readPixels(x, y, 1, 1)]).toEqual(empty);
      }
      for (const size of [0, -5, Number.NaN]) {
        expect(engine.readPixels(0, 0, size, 5)).toHaveLength(0);
      }
      expect(state.reads).toEqual([]);
      expect(() => engine.readPixels(0, 0, 1e9, 1e9)).toThrow('too many to read at once');
      expect(engine.readPixels(0, 0, 1, 1)).toHaveLength(4);
      engine.dispose();
    });

    test('converts to straight colors, or puts them on a background', async () => {
      const { engine, state } = await createReadable(128);
      // Hex #336699 at half opacity.
      state.pixelAt = () => [26, 51, 77, 128];
      const read = (background?: string) => [...engine.readPixels(0, 0, 1, 1, { background })];
      expect(read()).toEqual([52, 102, 153, 128]);
      expect(read('#fff')).toEqual([153, 178, 204, 255]);
      state.pixelAt = () => [0, 0, 0, 0];
      expect(read()).toEqual([0, 0, 0, 0]);
      expect(read('#123456')).toEqual([0x12, 0x34, 0x56, 255]);
      engine.dispose();
    });

    test('is transparent while the context is lost', async () => {
      const { engine, state } = await createReadable(255);
      state.isLost = true;
      expect([...engine.readPixels(0, 0, 1, 1)]).toEqual([0, 0, 0, 0]);
      expect(state.reads).toEqual([]);
      engine.dispose();
    });
  });

  test('draws on an offscreen canvas', async () => {
    const { canvas, state } = createOffscreenCanvas(64, 32);
    Object.assign(globalThis, { devicePixelRatio: 2 });
    const engine = await createPlateEngine(canvas);
    Reflect.deleteProperty(globalThis, 'devicePixelRatio');
    expect([canvas.width, canvas.height]).toEqual([64, 32]);
    engine.resize(100, 100);
    expect([canvas.width, canvas.height]).toEqual([100, 100]);
    engine.upsertRect(1, { width: 10, height: 10, fill: '#000' });
    expect(engine.render().drawCalls).toBe(1);

    state.isLost = true;
    const lost = new Event('webglcontextlost', { cancelable: true });
    canvas.dispatchEvent(lost);
    expect(lost.defaultPrevented).toBe(true);
    state.isLost = false;
    canvas.dispatchEvent(new Event('webglcontextrestored'));
    expect(engine.render()).toMatchObject({ drawCalls: 1, gpuUploads: 0 });
    engine.dispose();
  });

  describe('with a dense scene', () => {
    const createDense = async () => {
      const { canvas, state } = createCanvas();
      const engine = await createPlateEngine(canvas, { dpr: 1 });
      engine.batch((batch) => {
        for (let id = 1; id <= 2000; id++) {
          const transform = [1, 0, 0, 1, (id % 50) * 10, Math.floor(id / 50) * 10] as const;
          batch.upsertEllipse(id, { rx: 5, ry: 5, transform, fill: '#000' });
        }
      });
      return { engine, state };
    };

    test('copies a layer while the camera moves', async () => {
      const { engine } = await createDense();
      // One call fills the layer, another one copies it.
      expect(engine.render().drawCalls).toBe(2);
      engine.panScreen(-300, 40);
      expect(engine.render()).toMatchObject({ drawCalls: 1, gpuUploads: 0 });

      engine.setInteractive(true);
      engine.zoomAtScreen(1.2, 0, 0);
      expect(engine.render()).toMatchObject({ drawCalls: 1, gpuUploads: 0 });
      engine.dispose();
    });

    test('only redraws active nodes', async () => {
      const { engine, state } = await createDense();
      engine.render();
      engine.setActiveNodes([1000]);
      // Two calls fill the copies around the node. Two copy them, and one draws the node.
      expect(engine.render().drawCalls).toBe(5);
      for (const x of [20, 30]) {
        engine.setTransform(1000, [1, 0, 0, 1, x, 0]);
        expect(engine.render()).toMatchObject({ drawCalls: 3, sdfInstances: 1, gpuUploads: 1 });
      }
      expect(engine.render()).toMatchObject({ drawCalls: 3, gpuUploads: 0 });

      engine.setActiveNodes([]);
      expect(engine.render()).toMatchObject({ drawCalls: 2, sdfInstances: 2000 });
      expect(engine.render()).toMatchObject({ drawCalls: 1, gpuUploads: 0 });

      state.framebufferStatus = 0;
      engine.setActiveNodes([1000]);
      expect(engine.render()).toMatchObject({ visibleNodes: 2000, drawCalls: 1 });
      engine.dispose();
    });

    test('moves a dense frame as one copy', async () => {
      const { engine } = await createDense();
      engine.batch((batch) => {
        batch.upsertFrame(5000, { width: 500, height: 500, clip: true });
        for (let id = 1; id <= 2000; id++) {
          const transform = [1, 0, 0, 1, (id % 50) * 10, Math.floor(id / 50) * 10] as const;
          batch.upsertEllipse(id, { parent: 5000, rx: 5, ry: 5, transform, fill: '#000' });
        }
      });
      engine.setActiveNodes([5000]);
      engine.render();
      engine.setTransform(5000, [1, 0, 0, 1, 20, 0]);
      expect(engine.render()).toMatchObject({ drawCalls: 1, gpuUploads: 0 });
      engine.dispose();
    });

    test('draws shapes directly when there is no layer', async () => {
      const { engine, state } = await createDense();
      state.framebufferStatus = 0;
      expect(engine.render()).toMatchObject({ drawCalls: 1, visibleNodes: 2000 });
      engine.dispose();
    });
  });

  test('draws images once they are uploaded', async () => {
    const { canvas, state } = createCanvas();
    const engine = await createPlateEngine(canvas, { dpr: 1 });
    engine.upsertImage(1, { imageId: 7, width: 10, height: 10 });
    expect(engine.hitTest(5, 5)).toBe(1);
    expect(engine.render()).toMatchObject({ drawCalls: 0, visibleNodes: 1 });

    const raw = { width: 2, height: 1, data: new Uint8Array(8) };
    engine.uploadImage(7, raw);
    expect(engine.render().drawCalls).toBe(1);
    const element = { naturalWidth: 4, naturalHeight: 4, width: 0, height: 0 };
    engine.uploadImage(7, element as unknown as HTMLImageElement);
    expect(state.uploads).toEqual([[2, 1], element]);

    const unloaded = { ...element, naturalWidth: 0 } as unknown as HTMLImageElement;
    expect(() => engine.uploadImage(8, unloaded)).toThrow('0x4 is not between 1 and 4096');
    expect(() => engine.uploadImage(8, { ...raw, width: 3 })).toThrow('needs 12 bytes, got 8');
    expect(() => engine.uploadImage(-1, raw)).toThrow(RangeError);

    engine.removeImage(7);
    expect(engine.render().drawCalls).toBe(0);
    engine.dispose();
  });

  test('refills layers when an image changes', async () => {
    const engine = await createPlateEngine(createCanvas().canvas, { dpr: 1 });
    engine.batch((batch) => {
      for (let id = 1; id <= 2000; id++) {
        batch.upsertImage(id, { imageId: 1, width: 10, height: 10 });
      }
    });
    const pixel = { width: 1, height: 1, data: new Uint8Array(4) };
    engine.uploadImage(1, pixel);
    expect(engine.render().drawCalls).toBe(2);
    expect(engine.render().drawCalls).toBe(1);
    engine.uploadImage(1, pixel);
    expect(engine.render().drawCalls).toBe(2);
    expect(engine.render().drawCalls).toBe(1);
    engine.dispose();
  });

  test('only isolates faded groups with several children', async () => {
    const engine = await createPlateEngine(createCanvas().canvas, { dpr: 1 });
    const size = { width: 10, height: 10, fill: '#000' };
    engine.upsertGroup(1, { opacity: 0.5 });
    engine.upsertRect(2, { ...size, parent: 1 });
    expect(engine.render().drawCalls).toBe(1);
    engine.upsertRect(3, { ...size, parent: 1 });
    // One for both children, and one to copy them.
    expect(engine.render().drawCalls).toBe(2);
    engine.upsertGroup(1);
    expect(engine.render().drawCalls).toBe(1);
    expect(engine.hitTest(5, 5)).toBe(3);
    expect(engine.remove(1)).toBe(true);
    expect(engine.nodeCount()).toBe(0);
    engine.dispose();
  });

  test('applies all of a batch or nothing', async () => {
    const engine = await createPlateEngine(createCanvas().canvas, { dpr: 1 });
    engine.upsertRect(1, { width: 1, height: 1 });
    const broken: PathData = {
      commands: Uint8Array.of(9),
      coordinates: new Float32Array(),
      fillRule: 'nonzero',
    };
    expect(() => engine.batch((batch) => batch.clear().upsertPath(2, { path: broken }))).toThrow(
      'unknown path command 9',
    );
    expect(() => engine.batch((batch) => batch.clear().remove(-1))).toThrow(RangeError);
    expect(engine.nodeCount()).toBe(1);
    engine.dispose();
  });

  test('recovers from a lost context', async () => {
    const { canvas, state } = createCanvas();
    const engine = await createPlateEngine(canvas, { dpr: 1 });
    engine.upsertRect(1, { width: 10, height: 10, fill: '#000' });
    const image = { width: 1, height: 1, data: new Uint8Array(4) };
    engine.uploadImage(1, image);
    engine.uploadImage(2, image);
    engine.removeImage(2);
    engine.upsertImage(2, { imageId: 1, width: 10, height: 10 });
    engine.render();
    const { programCount } = state;
    state.uploads = [];

    // The app renders nothing in between, so the events have to do all the work.
    state.isLost = true;
    const lost = new Event('webglcontextlost', { cancelable: true });
    canvas.dispatchEvent(lost);
    expect(lost.defaultPrevented).toBe(true);

    state.isLost = false;
    canvas.dispatchEvent(new Event('webglcontextrestored'));
    expect(state.programCount).toBe(programCount * 2);
    expect(state.uploads).toEqual([[1, 1]]);
    expect(engine.render()).toMatchObject({ drawCalls: 2, gpuUploads: 0 });
    engine.dispose();
  });

  test('can be disposed twice, and stops listening', async () => {
    const { canvas } = createCanvas();
    const engine = await createPlateEngine(canvas, { dpr: 1 });
    engine.dispose();
    engine.dispose();
    const lost = new Event('webglcontextlost', { cancelable: true });
    canvas.dispatchEvent(lost);
    canvas.dispatchEvent(new Event('webglcontextrestored'));
    expect(lost.defaultPrevented).toBe(false);
    expect(() => engine.render()).toThrow('disposed');
  });
});
