import { createPlateEngine, type BatchBuilder, type PlateEngine } from '../src/index.js';

export interface Report {
  gpu: string;
  checks: { name: string; notes: string[]; error?: string }[];
}

type Check = (note: (text: string) => void) => Promise<void> | void;

const checks: { name: string; run: Check }[] = [];

export const check = (name: string, run: Check) => checks.push({ name, run });

export function expect(condition: boolean, message: string) {
  if (!condition) throw new Error(message);
}

/** Alpha of every pixel from 0 to 1, rows from top to bottom. */
export type Alpha = Float32Array;

/** Samples along each side of a pixel in reference pictures. */
const SAMPLES = 16;

/** Draws with Canvas 2D at 16 times the size, and averages that down to what each pixel covers. */
export function reference(size: number, draw: (context: OffscreenCanvasRenderingContext2D) => void): Alpha {
  const side = size * SAMPLES;
  const context = new OffscreenCanvas(side, side).getContext('2d', { willReadFrequently: true });
  if (!context) throw new Error('No 2D canvas');
  context.scale(SAMPLES, SAMPLES);
  draw(context);
  const { data } = context.getImageData(0, 0, side, side);
  const alpha = new Float32Array(size * size);
  for (let i = 0; i < side * side; i++) {
    const pixel = Math.floor(i / side / SAMPLES) * size + Math.floor((i % side) / SAMPLES);
    alpha[pixel]! += data[i * 4 + 3]! / 255 / SAMPLES ** 2;
  }
  return alpha;
}

/** An engine on a square canvas, with one device pixel per world unit. */
export async function createEngine(size: number): Promise<PlateEngine> {
  const canvas = new OffscreenCanvas(size, size);
  return createPlateEngine(canvas, { wasmUrl: '/plate.wasm' });
}

export function alphaOf(engine: PlateEngine): Alpha {
  const { width, height } = engine.canvas;
  const pixels = engine.readPixels(0, 0, width, height);
  return Float32Array.from({ length: width * height }, (_, i) => pixels[i * 4 + 3]! / 255);
}

/** Draws a scene with Plate, and keeps a picture of it. Fails on WebGL errors. */
export async function render(
  size: number,
  build: (batch: BatchBuilder) => void,
  shot?: string,
): Promise<Alpha> {
  const engine = await createEngine(size);
  engine.batch(build);
  const alpha = alphaOf(engine);
  if (shot) await keep(engine, shot);
  finish(engine);
  return alpha;
}

export async function keep(engine: PlateEngine, name: string) {
  const { width, height } = engine.canvas;
  const pixels = engine.readPixels(0, 0, width, height, { background: '#fff' });
  const canvas = new OffscreenCanvas(width, height);
  canvas.getContext('2d')?.putImageData(new ImageData(pixels, width, height), 0, 0);
  await fetch(`/shot/${name}`, { method: 'POST', body: await canvas.convertToBlob() });
}

/** Disposes an engine. Throws if it misused WebGL. */
export function finish(engine: PlateEngine) {
  const gl = engine.canvas.getContext('webgl2') as WebGL2RenderingContext;
  const error = gl.getError();
  engine.dispose();
  expect(error === gl.NO_ERROR, `WebGL error ${error}`);
  gl.getExtension('WEBGL_lose_context')?.loseContext();
}

export interface Difference {
  /** Mean over every pixel that either picture touches. */
  mean: number;
  max: number;
  /** How much ink there is, compared to the reference. */
  weight: number;
}

export function compare(actual: Alpha, expected: Alpha): Difference {
  let [sum, count, max, ink, expectedInk] = [0, 0, 0, 0, 0];
  actual.forEach((value, i) => {
    const wanted = expected[i]!;
    if (value < 1e-3 && wanted < 1e-3) return;
    const error = Math.abs(value - wanted);
    sum += error;
    count += 1;
    max = Math.max(max, error);
    ink += value;
    expectedInk += wanted;
  });
  return { mean: count && sum / count, max, weight: expectedInk && ink / expectedInk };
}

const describeGpu = () => {
  const gl = new OffscreenCanvas(1, 1).getContext('webgl2');
  const info = gl?.getExtension('WEBGL_debug_renderer_info');
  return String(gl && info ? gl.getParameter(info.UNMASKED_RENDERER_WEBGL) : 'No WebGL2');
};

/** Runs every check whose name has the text in `?only=`, and reports to `run.ts`. */
export async function runChecks() {
  const only = new URLSearchParams(location.search).get('only') ?? '';
  const report: Report = { gpu: describeGpu(), checks: [] };
  for (const { name, run } of checks.filter((entry) => entry.name.includes(only))) {
    const notes: string[] = [];
    let error: string | undefined;
    try {
      await run((text) => notes.push(text));
    } catch (thrown) {
      error = String(thrown);
    }
    report.checks.push({ name, notes, error });
  }
  await fetch('/report', { method: 'POST', body: JSON.stringify(report) });
}
