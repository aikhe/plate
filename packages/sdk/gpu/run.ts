// Runs the checks in `page.ts` on a real GPU: `bun run test:gpu [name filter]`.
//
// Uses an installed Chromium, or the one `PLATE_BROWSER` points at. Set `PLATE_SHOTS` to a folder to
// keep pictures of what was drawn.

import { existsSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import type { Report } from './harness.js';

const TIMEOUT_MS = 120_000;

const BROWSERS = [
  process.env.PLATE_BROWSER,
  'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
  'C:/Program Files/Google/Chrome/Application/chrome.exe',
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  '/usr/bin/google-chrome',
  '/usr/bin/chromium',
];

const FONTS = [
  process.env.PLATE_FONT,
  'C:/Windows/Fonts/arial.ttf',
  'C:/Windows/Fonts/segoeui.ttf',
  '/System/Library/Fonts/Supplemental/Arial.ttf',
  '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
];

const browser = BROWSERS.find((path) => path && existsSync(path));
if (!browser) throw new Error('No Chromium found. Set PLATE_BROWSER to its path.');
const fontFile = FONTS.find((path) => path && existsSync(path));

const bundle = await Bun.build({ entrypoints: [join(import.meta.dir, 'page.ts')] });
const [script] = bundle.outputs;
if (!script) throw new AggregateError(bundle.logs, 'Could not bundle the page');

const shots = process.env.PLATE_SHOTS;
const report = Promise.withResolvers<Report>();
const server = Bun.serve({
  port: 0,
  routes: {
    '/': new Response('<!doctype html><script type="module" src="/page.js"></script>', {
      headers: { 'content-type': 'text/html' },
    }),
    '/page.js': new Response(script, { headers: { 'content-type': 'text/javascript' } }),
    '/plate.wasm': () => new Response(Bun.file(join(import.meta.dir, '../wasm/plate_wasm_bg.wasm'))),
    '/test-font.ttf': () =>
      fontFile ? new Response(Bun.file(fontFile)) : new Response(null, { status: 404 }),
    '/favicon.ico': new Response(null, { status: 204 }),
    '/report': async (request) => {
      report.resolve((await request.json()) as Report);
      return new Response();
    },
    '/shot/:name': async (request) => {
      if (shots) await Bun.write(join(shots, `${request.params.name}.png`), await request.blob());
      return new Response();
    },
  },
});

const profile = mkdtempSync(join(tmpdir(), 'plate-gpu-'));
const filter = encodeURIComponent(process.argv[2] ?? '');
const child = Bun.spawn(
  [
    browser,
    '--headless=new',
    '--no-first-run',
    '--disable-extensions',
    '--enable-gpu',
    '--enable-logging=stderr',
    `--user-data-dir=${profile}`,
    `${server.url}?only=${filter}`,
  ],
  { stdout: 'ignore', stderr: 'pipe' },
);
const log = new Response(child.stderr).text();
const timeout = setTimeout(() => report.reject(new Error('The browser did not answer')), TIMEOUT_MS);

try {
  const { gpu, checks } = await report.promise;
  console.log(gpu);
  for (const { name, notes, error } of checks) {
    console.log(`${error ? 'FAIL' : 'ok  '} ${name}`);
    for (const note of notes) console.log(`       ${note}`);
    if (error) console.log(`       ${error}`);
  }
  child.kill();
  // Browsers report misused WebGL calls here, and nowhere a page could see.
  const messages = (await log)
    .split('\n')
    .filter((line) => line.includes(':CONSOLE') && !line.includes('chrome-extension://'));
  for (const message of messages) console.log(`FAIL ${message.trim()}`);
  const failures = checks.filter(({ error }) => error).length + messages.length;
  console.log(`${checks.length} checks, ${failures} failures`);
  if (failures > 0 || checks.length === 0) process.exitCode = 1;
} finally {
  clearTimeout(timeout);
  child.kill();
  await child.exited;
  await server.stop(true);
  try {
    rmSync(profile, { recursive: true, maxRetries: 10, retryDelay: 100 });
  } catch {
    // Windows may still hold on to the files. They are in the temporary folder anyway.
  }
}
