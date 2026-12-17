# Plate

A fast, resolution-independent 2D vector graphics engine for the browser built with **Rust**, **WebAssembly**, **WebGL2**, and **TypeScript**.

## Highlights

- **Resolution-independent Bézier fills (Slug):** Evaluates quadratic Bézier path curves directly in the WebGL2 fragment shader with analytical subpixel antialiasing and native `nonzero` / `evenodd` fill rules — razor-sharp at any zoom level without heavy MSAA.
- **Analytic SDF primitives:** Rectangles (with 4 independent corner radii) and ellipses render as single instanced quads with crisp edges and `inside` / `center` / `outside` strokes.
- **Retained Rust scene graph:** Retained scene graph with monotonic node IDs, frustum culling, spatial hit-testing, linear & radial (focal) gradients, and batched binary WASM updates.
- **Ergonomic TypeScript SDK:** Framework-agnostic API designed for vector editors, infinite whiteboards, CAD viewers, and diagramming tools.

## Workspace Layout

- `crates/plate-math` — 2D vectors, transforms, AABBs, colors, and adaptive cubic-to-quadratic Bézier conversion.
- `crates/plate-scene` — Retained scene graph, camera, styles, frames, dirty tracking, and BVH spatial index.
- `crates/plate-geometry` — Slug GPU curve/band texture packer, gradient ramp packing, and geometry atlas allocator.
- `crates/plate-webgl2` — WebGL2 renderer, GLSL ES 3.00 shaders (procedural grid, SDF primitives, Slug Bézier fills, gradients).
- `crates/plate-wasm` — `wasm-bindgen` bindings and batched command buffer bridge.
- `packages/sdk` — Publishable TypeScript SDK wrapping the WASM engine.

## Building

```bash
# Run Rust unit tests
cargo test --workspace

# Build WASM + TypeScript SDK
bun install
bun run build
```

## License

[MIT](./LICENSE)
