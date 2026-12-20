# Plate

Render large, interactive 2D vector scenes directly on the GPU in the browser. It pairs a retained Rust scene graph with WebGL2 shaders that evaluate Bézier curves and signed distance fields analytically per pixel, staying razor-sharp at any zoom level without MSAA.

> Available as a [TypeScript SDK](#typescript-sdk), [WebAssembly module](#webassembly), and [Rust crates](#rust-crates).

## Engine

Plate avoids per-zoom bitmap rasterization and heavy polygon tessellation. Panning and zooming update camera uniforms on the GPU, while dense static scenes are automatically backed by offscreen FBO caches.

1. **Scene.** The [retained scene graph](crates/plate-scene/src/scene.rs) stores frames, groups (with optional vector clip paths), rectangles, ellipses, cubic/quadratic paths, images, and TrueType/OpenType text with solid, linear, and radial (focal) gradients, `inside` / `center` / `outside` dashed or solid strokes, W3C blend modes, and layer blur / drop shadow effects. Transform edits update moved subtrees and refit the [BVH spatial index](crates/plate-scene/src/spatial_index.rs) incrementally for fast culling and hit-testing.
2. **Geometry.** Cubic Bézier segments split cleanly into quadratics using an [exact error bound](crates/plate-math/src/bezier.rs). The [Slug packer](crates/plate-geometry/src/slug.rs) sorts curves into horizontal and vertical bands inside `RGBA32F` / `RGBA32UI` atlases, [stroke expansion](crates/plate-geometry/src/stroke.rs) converts path strokes to closed outlines, and the [gradient atlas](crates/plate-geometry/src/gradient.rs) packs 16 premultiplied ramps per row (256k+ unique ramps in one texture).
3. **Shading.** Consecutive shapes with matching clip state draw in instanced WebGL2 batches via [draw_list.rs](crates/plate-webgl2/src/draw_list.rs):
   - **Paths** evaluate exact quadratic ray winding and analytical subpixel coverage in [slug.frag](crates/plate-webgl2/src/shaders/slug.frag) (`nonzero` and `evenodd`), with shader-masked one-sided strokes.
   - **Rects, ellipses, and frames** evaluate exact signed distance fields in [sdf.frag](crates/plate-webgl2/src/shaders/sdf.frag), including 4 independent CSS-fitted corner radii, miter/round/bevel joins, and procedural checkerboards.
4. **Compositing.** Frames and groups below full opacity, arbitrary vector clip paths, non-normal W3C blend modes ([blend.frag](crates/plate-webgl2/src/shaders/blend.frag)), and separable Gaussian blur / drop shadow filters ([blur.frag](crates/plate-webgl2/src/shaders/blur.frag)) draw into pooled [scratch buffers](crates/plate-webgl2/src/scratch.rs). Plain containers with a single visible item skip the buffer.
5. **Caching.** Dense views (`>= 1,500` visible shapes, or paths covering the viewport `>= 2.5` times) bake into an offscreen [layer cache](crates/plate-webgl2/src/cache_fbo.rs) so panning blits in 1 draw call. While dragging or editing active nodes, a [3-layer sandwich cache](crates/plate-webgl2/src/sandwich.rs) freezes static geometry below and above the active selection so dragging inside a 90k+ shape canvas runs in ~4 draw calls with exact z-order.

See [docs/architecture.md](docs/architecture.md) for atlas layouts, shader contracts, and the binary command protocol.

## Capabilities

| Area | Supported |
| --- | --- |
| **Primitives** | Clipping `Frame` (corner radii, checkerboard), `Group` (isolated opacity, arbitrary vector `clipPath`), `Image` (UV crop, smooth or pixelated), `Rect` (4 independent corner radii), `Ellipse`, `Path` (lines, quadratic & cubic Béziers, holes), `Text` (TrueType/OpenType GPU Slug glyphs, kerning, word wrap, alignment) |
| **Fills** | Solid RGBA, linear gradients, radial gradients with focal point and `gradientTransform`, `nonzero` and `evenodd` fill rules |
| **Strokes** | `center`, `inside`, and `outside` alignment; `miter`, `round`, and `bevel` joins; `butt`, `round`, and `square` caps; SVG `dashArray` and `dashOffset` on every shape |
| **Compositing & effects** | All 16 W3C blend modes (`multiply`, `screen`, `overlay`, `hue`, `luminosity`, etc.), `layer-blur`, `drop-shadow` (with offset, blur, and spread), and nested antialiased vector `clipPath` masking |
| **Camera & queries** | Screen/world transforms, zoom-at-cursor, `fitScene`, frustum culling, exact SDF/winding `hitTest` and `hitTestAll` with stroke tolerance, marquee `queryRect` |
| **Output** | `HTMLCanvasElement` or `OffscreenCanvas`, straight RGBA `readPixels` |
| **Scale & editing** | Batched binary WASM command buffer, incremental `setTransform`, offscreen FBO layer cache (`setInteractive`), 3-layer drag cache (`setActiveNodes`) |

## Workspace

| Path | Role |
| --- | --- |
| [crates/plate-math](crates/plate-math/src/lib.rs) | `Vec2`, `Affine2D`, `Aabb`, `Color`, Bézier subdivision, and Slug root solver |
| [crates/plate-scene](crates/plate-scene/src/lib.rs) | Retained scene graph, camera, styles, SDF math, and incremental BVH index |
| [crates/plate-geometry](crates/plate-geometry/src/lib.rs) | Slug curve/band atlas packer, 16-column gradient atlas, and stroke expander |
| [crates/plate-webgl2](crates/plate-webgl2/src/lib.rs) | Instanced WebGL2 renderer, GLSL ES 3.00 shaders, layer cache, and drag sandwich |
| [crates/plate-wasm](crates/plate-wasm/src/lib.rs) | `wasm-bindgen` engine wrapper and 4-byte-aligned binary command protocol |
| [packages/sdk](packages/sdk/README.md) | `@aikhe/plate`, the zero-dependency TypeScript SDK with `PathBuilder`, `parseSvgPath`, and `BatchBuilder` |

## Interfaces

### TypeScript SDK

```sh
npm install @aikhe/plate
```

```ts
import { Affine2D, createPlateEngine, parseSvgPath } from '@aikhe/plate';

const engine = await createPlateEngine(document.querySelector('canvas')!, {
  background: '#f4f4f4',
  grid: { spacing: 20 },
});

engine.batch((batch) => {
  batch.upsertRect(1, {
    width: 200,
    height: 120,
    cornerRadius: [40, 8, 40, 8],
    fill: '#0af',
    stroke: { paint: '#000', width: 4, position: 'inside' },
  });
  batch.upsertPath(2, {
    path: parseSvgPath('M0 0H60V60H0Z M20 20H40V40H20Z', 'evenodd'),
    transform: Affine2D.translate(240, 30),
    fill: '#f50',
  });
});

engine.fitScene();
engine.render();
```

Full SDK reference: [packages/sdk/README.md](packages/sdk/README.md)

### WebAssembly

Build the release `.wasm` module and JS glue into `packages/sdk/wasm`:

```sh
bun run build:wasm
```

The [WASM bindings](crates/plate-wasm/src/lib.rs) expose `PlateWasmEngine` and the batched [binary command buffer](crates/plate-wasm/src/protocol.rs) (`apply_commands`) for pushing tens of thousands of shapes across the JS/WASM boundary in a single call.

### Rust crates

The core math, scene graph, and geometry crates have no browser dependency and run natively on any target:

```rust
use plate_math::{Color, Vec2};
use plate_scene::{PathBuilder, Scene, SceneNode, Shape};

let mut scene = Scene::new();
let path = PathBuilder::new()
    .move_to(Vec2::ZERO)
    .line_to(Vec2::new(100.0, 0.0))
    .line_to(Vec2::new(50.0, 80.0))
    .close()
    .build();
let id = scene.insert(SceneNode {
    fill: Some(Color::from_hex("#00aaff").unwrap().into()),
    ..SceneNode::new(Shape::Path(path))
});
assert_eq!(scene.hit_test(Vec2::new(50.0, 30.0)), Some(id));
```

## Building & testing

Requires Rust (`wasm32-unknown-unknown` target), `wasm-pack`, and Bun.

```sh
# Rust unit tests, clippy, and wasm32 target check
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo check -p plate-wasm --target wasm32-unknown-unknown

# Build WASM + TypeScript SDK and run SDK tests
bun install
bun run build
bun run --cwd packages/sdk test
```

## Feedback & Bug Reports

Found a rendering artifact, shader edge case, or performance regression? [Open an issue](https://github.com/aikhe/plate/issues/new) with your browser, GPU, and a minimal scene or SVG reproduction.

## License

[MIT](LICENSE)
