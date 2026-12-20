# Plate Architecture

This document summarizes the GPU data layouts, rendering passes, and caching strategy implemented across the workspace.

## 1. Scene & Incremental Spatial Index

- **Monotonic IDs:** `NodeId(u64)` is never reused (`0` is reserved for "no node"). JS callers supply positive safe integers (`<= 2^53 - 1`).
- **Coordinate conventions:** `Frame`, `Rect`, and `Image` occupy `[0..width, 0..height]` in local space; `Ellipse` is centered at `(0, 0)` with radii `(rx, ry)`; `Camera` `(x, y)` is the world point at the viewport's top-left in CSS pixels.
- **Incremental transforms:** Calling `Scene::set_transform` on an already-laid-out scene updates only the moved node's subtree and refits its leaf/ancestor AABBs in [spatial_index.rs](../crates/plate-scene/src/spatial_index.rs) without rebuilding the full layout or BVH.
- **Hit tolerance:** `Scene::hit_test_all` queries the BVH with a box as wide as the tolerance, then tests each candidate exactly. A stroke is hit if the point is on it, or within the tolerance of its middle, measured in world units so that scaled nodes are no harder to pick.

## 2. GPU Texture Atlases

All three data textures are `4096` texels wide (`ATLAS_WIDTH` / `GRADIENT_ATLAS_WIDTH`), padded to full rows, and uploaded incrementally via `texSubImage2D` in [gl.rs](../crates/plate-webgl2/src/gl.rs):

| Texture | Format | Layout |
| --- | --- | --- |
| `u_curves` | `RGBA32F` | 2 consecutive texels per quadratic Bézier: `[p0.x, p0.y, p1.x, p1.y]` and `[p2.x, p2.y, 0, 0]` (2,048 curves per row). |
| `u_bands` | `RGBA32UI` | Per shape: `h_bands` horizontal band headers (`[count, list_offset]`), `v_bands` vertical band headers, then `[curve_x, curve_y]` entries sorted by descending `max_x` / `max_y` for early-out. |
| `u_gradients` | `RGBA8` | Premultiplied 256-texel ramps packed **16 per row** (`col = idx % 16`, `row = idx / 16`), supporting 262k+ unique ramps on a 16K GPU. Identical ramps deduplicate to the same index. |

## 3. Shaders & Premultiplied Blending

All passes blend with `gl.blendFunc(ONE, ONE_MINUS_SRC_ALPHA)` over premultiplied colors:

- **Grid** ([grid.frag](../crates/plate-webgl2/src/shaders/grid.frag)): Procedural zoom-adaptive dot or line grid that smoothly fades between subdivision levels.
- **SDF** ([sdf.frag](../crates/plate-webgl2/src/shaders/sdf.frag)): Instanced frames (including procedural checkerboards), rects (arbitrary CSS-fitted 4-corner radii), and ellipses with fill and `inside`/`center`/`outside` stroke in one instance.
- **Slug** ([slug.frag](../crates/plate-webgl2/src/shaders/slug.frag)): Instanced path fills (`nonzero` / `evenodd`) and expanded strokes using the numerically safe quadratic root solver ported from [bezier.rs](../crates/plate-math/src/bezier.rs). One-sided path strokes mask analytically against fill coverage in the shader.
- **Image** ([image.frag](../crates/plate-webgl2/src/shaders/image.frag)): Instanced quads, batched by texture, with a UV crop and analytic edges. Textures are premultiplied on upload and mipmapped. Pixelated images fetch single texels instead of filtering.
- **Mask** ([mask.frag](../crates/plate-webgl2/src/shaders/mask.frag)): Stencil mask for rotated and rounded clipping frames (square, axis-aligned frames use `gl.scissor`). Stencil edges are not antialiased.
- **Blit** ([blit.frag](../crates/plate-webgl2/src/shaders/blit.frag)): Copies layers to the screen, and faded groups to what is below them.

### Dashed strokes

[dash.rs](../crates/plate-scene/src/dash.rs) cuts every subpath by its exact arc length, and [stroke.rs](../crates/plate-geometry/src/stroke.rs) then expands each dash like an open path, so caps, joins, and stroke positions need no special cases in the shaders. Hit tests walk the same dashes. A distance field does not tell how far along an outline a pixel is, so dashed rects, ellipses, and frame borders are drawn as paths. Solid ones stay on the SDF shader.

### Isolated opacity

A `Frame` or `Group` with an opacity between 0 and 1 fades as a whole. [draw_list.rs](../crates/plate-webgl2/src/draw_list.rs) wraps its content in `PushGroup` and `PopGroup`, and the renderer draws what is between them into a buffer from [scratch.rs](../crates/plate-webgl2/src/scratch.rs), then copies that back with the group's opacity. Groups with fewer than two visible items are resolved while building the list, so they cost no buffer and do not split batches.

Scratch buffers show the same view as their target, so clips and cameras need no special cases. Only the group's bounds are cleared and copied. There is one buffer per nesting level, freed when a frame does not need it.

### Pixel readback

Browsers may clear the drawing buffer between frames (`preserveDrawingBuffer` is off), so `WebGl2Renderer::read_pixels` always draws a frame first. [readback.rs](../crates/plate-webgl2/src/readback.rs) reads only the part that is on the canvas, flips its rows, and turns premultiplied colors into straight ones.

## 4. Caching Layers

- **Viewport & whole-scene FBO cache** ([cache_fbo.rs](../crates/plate-webgl2/src/cache_fbo.rs)): Activates when `>= 1,500` shapes are visible, or when the bounds of visible paths cover the viewport `>= 2.5` times, since every Slug fragment walks curves. Uploading or removing an image refills it. Caches the whole scene when it fits inside `3072 px`, or a viewport runway otherwise, keeping a low-res whole-scene fallback so fast pans past the runway never flash blank space. `setInteractive(true)` blits smoothly during continuous zoom and snaps crisp when `setInteractive(false)` settles.
- **3-layer drag sandwich** ([sandwich.rs](../crates/plate-webgl2/src/sandwich.rs)): When `setActiveNodes` is non-empty on a dense scene, static nodes below and above the active selection bake once into `below` and `above` FBOs. Small active sets render live between them; dense active subtrees (like dragging an entire artboard frame) bake once into a `moving` FBO and blit with the live offset. Faded groups around an active node are never split between copies, so all of their content renders live with it.

## 5. Binary Command Buffer

`PlateWasmEngine::apply_commands` ([protocol.rs](../crates/plate-wasm/src/protocol.rs)) consumes a single little-endian, 4-byte-aligned byte stream built by `BatchBuilder` in `@aikhe/plate` ([protocol.ts](../packages/sdk/src/protocol.ts)). The entire batch is validated before mutating the scene, so malformed input throws without partial writes.
