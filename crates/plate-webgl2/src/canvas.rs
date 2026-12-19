use js_sys::Object;
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
extern "C" {
    /// An `HTMLCanvasElement` or `OffscreenCanvas`. Only has what both of them can do.
    #[wasm_bindgen(typescript_type = "HTMLCanvasElement | OffscreenCanvas")]
    pub type Canvas;

    #[wasm_bindgen(method, getter)]
    pub fn width(this: &Canvas) -> u32;

    #[wasm_bindgen(method, setter)]
    pub fn set_width(this: &Canvas, width: u32);

    #[wasm_bindgen(method, getter)]
    pub fn height(this: &Canvas) -> u32;

    #[wasm_bindgen(method, setter)]
    pub fn set_height(this: &Canvas, height: u32);

    /// Layout width in CSS pixels. `None` for an `OffscreenCanvas`, which has no layout.
    #[wasm_bindgen(method, getter, js_name = clientWidth)]
    pub fn client_width(this: &Canvas) -> Option<u32>;

    /// Layout height in CSS pixels. `None` for an `OffscreenCanvas`, which has no layout.
    #[wasm_bindgen(method, getter, js_name = clientHeight)]
    pub fn client_height(this: &Canvas) -> Option<u32>;

    #[wasm_bindgen(method, catch, js_name = getContext)]
    pub fn get_context(
        this: &Canvas,
        kind: &str,
        options: &Object,
    ) -> Result<Option<Object>, JsValue>;
}
