// `createPlateEngine` loads WASM first, so the class is only exported as a type.
export { createPlateEngine, type PlateEngine, type PlateEngineOptions } from './engine.js';
export { parseSvgPath, PathBuilder, PathCommand } from './path.js';
export { BatchBuilder, NodeFlag, Opcode, type EncodedBatch } from './protocol.js';
export * from './types.js';
