/* Run from the repository root after building the wasm bridge:
 * node tools/dev-preview/wasm/tests/worker.cjs [absolute-module-path]
 * Uses the actual compiled module; no model or image files are required.
 */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const { webcrypto } = require('node:crypto');
const path = require('node:path');
const modulePath = process.argv[2] || path.resolve('tools/dev-preview/wasm/target/wasm32-unknown-unknown/release/paramend_preview_wasm.wasm');
const moduleBytes = fs.readFileSync(modulePath);
const replies = new Map();
const waiting = new Map();
const context = vm.createContext({
  ArrayBuffer, Uint8Array, WebAssembly, TextEncoder, TextDecoder, performance,
  crypto: webcrypto,
  fetch: async (url) => ({
    ok: url !== 'missing', status: 404,
    arrayBuffer: async () => url === 'unexpected-import'
      ? new Uint8Array([0,97,115,109,1,0,0,0,1,4,1,96,0,0,2,9,1,3,101,110,118,1,120,0,0]).buffer
      : moduleBytes.buffer.slice(moduleBytes.byteOffset, moduleBytes.byteOffset + moduleBytes.byteLength),
  }),
  self: {
    postMessage: (reply) => {
      replies.set(reply.id, reply);
      if (waiting.has(reply.id)) waiting.get(reply.id)(reply);
    },
    addEventListener: () => {},
  },
});
vm.runInContext(fs.readFileSync('tools/dev-preview/web/worker.js', 'utf8'), context);
let id = 0;
function request(message) {
  message.id = ++id;
  const promise = new Promise((resolve) => waiting.set(message.id, resolve));
  context.self.onmessage({ data: message });
  return promise;
}
(async () => {
  let checks = 0;
  let reply = await request({ type: 'unload', slot: 0 });
  assert.equal(reply.ok, false); assert.match(reply.error, /initialize/); checks++;
  // Queue another request before asynchronous compilation has completed.
  const init = request({ type: 'init', wasmUrl: 'module' });
  const queued = request({ type: 'unload', slot: 0 });
  reply = await init;
  assert.equal(reply.ok, true); assert.ok(reply.wasm_sha256); checks++;
  assert.equal((await queued).ok, true); checks++;
  reply = await request({ type: 'unload', slot: -1 });
  assert.equal(reply.ok, false); assert.match(reply.error, /slot/); checks++;
  reply = await request({ type: 'describe', slot: 0, width: 0, height: 1, rgb: new Uint8Array(3), options: {} });
  assert.equal(reply.ok, false); assert.match(reply.error, /positive/); checks++;
  vm.runInContext('globalThis.saved = api.paramend_alloc(8)', context);
  reply = await request({ type: 'load-original', bytes: new Uint8Array(8) });
  assert.equal(reply.ok, false); assert.match(reply.error, /header|archive|magic/i); checks++;
  assert.equal(vm.runInContext('api.paramend_load_original(0, saved, 8)', context), 1);
  assert.match(vm.runInContext('readResult().error', context), /not a live/); checks++;
  assert.equal(vm.runInContext('api.paramend_alloc(64 * 1024 * 1024 + 1)', context), 0); checks++;
  reply = await request({ type: 'load-adapted', bytes: new Uint8Array(1), original: new Uint8Array(1), receipt: null });
  assert.equal(reply.ok, false); assert.match(reply.error, /receipt/); checks++;
  reply = await request({ type: 'init', wasmUrl: 'missing' });
  assert.equal(reply.ok, false); assert.match(reply.error, /fetch failed/); checks++;
  reply = await request({ type: 'init', wasmUrl: 'unexpected-import' });
  assert.equal(reply.ok, false); assert.match(reply.error, /unsupported wasm import: env.x/); checks++;
  // Failed reinitialization preserves the previous usable module.
  reply = await request({ type: 'memory' });
  assert.equal(reply.ok, true); assert.ok(reply.memory.linear_memory_bytes > 0); checks++;
  assert.equal((await request({ type: 'dispose' })).ok, true); checks++;
  // Direct ABI calls must also reject unregistered or out-of-range inputs.
  assert.equal(vm.runInContext('api.paramend_load_original(0, 1, 16)', context), 1); checks++;
  assert.match(vm.runInContext('readResult().error', context), /not a live/); checks++;
  assert.equal(vm.runInContext('const p = api.paramend_alloc(8); api.paramend_load_original(0, p, 9)', context), 1); checks++;
  assert.match(vm.runInContext('readResult().error', context), /exceeds/); checks++;
  // Every admitted unsupported import throws if called, rather than silently
  // returning a fabricated value. Its implementation is exercised via init's
  // actual import adapter in the module below.
  const originalInstantiate = WebAssembly.instantiate;
  let imports;
  WebAssembly.instantiate = async (module, supplied) => {
    imports = supplied;
    return originalInstantiate(module, supplied);
  };
  try { assert.equal((await request({ type: 'init', wasmUrl: 'module' })).ok, true); }
  finally { WebAssembly.instantiate = originalInstantiate; }
  for (const functions of Object.values(imports)) {
    for (const fn of Object.values(functions)) {
      assert.throws(fn, /unsupported wasm import invoked/); checks++;
    }
  }
  console.log(JSON.stringify({ ok: true, checks, module_path: modulePath, note: 'Node host adapter and ABI regression checks; no inference or browser claim' }));
})().catch((error) => { console.error(error); process.exitCode = 1; });
