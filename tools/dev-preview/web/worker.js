/* Paramend browser inference worker.
 * The maintained Rust compact runtime owns model arithmetic and validation.
 * Host requests are serialized because wasm initialization is asynchronous.
 */
let api = null;
let nextId = 1;
let requests = Promise.resolve();
let memoryHighWater = 0;

// These pinned, unused imports come through cubecl-common. Fail if an execution
// reaches one. An inert stub could hide a newly required runtime dependency.
const unsupportedImports = new Set([
  '__wbindgen_externref_xform__.__wbindgen_externref_statics_end',
  '__wbindgen_externref_xform__.__wbindgen_externref_table_set_null',
  '__wbindgen_externref_xform__.__wbindgen_externref_table_grow',
  '__wbindgen_placeholder__.__wbindgen_object_drop_ref',
  '__wbindgen_placeholder__.__wbindgen_describe',
  '__wbindgen_placeholder__.__wbg___wbindgen_jspi_spawn_poll_30cbea9b93b9cd24',
  '__wbindgen_placeholder__.__wbg___wbindgen_throw_4c88d8bf264fd984',
]);

function memoryObservation() {
  const bytes = api.memory.buffer.byteLength;
  memoryHighWater = Math.max(memoryHighWater, bytes);
  return {
    linear_memory_bytes: bytes,
    observed_high_water_bytes: memoryHighWater,
    note: 'WebAssembly linear memory capacity; excludes JS heap and browser overhead',
  };
}

async function init(wasmUrl) {
  const started = performance.now();
  const response = await fetch(wasmUrl, { cache: 'no-store' });
  if (!response.ok) throw new Error(`wasm fetch failed: ${response.status}`);
  const bytes = await response.arrayBuffer();
  const fetched = performance.now();
  const module = await WebAssembly.compile(bytes);
  const compiled = performance.now();
  const imports = {};
  for (const entry of WebAssembly.Module.imports(module)) {
    const key = `${entry.module}.${entry.name}`;
    if (entry.kind !== 'function' || !unsupportedImports.has(key)) {
      throw new Error(`unsupported wasm import: ${key} (${entry.kind})`);
    }
    imports[entry.module] ??= {};
    imports[entry.module][entry.name] = () => {
      throw new Error(`unsupported wasm import invoked: ${key}`);
    };
  }
  const instance = await WebAssembly.instantiate(module, imports);
  const candidate = instance.exports;
  for (const name of ['paramend_alloc', 'paramend_free', 'paramend_clear_scratch', 'paramend_result_ptr', 'paramend_result_len', 'paramend_load_original', 'paramend_load_adapted', 'paramend_describe', 'paramend_unload']) {
    if (typeof candidate[name] !== 'function') throw new Error(`missing wasm export: ${name}`);
  }
  if (!(candidate.memory instanceof WebAssembly.Memory)) throw new Error('missing wasm memory');
  const digest = await crypto.subtle.digest('SHA-256', bytes);
  if (api) api.paramend_free();
  api = candidate;
  memoryHighWater = 0;
  return {
    wasm_sha256: [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, '0')).join(''),
    wasm_bytes: bytes.byteLength,
    initialization_seconds: (performance.now() - started) / 1000,
    fetch_seconds: (fetched - started) / 1000,
    compile_seconds: (compiled - fetched) / 1000,
    imports: WebAssembly.Module.imports(module),
    import_policy: 'Known unused imports throw if invoked; unknown imports reject initialization',
    exports: WebAssembly.Module.exports(module).map((entry) => entry.name).filter((name) => name.startsWith('paramend_')),
    memory: memoryObservation(),
  };
}

function write(bytes) {
  let view;
  if (bytes instanceof ArrayBuffer) view = new Uint8Array(bytes);
  else if (ArrayBuffer.isView(bytes)) view = new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  else throw new Error('input must be an ArrayBuffer or a byte view');
  if (view.byteLength === 0) return [0, 0];
  const pointer = api.paramend_alloc(view.byteLength);
  if (!pointer) throw new Error(readResult().error || 'wasm allocation failed');
  new Uint8Array(api.memory.buffer, pointer, view.byteLength).set(view);
  return [pointer, view.byteLength];
}

function readResult() {
  const length = api.paramend_result_len();
  const pointer = api.paramend_result_ptr();
  // Copy before another allocation can grow linear memory.
  const bytes = new Uint8Array(api.memory.buffer, pointer, length).slice();
  return JSON.parse(new TextDecoder().decode(bytes));
}

function check(status, fallback) {
  const result = readResult();
  if (status !== 0 || !result.ok) throw new Error(result.error || fallback);
  return result;
}

function loadOriginal(bytes) {
  const [pointer, length] = write(bytes);
  return check(api.paramend_load_original(0, pointer, length), 'original load failed');
}

function loadAdapted(bytes, original, receipt) {
  if (typeof receipt !== 'string') throw new Error('receipt must be UTF-8 JSON text');
  const [pointer, length] = write(bytes);
  const [originalPointer, originalLength] = write(original);
  const [receiptPointer, receiptLength] = write(new TextEncoder().encode(receipt));
  return check(api.paramend_load_adapted(1, pointer, length, originalPointer, originalLength, receiptPointer, receiptLength), 'adapted load failed');
}

function describe(slot, rgb, width, height, options) {
  if (![width, height].every((value) => Number.isSafeInteger(value) && value > 0)) {
    throw new Error('image dimensions must be positive safe integers');
  }
  const [rgbPointer, rgbLength] = write(rgb);
  const [optionsPointer, optionsLength] = write(new TextEncoder().encode(JSON.stringify(options)));
  const started = performance.now();
  const status = api.paramend_describe(slot, width, height, rgbPointer, rgbLength, optionsPointer, optionsLength);
  const hostSeconds = (performance.now() - started) / 1000;
  const result = check(status, 'describe failed');
  return { result: result.result, host_seconds: hostSeconds };
}

async function handle(message) {
  const id = message?.id ?? nextId++;
  try {
    if (!message || typeof message !== 'object') throw new Error('worker message must be an object');
    if (message.type !== 'init' && !api) throw new Error('initialize the wasm runtime first');
    if (message.type === 'describe' || message.type === 'unload') {
      if (message.slot !== 0 && message.slot !== 1) throw new Error('slot must be 0 or 1');
    }
    let payload;
    const started = performance.now();
    switch (message.type) {
      case 'init': payload = await init(message.wasmUrl); break;
      case 'load-original': payload = { loaded: loadOriginal(message.bytes) }; break;
      case 'load-adapted': payload = { loaded: loadAdapted(message.bytes, message.original, message.receipt) }; break;
      case 'describe': payload = describe(message.slot, message.rgb, message.width, message.height, message.options); break;
      case 'unload': payload = check(api.paramend_unload(message.slot), 'unload failed'); break;
      case 'memory': payload = {}; break;
      case 'dispose': api.paramend_free(); payload = { disposed: true }; break;
      default: throw new Error(`unknown worker message ${message.type}`);
    }
    self.postMessage({ id, ok: true, operation_seconds: (performance.now() - started) / 1000, ...payload, memory: memoryObservation() });
  } catch (error) {
    const text = String(error?.message ?? error);
    // A Rust panic or an unexpected dependency call can leave the runtime in an
    // unknown state. Require a new module instance before another operation.
    if (error instanceof WebAssembly.RuntimeError || text.startsWith('unsupported wasm import invoked:')) api = null;
    self.postMessage({ id, ok: false, error: text, requires_init: !api });
  } finally {
    if (api) api.paramend_clear_scratch();
  }
}

self.onmessage = (event) => {
  requests = requests.then(() => handle(event.data));
};

self.addEventListener('error', (event) => {
  self.postMessage({ id: -1, ok: false, error: `worker error: ${event.message || event}` });
});
