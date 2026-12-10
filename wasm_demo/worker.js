import { pickVariant, canThread, TsttWasm } from './tstt-wasm.js';

const CACHE_NAME = 'arbo-tstt-id-v1';
const SAMPLE_RATE = 16000;
const LONG_AUDIO_SEC = 30;
const CHUNK_TARGET_SEC = 20;
const CHUNK_SEARCH_SEC = 3;
const MIN_TAIL_SEC = 2;

const state = {
  eng: null,
  variant: null,
  threads: 1,
  threaded: false,
  modelName: '',
  modelBytes: 0,
};

function heapMb(eng) {
  if (!eng) return 0;
  return eng.memory_bytes().heap / (1024 * 1024);
}

async function fetchWasm(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Failed to fetch ${url} (${res.status})`);
  return res.arrayBuffer();
}

async function createEngine(useThreads) {
  const variant = pickVariant();
  if (!variant) {
    throw new Error('This browser does not support WebAssembly SIMD128.');
  }
  const threaded = Boolean(useThreads && canThread());
  const wasmUrl = new URL(
    `./wasm/tstt-lib-${variant}${threaded ? '-mt' : ''}.wasm`,
    import.meta.url,
  );
  const wasmBytes = await fetchWasm(wasmUrl);
  const wantThreads = threaded
    ? Math.min(4, Math.max(1, navigator.hardwareConcurrency || 4))
    : 1;
  const opts = {
    threads: wantThreads,
    log: (msg) => self.postMessage({ type: 'log', text: msg }),
  };
  if (threaded) {
    opts.newWorker = () => new Worker(new URL('./tstt-thread.js', import.meta.url), { type: 'module' });
  }
  const eng = await TsttWasm.create(wasmBytes, opts);
  state.eng = eng;
  state.variant = variant;
  state.threads = wantThreads;
  state.threaded = threaded;
  return eng;
}

async function ensureEngine() {
  if (state.eng) return state.eng;
  if (canThread()) {
    try {
      return await createEngine(true);
    } catch (err) {
      self.postMessage({
        type: 'log',
        text: `Multi-threaded WASM init failed, falling back to single-thread: ${err.message || err}`,
      });
    }
  }
  return createEngine(false);
}

async function fetchModelWithProgress(url) {
  const absUrl = new URL(url, self.location.href).href;
  let cache = null;
  if (typeof caches !== 'undefined') {
    try {
      cache = await caches.open(CACHE_NAME);
      const hit = await cache.match(absUrl);
      if (hit) {
        const buf = await hit.arrayBuffer();
        const bytes = new Uint8Array(buf);
        self.postMessage({
          type: 'progress',
          phase: 'cached',
          loaded: bytes.byteLength,
          total: bytes.byteLength,
          percent: 100,
        });
        return { bytes, cached: true };
      }
    } catch (_) {
      cache = null;
    }
  }

  const res = await fetch(absUrl);
  if (!res.ok) throw new Error(`Model download failed (${res.status}): ${url}`);
  const total = Number(res.headers.get('content-length') || 0);

  let bytes;
  if (res.body && typeof res.body.getReader === 'function') {
    const reader = res.body.getReader();
    const chunks = [];
    let loaded = 0;
    let lastEmit = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      loaded += value.byteLength;
      const now = performance.now();
      if (now - lastEmit >= 50 || (total > 0 && loaded >= total)) {
        lastEmit = now;
        self.postMessage({
          type: 'progress',
          phase: 'download',
          loaded,
          total,
          percent: total > 0 ? Math.min(100, Math.round((loaded / total) * 100)) : 0,
        });
      }
    }
    bytes = new Uint8Array(loaded);
    let offset = 0;
    for (const chunk of chunks) {
      bytes.set(chunk, offset);
      offset += chunk.byteLength;
    }
  } else {
    const buf = await res.arrayBuffer();
    bytes = new Uint8Array(buf);
    self.postMessage({
      type: 'progress',
      phase: 'download',
      loaded: bytes.byteLength,
      total: bytes.byteLength,
      percent: 100,
    });
  }

  if (cache) {
    try {
      await cache.put(
        absUrl,
        new Response(bytes, {
          status: 200,
          headers: {
            'Content-Type': 'application/octet-stream',
            'Content-Length': String(bytes.byteLength),
          },
        }),
      );
    } catch (_) {
      // Cache quota or opaque origin; model is still usable in memory.
    }
  }

  return { bytes, cached: false };
}

async function loadModelBytes(rawBytes, name, cached) {
  const bytes = rawBytes instanceof Uint8Array ? rawBytes : new Uint8Array(rawBytes);
  let eng = await ensureEngine();

  self.postMessage({
    type: 'progress',
    phase: 'loading',
    loaded: bytes.byteLength,
    total: bytes.byteLength,
    percent: 100,
  });

  let info;
  try {
    info = await eng.loadAsync(bytes);
  } catch (err) {
    if (!state.threaded) throw err;
    self.postMessage({
      type: 'log',
      text: `Threaded model load failed, retrying single-thread: ${err.message || err}`,
    });
    eng.destroy();
    state.eng = null;
    eng = await createEngine(false);
    info = await eng.loadAsync(bytes);
  }

  state.threads = eng.threads();
  state.modelName = name;
  state.modelBytes = bytes.byteLength;

  self.postMessage({
    type: 'loaded',
    name,
    bytes: bytes.byteLength,
    cached: Boolean(cached),
    variant: state.variant,
    threads: state.threads,
    info,
    heap_mb: heapMb(eng),
  });
}

function findSilenceSplit(pcm, targetIdx, minIdx, maxIdx) {
  const win = 320; // 20 ms at 16 kHz
  const hop = 160; // 10 ms hop
  const lo = Math.max(minIdx, 0);
  const hi = Math.min(maxIdx, pcm.length - win);
  if (hi <= lo) return targetIdx;

  let bestPos = targetIdx;
  let bestEnergy = Infinity;
  for (let pos = lo; pos <= hi; pos += hop) {
    let sum = 0;
    for (let i = 0; i < win; i++) {
      const s = pcm[pos + i];
      sum += s * s;
    }
    if (sum < bestEnergy) {
      bestEnergy = sum;
      bestPos = pos + (win >> 1);
    }
  }
  return bestPos;
}

function splitLongPcm(pcm) {
  const longLimit = LONG_AUDIO_SEC * SAMPLE_RATE;
  if (pcm.length <= longLimit) return [pcm];

  const targetLen = CHUNK_TARGET_SEC * SAMPLE_RATE;
  const searchRadius = CHUNK_SEARCH_SEC * SAMPLE_RATE;
  const minTail = MIN_TAIL_SEC * SAMPLE_RATE;
  const chunks = [];
  let start = 0;

  while (start < pcm.length) {
    const remaining = pcm.length - start;
    if (remaining <= targetLen + searchRadius) {
      chunks.push(pcm.subarray(start));
      break;
    }
    const target = start + targetLen;
    const minIdx = Math.max(start + minTail, target - searchRadius);
    const maxIdx = Math.min(pcm.length - minTail, target + searchRadius);
    const cut = findSilenceSplit(pcm, target, minIdx, maxIdx);
    chunks.push(pcm.subarray(start, cut));
    start = cut;
  }

  return chunks;
}

function handleTranscribe({ pcm, request_id, live }) {
  const eng = state.eng;
  if (!eng || !eng.model) {
    throw new Error('Model is not loaded yet.');
  }
  const samples = pcm instanceof Float32Array ? pcm : new Float32Array(pcm);
  const audioSec = samples.length / SAMPLE_RATE;

  if (samples.length === 0) {
    self.postMessage({
      type: 'result',
      text: '',
      elapsed_ms: 0,
      audio_sec: 0,
      rtf: 0,
      xrt: 0,
      threads: eng.threads(),
      variant: state.variant,
      heap_mb: heapMb(eng),
      live: Boolean(live),
      request_id,
    });
    return;
  }

  const t0 = performance.now();
  const chunks = splitLongPcm(samples);
  let text = '';

  if (chunks.length === 1) {
    text = eng.transcribe(chunks[0]).trim();
  } else {
    const parts = [];
    for (let i = 0; i < chunks.length; i++) {
      const part = eng.transcribe(chunks[i]).trim();
      if (part) parts.push(part);
      text = parts.join(' ');
      self.postMessage({
        type: 'partial',
        text,
        chunk_index: i + 1,
        chunk_total: chunks.length,
        elapsed_ms: performance.now() - t0,
        request_id,
        live: Boolean(live),
      });
    }
  }

  const elapsedMs = performance.now() - t0;
  const elapsedSec = elapsedMs / 1000;
  const rtf = audioSec > 0 ? elapsedSec / audioSec : 0;
  const xrt = elapsedSec > 0 ? audioSec / elapsedSec : 0;

  self.postMessage({
    type: 'result',
    text,
    elapsed_ms: elapsedMs,
    audio_sec: audioSec,
    rtf,
    xrt,
    threads: eng.threads(),
    variant: state.variant,
    heap_mb: heapMb(eng),
    live: Boolean(live),
    request_id,
  });
}

self.onmessage = async (event) => {
  const msg = event.data || {};
  try {
    if (msg.type === 'init') {
      await ensureEngine();
      self.postMessage({
        type: 'engine_ready',
        variant: state.variant,
        threads: state.threads,
        threaded: state.threaded,
        crossOriginIsolated: Boolean(self.crossOriginIsolated),
      });
    } else if (msg.type === 'load_url') {
      const url = msg.url || './arbo-tstt-id-tiny.q8.tstt';
      const name = msg.name || url.split('/').pop() || 'model.tstt';
      const { bytes, cached } = await fetchModelWithProgress(url);
      await loadModelBytes(bytes, name, cached);
    } else if (msg.type === 'load_bytes') {
      const name = msg.name || 'local-model.tstt';
      await loadModelBytes(msg.bytes, name, false);
    } else if (msg.type === 'transcribe') {
      handleTranscribe(msg);
    }
  } catch (err) {
    self.postMessage({
      type: 'error',
      message: (err && err.message) || String(err),
      request_id: msg.request_id,
    });
  }
};
