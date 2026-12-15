/* ===================================================================
   Crowd Behavior Analysis — inference.js
   Runs the CNN-LSTM model in the browser with TensorFlow.js and returns
   the same JSON shape as the Flask /predict endpoint in app.py, so
   script.js does not care where the result came from.

   Mirrors app.py:
     - frames are resized to 112x112 with OpenCV's INTER_LINEAR arithmetic
       (see makeCv2Resizer), kept in BGR channel order and scaled to [0, 1]
       (x / 255), no mean/std normalisation (OpenCV gives BGR; a canvas
       gives RGB, so R and B are swapped here)
     - windows of 16 frames, a new window every 8 frames
     - argmax per window, majority vote (ties go to the class seen first,
       like collections.Counter.most_common), all 4 classes in the summary,
       window_details capped at 50 with a truncated flag
     - fewer than 16 frames gives the same error text as the server

   One intended difference: the server keeps every round(native_fps / 8)-th
   frame, but a browser cannot read a file's native frame rate, so this
   samples by time at exactly 8 frames per second (one frame every 1/8 s).
   For a 30 fps clip the server keeps every 4th frame (7.5 per second), so
   frame counts and window boundaries can differ slightly.
   =================================================================== */

(() => {
  'use strict';

  const SEQUENCE_LENGTH    = 16;
  const STRIDE             = 8;
  const TARGET_FPS         = 8;
  const IMG_SIZE           = 112;
  const CLASSES            = ['normal', 'panic', 'aggressive', 'idle'];
  const MAX_WINDOW_DETAILS = 50;

  const MODEL_URL = 'model/model.json';
  const TFJS_VERSION = '4.22.0';   // must match the <script> tags and the converter that wrote model.json
  const WASM_PATH = `https://cdn.jsdelivr.net/npm/@tensorflow/tfjs-backend-wasm@${TFJS_VERSION}/dist/`;

  const DECODE_ERROR  = "This browser can't read this file. Try MP4 (H.264) or WebM.";
  const RUNTIME_ERROR = 'The model runtime did not load. Check your connection and reload the page.';
  const MODEL_ERROR   = 'The model could not be loaded. Check your connection and try again.';

  const FRAME_BYTES = IMG_SIZE * IMG_SIZE * 3;
  const SEEK_EPS    = 1e-4;        // land just inside the frame shown at time t, never on the one before
  const LOAD_TIMEOUT_MS = 20000;
  const SEEK_TIMEOUT_MS = 20000;

  // x / 255 in float32, the same values numpy gives for frame.astype(np.float32) / 255.0
  const LUT = new Float32Array(256);
  for (let i = 0; i < 256; i++) LUT[i] = i / 255;

  class DecodeError extends Error {}

  /* ─── Backend + model (loaded once, shared by every analysis) ─── */
  let modelPromise = null;
  let backendName = null;

  async function initBackend() {
    if (typeof tf === 'undefined') throw new Error(RUNTIME_ERROR);

    // WebGL only when it can render float32 textures; half-float GPUs would
    // drift from the server's numbers, so they use WASM instead.
    try {
      if (await tf.setBackend('webgl')) {
        await tf.ready();
        if (tf.env().getBool('WEBGL_RENDER_FLOAT32_ENABLED')) return 'webgl';
      }
    } catch (_) { /* fall through */ }

    try {
      if (tf.wasm && typeof tf.wasm.setWasmPaths === 'function') {
        tf.wasm.setWasmPaths(WASM_PATH);
        if (await tf.setBackend('wasm')) {
          await tf.ready();
          return 'wasm';
        }
      }
    } catch (_) { /* fall through */ }

    await tf.setBackend('cpu');
    await tf.ready();
    return 'cpu';
  }

  function loadModel() {
    if (!modelPromise) {
      modelPromise = (async () => {
        backendName = await initBackend();
        let model;
        try {
          model = await tf.loadLayersModel(MODEL_URL);
        } catch (err) {
          throw new Error(MODEL_ERROR);
        }
        // Warm-up run so the first real window is not slowed by shader compilation.
        const warm = tf.tidy(() => model.predict(tf.zeros([1, SEQUENCE_LENGTH, IMG_SIZE, IMG_SIZE, 3])));
        await warm.data();
        warm.dispose();
        return model;
      })();
      // Let a later call retry after a failure (e.g. the network was down).
      modelPromise.catch(() => { modelPromise = null; });
    }
    return modelPromise;
  }

  /* ─── Small helpers ─── */

  // Wait for one of `okEvents`; reject on any of `failEvents` or after `ms`.
  function waitFor(target, okEvents, failEvents, ms, makeError) {
    return new Promise((resolve, reject) => {
      const cleanup = () => {
        clearTimeout(timer);
        okEvents.forEach((e) => target.removeEventListener(e, onOk));
        failEvents.forEach((e) => target.removeEventListener(e, onFail));
      };
      const onOk = () => { cleanup(); resolve(); };
      const onFail = () => { cleanup(); reject(makeError()); };
      const timer = setTimeout(onFail, ms);
      okEvents.forEach((e) => target.addEventListener(e, onOk));
      failEvents.forEach((e) => target.addEventListener(e, onFail));
    });
  }

  const decodeError = () => new DecodeError(DECODE_ERROR);

  async function seekTo(video, t) {
    const done = waitFor(video, ['seeked'], ['error'], SEEK_TIMEOUT_MS, decodeError);
    video.currentTime = t;
    await done;
  }

  // Python's round(x, 4) for the float32-derived values the model returns:
  // nearest 4-decimal value, exact ties (odd multiples of 1/32) to even.
  function round4(x) {
    const x32 = x * 32;                       // exact in binary floating point
    if (Number.isInteger(x32) && Math.abs(x32 % 2) === 1) {
      let n = Math.floor(x32 * 312.5);        // x * 10000, rounded down from an exact .5
      if (n % 2 !== 0) n += 1;
      return n / 10000;
    }
    return Number(x.toFixed(4));
  }

  function argmax(arr) {
    let best = 0;
    for (let i = 1; i < arr.length; i++) if (arr[i] > arr[best]) best = i;
    return best;   // first index on ties, like np.argmax
  }

  /* ─── Resize: OpenCV's cv2.resize(frame, (112, 112)) (INTER_LINEAR) ───
     A canvas cannot reproduce it: drawing a video into a 112x112 canvas
     filters differently, so the frame is drawn at its own size and the
     bilinear step is done here with OpenCV's fixed-point arithmetic for
     8-bit images. Checked against cv2.resize: bit-exact for every source
     at least 112 px tall that was tested (up to 7680x4320); sources
     shorter than 112 px can differ by 1 level on edge rows. */

  const COEF_SCALE = 2048;   // INTER_RESIZE_COEF_SCALE

  function roundHalfEven(x) {
    const f = Math.floor(x);
    const d = x - f;
    if (d > 0.5) return f + 1;
    if (d < 0.5) return f;
    return f % 2 === 0 ? f : f + 1;
  }

  // Source offsets and weights per output pixel, in float32 like OpenCV.
  function linearCoeffs(srcSize, dstSize) {
    const scale = srcSize / dstSize;
    const ofs = new Int32Array(dstSize);
    const a0 = new Int32Array(dstSize);
    const a1 = new Int32Array(dstSize);
    let edgeFrom = dstSize;          // first output index that only reads the last source pixel
    for (let d = 0; d < dstSize; d++) {
      let f = Math.fround((d + 0.5) * scale - 0.5);
      let s = Math.floor(f);
      f = Math.fround(f - s);
      if (s < 0) { f = 0; s = 0; }
      if (s + 1 >= srcSize) {
        edgeFrom = Math.min(edgeFrom, d);
        if (s >= srcSize - 1) { f = 0; s = srcSize - 1; }
      }
      ofs[d] = s;
      a0[d] = roundHalfEven(Math.fround(1 - f) * COEF_SCALE);
      a1[d] = roundHalfEven(f * COEF_SCALE);
    }
    return { ofs, a0, a1, edgeFrom };
  }

  function makeCv2Resizer(srcW, srcH) {
    const canvas = document.createElement('canvas');
    canvas.width = srcW;
    canvas.height = srcH;
    const ctx = canvas.getContext('2d', { willReadFrequently: true, alpha: false });
    if (!ctx) return null;
    ctx.imageSmoothingEnabled = false;

    const X = linearCoeffs(srcW, IMG_SIZE);
    const Y = linearCoeffs(srcH, IMG_SIZE);
    const yRow0 = new Int32Array(IMG_SIZE);
    const yRow1 = new Int32Array(IMG_SIZE);
    for (let d = 0; d < IMG_SIZE; d++) {
      yRow0[d] = Math.min(Math.max(Y.ofs[d], 0), srcH - 1);
      yRow1[d] = Math.min(Math.max(Y.ofs[d] + 1, 0), srcH - 1);
    }
    const ROW = IMG_SIZE * 3;
    const rowCache = new Map();

    // Horizontal pass for one source row, in BGR order: S[sx] * a0 + S[sx + 1] * a1.
    function hRow(y) {
      let out = rowCache.get(y);
      if (out) return out;
      out = new Int32Array(ROW);
      const px = ctx.getImageData(0, y, srcW, 1).data;     // RGBA
      for (let dx = 0; dx < IMG_SIZE; dx++) {
        const s0 = X.ofs[dx] * 4;
        const o = dx * 3;
        if (dx < X.edgeFrom) {
          const s1 = s0 + 4;
          const w0 = X.a0[dx];
          const w1 = X.a1[dx];
          out[o]     = px[s0 + 2] * w0 + px[s1 + 2] * w1;   // B
          out[o + 1] = px[s0 + 1] * w0 + px[s1 + 1] * w1;   // G
          out[o + 2] = px[s0]     * w0 + px[s1]     * w1;   // R
        } else {
          out[o]     = px[s0 + 2] * COEF_SCALE;
          out[o + 1] = px[s0 + 1] * COEF_SCALE;
          out[o + 2] = px[s0]     * COEF_SCALE;
        }
      }
      rowCache.set(y, out);
      return out;
    }

    // Draw the current video frame and write 112x112 BGR uint8 into dst at offset.
    return function resizeInto(video, dst, offset) {
      ctx.drawImage(video, 0, 0, srcW, srcH);
      rowCache.clear();
      for (let dy = 0; dy < IMG_SIZE; dy++) {
        const r0 = hRow(yRow0[dy]);
        const r1 = hRow(yRow1[dy]);
        const b0 = Y.a0[dy];
        const b1 = Y.a1[dy];
        const o = offset + dy * ROW;
        for (let i = 0; i < ROW; i++) {
          // OpenCV's vectorised vertical step for 8-bit output
          const v = (((b0 * (r0[i] >> 4)) >> 16) + ((b1 * (r1[i] >> 4)) >> 16) + 2) >> 2;
          dst[o + i] = v < 0 ? 0 : (v > 255 ? 255 : v);
        }
      }
      rowCache.clear();
    };
  }

  // Fallback for frames too large for a canvas (above ~16.7 MP, the iOS limit):
  // draw straight into 112x112. Nearest-neighbour was the closer of the canvas modes.
  function makeCanvasResizer(smoothing) {
    const canvas = document.createElement('canvas');
    canvas.width = IMG_SIZE;
    canvas.height = IMG_SIZE;
    const ctx = canvas.getContext('2d', { willReadFrequently: true, alpha: false });
    ctx.imageSmoothingEnabled = smoothing === 'on';
    if (smoothing === 'on') ctx.imageSmoothingQuality = 'high';
    return function resizeInto(video, dst, offset) {
      ctx.drawImage(video, 0, 0, IMG_SIZE, IMG_SIZE);
      const rgba = ctx.getImageData(0, 0, IMG_SIZE, IMG_SIZE).data;
      for (let p = 0, q = offset; p < rgba.length; p += 4, q += 3) {
        dst[q]     = rgba[p + 2];   // B
        dst[q + 1] = rgba[p + 1];   // G
        dst[q + 2] = rgba[p];       // R
      }
    };
  }

  const MAX_CANVAS_PIXELS = 4096 * 4096;

  function makeResizer(video, mode) {
    const w = video.videoWidth;
    const h = video.videoHeight;
    if (mode === 'canvas-off') return makeCanvasResizer('off');
    if (mode === 'canvas-on') return makeCanvasResizer('on');
    if (w * h <= MAX_CANVAS_PIXELS) {
      const r = makeCv2Resizer(w, h);
      if (r) return r;
    }
    return makeCanvasResizer('off');
  }

  /* ─── Video decoding ─── */

  async function openVideo(file) {
    const video = document.createElement('video');
    video.muted = true;
    video.playsInline = true;
    video.preload = 'auto';
    video.setAttribute('aria-hidden', 'true');
    video.tabIndex = -1;
    Object.assign(video.style, {
      position: 'fixed', left: '0', top: '0', width: '1px', height: '1px',
      opacity: '0', pointerEvents: 'none', zIndex: '-1',
    });
    const url = URL.createObjectURL(file);
    const close = () => {
      video.removeAttribute('src');
      video.load();
      video.remove();
      URL.revokeObjectURL(url);
    };
    document.body.appendChild(video);

    try {
      const loaded = waitFor(video, ['loadeddata'], ['error'], LOAD_TIMEOUT_MS, decodeError);
      video.src = url;
      await loaded;
      if (!video.videoWidth || !video.videoHeight) throw decodeError();

      // Some WebM files (e.g. from MediaRecorder) report an infinite duration
      // until the end has been seen.
      if (!Number.isFinite(video.duration)) {
        await seekTo(video, 1e9);
        await seekTo(video, 0);
      }
      if (!Number.isFinite(video.duration) || video.duration <= 0) throw decodeError();
    } catch (err) {
      close();
      throw err;
    }
    return { video, close };
  }

  /* ─── Main entry: analyse(file) -> same JSON as POST /predict ─── */

  let busy = false;

  async function analyse(file, opts = {}) {
    const onProgress = typeof opts.onProgress === 'function' ? opts.onProgress : () => {};
    // Test hooks only: opts.fps (sampling rate), opts.resize ('cv2' | 'canvas-off' | 'canvas-on'),
    // opts.onFrame(index, bgrUint8) to inspect each 112x112 frame.
    const fps = opts.fps || TARGET_FPS;
    const resizeMode = opts.resize || 'cv2';
    const onFrame = typeof opts.onFrame === 'function' ? opts.onFrame : null;

    if (busy) return { success: false, error: 'An analysis is already running.' };
    busy = true;
    let handle = null;

    try {
      onProgress({ stage: 'model' });
      let model;
      try {
        model = await loadModel();
      } catch (err) {
        return { success: false, error: err.message || MODEL_ERROR };
      }

      try {
        handle = await openVideo(file);
      } catch (err) {
        if (err instanceof DecodeError) return { success: false, error: DECODE_ERROR };
        throw err;
      }
      const { video } = handle;

      // Sample times: one frame every 1/fps seconds, for every t inside the video.
      const duration = video.duration;
      const times = [];
      for (let k = 0; k / fps < duration; k++) times.push(Math.min(k / fps + SEEK_EPS, duration));
      const framesTotal = times.length;
      const windowsTotal = framesTotal >= SEQUENCE_LENGTH
        ? Math.floor((framesTotal - SEQUENCE_LENGTH) / STRIDE) + 1
        : 0;

      const resizeInto = makeResizer(video, resizeMode);

      // Ring buffer: the last 16 frames as uint8 BGR. Never all frames, never float32.
      const ring = new Uint8Array(SEQUENCE_LENGTH * FRAME_BYTES);
      const windowBuf = new Float32Array(SEQUENCE_LENGTH * FRAME_BYTES);   // reused for every window

      const windowResults = [];
      const allLabels = [];
      let framesDone = 0;

      const report = (stage) => onProgress({
        stage, framesDone, framesTotal, windowsDone: windowResults.length, windowsTotal,
      });
      report('frames');

      for (let k = 0; k < framesTotal; k++) {
        try {
          await seekTo(video, times[k]);
        } catch (err) {
          if (err instanceof DecodeError) return { success: false, error: DECODE_ERROR };
          throw err;
        }
        const slot = (framesDone % SEQUENCE_LENGTH) * FRAME_BYTES;
        resizeInto(video, ring, slot);
        if (onFrame) onFrame(framesDone, ring.subarray(slot, slot + FRAME_BYTES));
        framesDone++;

        const start = framesDone - SEQUENCE_LENGTH;
        if (start >= 0 && start % STRIDE === 0) {
          // Oldest frame first, exactly frames[start : start + 16] on the server.
          for (let j = 0; j < SEQUENCE_LENGTH; j++) {
            const src = ((start + j) % SEQUENCE_LENGTH) * FRAME_BYTES;
            const dst = j * FRAME_BYTES;
            for (let p = 0; p < FRAME_BYTES; p++) windowBuf[dst + p] = LUT[ring[src + p]];
          }
          const out = tf.tidy(() => model.predict(
            tf.tensor(windowBuf, [1, SEQUENCE_LENGTH, IMG_SIZE, IMG_SIZE, 3], 'float32')));
          const prediction = await out.data();
          out.dispose();

          const classIdx = argmax(prediction);
          const classLabel = CLASSES[classIdx];
          const probabilities = {};
          CLASSES.forEach((c, i) => { probabilities[c] = round4(prediction[i]); });
          windowResults.push({
            window_start_frame: start,
            window_end_frame: start + SEQUENCE_LENGTH - 1,
            predicted_class: classLabel,
            confidence: round4(prediction[classIdx]),
            probabilities,
          });
          allLabels.push(classLabel);
          report('window');
        } else if (framesDone % 4 === 0 || framesDone === framesTotal) {
          report('frames');
        }
      }

      if (framesDone < SEQUENCE_LENGTH) {
        return {
          success: false,
          error: `Video is too short. Need at least ${SEQUENCE_LENGTH} frames but only got ${framesDone}.`,
        };
      }

      report('aggregate');

      // Majority vote; on a tie the label seen first wins (Counter.most_common(1)).
      const counts = new Map();
      allLabels.forEach((l) => counts.set(l, (counts.get(l) || 0) + 1));
      let dominantLabel = null;
      let dominantCount = -1;
      counts.forEach((n, l) => { if (n > dominantCount) { dominantLabel = l; dominantCount = n; } });

      const fullSummary = {};
      CLASSES.forEach((c) => { fullSummary[c] = counts.get(c) || 0; });

      return {
        success: true,
        total_frames_extracted: framesDone,
        total_windows_analysed: windowResults.length,
        dominant_prediction: dominantLabel,
        dominant_count: dominantCount,
        prediction_summary: fullSummary,
        window_details: windowResults.slice(0, MAX_WINDOW_DETAILS),
        window_details_truncated: windowResults.length > MAX_WINDOW_DETAILS,
      };
    } catch (err) {
      return { success: false, error: (err && err.message) || 'An unknown error occurred. Please try again.' };
    } finally {
      if (handle) handle.close();
      busy = false;
    }
  }

  window.CrowdInference = {
    analyse,
    loadModel,
    get backend() { return backendName; },
    CLASSES: CLASSES.slice(),
  };
})();
