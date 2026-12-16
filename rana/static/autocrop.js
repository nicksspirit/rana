// Client-side receipt auto-crop powered by vendored scanic (WASM perspective dewarp).
// Always falls back cleanly so auto-crop never blocks or drops a receipt.

let scanicModulePromise = null;

function loadScanic() {
  if (!scanicModulePromise) {
    scanicModulePromise = import("/static/vendor/scanic.js").catch((err) => {
      scanicModulePromise = null;
      throw err;
    });
  }
  return scanicModulePromise;
}

function loadImageFromBlob(blob) {
  return new Promise((resolve, reject) => {
    if (typeof Image === "undefined" || typeof URL === "undefined" || !URL.createObjectURL) {
      reject(new Error("Browser image decoding unavailable"));
      return;
    }
    const url = URL.createObjectURL(blob);
    const img = new Image();
    img.decoding = "async";
    img.onload = () => {
      resolve({ img, revoke: () => URL.revokeObjectURL(url) });
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error("Failed to decode image for auto-crop"));
    };
    img.src = url;
  });
}

export function planAutoCropSource(natW, natH, maxDimension = 2400) {
  if (!natW || !natH) {
    return { skip: true, reason: "zero-dimensions", width: 0, height: 0 };
  }
  if (natH / natW >= 2.2) {
    return { skip: true, reason: "already-tall", width: natW, height: natH };
  }
  const scale = Math.max(natW, natH) > maxDimension ? maxDimension / Math.max(natW, natH) : 1;
  const width = Math.max(1, Math.round(natW * scale));
  const height = Math.max(1, Math.round(natH * scale));
  return { skip: false, reason: "crop", width, height };
}

export function validateAutoCropOutput({ srcW, srcH, outW, outH }) {
  if (!srcW || !srcH || !outW || !outH) {
    return false;
  }
  const areaRatio = (outW * outH) / (srcW * srcH);
  if (outW < 180 || outH < 180 || (srcW >= 500 && outW < 320) || areaRatio < 0.12 || areaRatio > 0.95) {
    return false;
  }
  return true;
}

function prepareSourceCanvas(img, width, height) {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  if (!ctx) {
    throw new Error("Canvas 2D context unavailable");
  }
  ctx.drawImage(img, 0, 0, width, height);
  return canvas;
}

function canvasToJpegBlob(canvas, quality = 0.9) {
  return new Promise((resolve, reject) => {
    if (typeof canvas.toBlob !== "function") {
      reject(new Error("canvas.toBlob unavailable"));
      return;
    }
    canvas.toBlob(
      (blob) => {
        if (blob) resolve(blob);
        else reject(new Error("Failed to encode cropped JPEG"));
      },
      "image/jpeg",
      quality
    );
  });
}

function withTimeout(promise, timeoutMs) {
  if (!timeoutMs || timeoutMs <= 0) return promise;
  let timerId = null;
  const timeout = new Promise((_, reject) => {
    timerId = setTimeout(() => reject(new Error("auto-crop timeout")), timeoutMs);
  });
  return Promise.race([promise, timeout]).finally(() => {
    if (timerId !== null) clearTimeout(timerId);
  });
}

/**
 * Attempt client-side document detection and perspective dewarp on a receipt image.
 * Returns { croppedBlob, didCrop, reason } and never throws.
 */
export async function autoCropReceipt(
  fileOrBlob,
  { enabled = true, maxDimension = 2400, timeoutMs = 4500 } = {}
) {
  if (!enabled) {
    return { croppedBlob: null, didCrop: false, reason: "disabled" };
  }
  if (!fileOrBlob || typeof document === "undefined") {
    return { croppedBlob: null, didCrop: false, reason: "unsupported-env" };
  }

  try {
    const work = async () => {
      let revoke = null;
      let srcCanvas = null;
      let outCanvas = null;
      try {
        const loaded = await loadImageFromBlob(fileOrBlob);
        revoke = loaded.revoke;
        const natW = loaded.img.naturalWidth || loaded.img.width || 0;
        const natH = loaded.img.naturalHeight || loaded.img.height || 0;
        const plan = planAutoCropSource(natW, natH, maxDimension);
        if (plan.skip) {
          return { croppedBlob: null, didCrop: false, reason: plan.reason };
        }

        try {
          srcCanvas = prepareSourceCanvas(loaded.img, plan.width, plan.height);
        } finally {
          if (typeof revoke === "function") {
            revoke();
            revoke = null;
          }
        }

        const scanic = await loadScanic();
        if (typeof scanic.initialize === "function") {
          await scanic.initialize();
        }
        const result = await scanic.scanDocument(srcCanvas, {
          mode: "extract",
          output: "canvas",
          maxProcessingDimension: Math.min(800, maxDimension),
        });

        if (!result || !result.success || !result.output) {
          return { croppedBlob: null, didCrop: false, reason: "fallback-full" };
        }

        outCanvas = result.output;
        const outW = outCanvas.width || 0;
        const outH = outCanvas.height || 0;

        // Reject tiny, narrow, or full-frame no-op crops so OCR keeps full legibility.
        if (!validateAutoCropOutput({ srcW: plan.width, srcH: plan.height, outW, outH })) {
          return { croppedBlob: null, didCrop: false, reason: "fallback-full" };
        }

        const croppedBlob = await canvasToJpegBlob(outCanvas, 0.9);
        return { croppedBlob, didCrop: true, reason: "cropped" };
      } finally {
        if (typeof revoke === "function") {
          revoke();
        }
        if (srcCanvas) {
          srcCanvas.width = 0;
          srcCanvas.height = 0;
        }
        if (outCanvas) {
          outCanvas.width = 0;
          outCanvas.height = 0;
        }
      }
    };

    return await withTimeout(work(), timeoutMs);
  } catch {
    return { croppedBlob: null, didCrop: false, reason: "fallback-full" };
  }
}
