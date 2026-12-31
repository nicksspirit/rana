// Client-side rectangular crop and orientation; keep the original for upload.
import { detectReceiptRotation } from "./orientation.js";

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

export function loadImageFromBlob(blob) {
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

export function planReceiptCrop(corners, srcW, srcH) {
  if (!corners) return null;
  const points = [corners.topLeft, corners.topRight, corners.bottomRight, corners.bottomLeft];
  if (points.some((p) => !Number.isFinite(p?.x) || !Number.isFinite(p?.y))) return null;
  const left = Math.min(...points.map((p) => p.x));
  const top = Math.min(...points.map((p) => p.y));
  const right = Math.max(...points.map((p) => p.x));
  const bottom = Math.max(...points.map((p) => p.y));
  const margin = Math.min(srcW, srcH) * 0.01;
  // A frame-bound detection can include the table or miss the paper edge.
  if (left <= margin || top <= margin || right >= srcW - margin || bottom >= srcH - margin) return null;

  const pad = Math.round(Math.min(right - left, bottom - top) * 0.025);
  const x = Math.max(0, Math.floor(left) - pad);
  const y = Math.max(0, Math.floor(top) - pad);
  const width = Math.min(srcW, Math.ceil(right) + pad) - x;
  const height = Math.min(srcH, Math.ceil(bottom) + pad) - y;
  return validateAutoCropOutput({ srcW, srcH, outW: width, outH: height })
    ? { x, y, width, height }
    : null;
}

export function drawReceiptImage(canvas, image, turns = 0, maxDimension = Infinity) {
  const srcW = image.naturalWidth || image.width;
  const srcH = image.naturalHeight || image.height;
  const scale = Math.min(1, maxDimension / Math.max(srcW, srcH));
  const width = Math.max(1, Math.round(srcW * scale));
  const height = Math.max(1, Math.round(srcH * scale));
  canvas.width = turns % 2 ? height : width;
  canvas.height = turns % 2 ? width : height;
  const ctx = canvas.getContext("2d", { alpha: false });
  if (!ctx) throw new Error("Canvas 2D context unavailable");
  ctx.fillStyle = "white";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.translate(canvas.width / 2, canvas.height / 2);
  ctx.rotate(turns * Math.PI / 2);
  ctx.drawImage(image, -width / 2, -height / 2, width, height);
  return ctx;
}

export function canvasToJpegBlob(canvas, quality = 0.9) {
  return new Promise((resolve, reject) => {
    if (typeof canvas.toBlob !== "function") {
      reject(new Error("canvas.toBlob unavailable"));
      return;
    }
    canvas.toBlob(
      (blob) => {
        if (blob) resolve(blob);
        else reject(new Error("Failed to encode receipt JPEG"));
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

async function cropCanvas(image, maxDimension) {
  const plan = planAutoCropSource(image.naturalWidth, image.naturalHeight, maxDimension);
  if (plan.skip) return null;

  const source = document.createElement("canvas");
  try {
    drawReceiptImage(source, image, 0, maxDimension);
    const scanic = await loadScanic();
    await scanic.initialize();
    const result = await scanic.scanDocument(source, {
      mode: "detect",
      maxProcessingDimension: Math.min(800, maxDimension),
    });
    if (!result?.success) return null;
    const bounds = planReceiptCrop(result.corners, source.width, source.height);
    if (!bounds) return null;
    const { x, y, width, height } = bounds;
    const output = document.createElement("canvas");
    output.width = width;
    output.height = height;
    // Use the same source and destination dimensions so the text cannot stretch.
    output.getContext("2d").drawImage(source, x, y, width, height, 0, 0, width, height);
    return output;
  } finally {
    source.width = source.height = 0;
  }
}

// Returns a separate working JPEG for OCR, or null to keep the original.
export async function autoCropReceipt(file, { maxDimension = 2400, timeoutMs = 4500 } = {}) {
  try {
    const { img, revoke } = await loadImageFromBlob(file);
    try {
      const crop = await withTimeout(cropCanvas(img, maxDimension), timeoutMs).catch(() => null);
      const canvas = document.createElement("canvas");
      const ctx = drawReceiptImage(canvas, crop || img, 0, 1000);
      const turns = detectReceiptRotation(ctx.getImageData(0, 0, canvas.width, canvas.height));
      if (!turns) return crop ? await canvasToJpegBlob(crop) : null;
      drawReceiptImage(canvas, crop || img, turns);
      return await canvasToJpegBlob(canvas);
    } finally {
      revoke();
    }
  } catch {
    return null;
  }
}
