// Receipt text usually shares a baseline; ascenders and punctuation make the other edge less even.
function inkComponents({ data, width, height }) {
  const stride = width + 1;
  const sum = new Uint32Array(stride * (height + 1));
  const gray = new Uint8Array(width * height);
  for (let y = 0; y < height; y++) {
    let row = 0;
    for (let x = 0; x < width; x++) {
      const i = y * width + x;
      const p = i * 4;
      gray[i] = (data[p] + 2 * data[p + 1] + data[p + 2]) >> 2;
      row += gray[i];
      sum[(y + 1) * stride + x + 1] = sum[y * stride + x + 1] + row;
    }
  }

  const ink = new Uint8Array(width * height);
  for (let y = 1; y < height - 1; y++) {
    const top = Math.max(0, y - 12) * stride;
    const bottom = Math.min(height, y + 13) * stride;
    for (let x = 1; x < width - 1; x++) {
      const left = Math.max(0, x - 12);
      const right = Math.min(width, x + 13);
      const mean = (sum[bottom + right] - sum[bottom + left] - sum[top + right] + sum[top + left]) /
        ((bottom - top) / stride * (right - left));
      const i = y * width + x;
      ink[i] = gray[i] < Math.min(215, mean - 18);
    }
  }

  const boxes = [];
  const stack = new Int32Array(ink.length);
  const neighbors = [-width - 1, -width, -width + 1, -1, 1, width - 1, width, width + 1];
  for (let i = 0; i < ink.length; i++) {
    if (!ink[i]) continue;
    let count = 0;
    let x0 = width, x1 = 0, y0 = height, y1 = 0;
    let pending = 1;
    stack[0] = i;
    ink[i] = 0;
    while (pending) {
      const at = stack[--pending];
      const x = at % width, y = Math.floor(at / width);
      x0 = Math.min(x0, x);
      x1 = Math.max(x1, x);
      y0 = Math.min(y0, y);
      y1 = Math.max(y1, y);
      count++;
      for (const offset of neighbors) {
        const next = at + offset;
        if (ink[next]) {
          ink[next] = 0;
          stack[pending++] = next;
        }
      }
    }
    const w = x1 - x0 + 1, h = y1 - y0 + 1;
    if (count >= 4 && w >= 2 && h >= 2 && Math.max(w, h) <= 32 && w <= 5 * h && h <= 5 * w) {
      boxes.push([x0, x1, y0, y1]);
    }
  }
  return boxes;
}

function lineVotes(boxes, axis) {
  const cross = 2 - axis;
  const ordered = boxes.slice().sort((a, b) => a[axis] - b[axis]);
  let aligned = 0, baseline = 0;
  for (let i = 0; i < ordered.length; i++) {
    const a = ordered[i];
    const size = a[cross + 1] - a[cross] + 1;
    for (let j = i + 1; j < ordered.length; j++) {
      const b = ordered[j];
      const gap = b[axis] - a[axis + 1] - 1;
      if (gap > size) break;
      if (gap < -1) continue;
      const other = b[cross + 1] - b[cross] + 1;
      const large = Math.max(size, other);
      const small = Math.min(size, other);
      if (large < 5 || small < large * 0.25 || gap > small * 0.85) continue;
      const start = Math.abs(a[cross] - b[cross]);
      const end = Math.abs(a[cross + 1] - b[cross + 1]);
      const tolerance = Math.max(1, Math.floor(large * 0.12));
      if (Math.min(start, end) > tolerance) continue;
      aligned++;
      if (Math.abs(end - start) > tolerance) baseline += start > end ? 1 : -1;
    }
  }
  return { aligned, baseline };
}

export function detectReceiptRotation(imageData) {
  const boxes = inkComponents(imageData);
  // Bound pair comparisons on busy backgrounds.
  if (boxes.length > 2500) return 0;
  const rows = lineVotes(boxes, 0);
  const columns = lineVotes(boxes, 2);
  // shortcut: faint, sparse or highly skewed text may be ambiguous; leave it for manual review.
  if (rows.aligned >= Math.max(15, columns.aligned * 1.4)) {
    return rows.baseline <= -Math.max(6, rows.aligned * 0.03) ? 2 : 0;
  }
  if (columns.aligned >= Math.max(15, rows.aligned * 1.4) &&
      Math.abs(columns.baseline) >= Math.max(6, columns.aligned * 0.03)) {
    return columns.baseline > 0 ? 1 : 3;
  }
  return 0;
}
