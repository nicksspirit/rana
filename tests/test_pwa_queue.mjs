import test from "node:test";
import assert from "node:assert/strict";
import {
  OfflineCaptureQueue,
  classifyUploadStatus,
  computeSha256,
  sha256Fallback,
} from "../rana/static/queue.js";
import { planAutoCropSource, planReceiptCrop, validateAutoCropOutput } from "../rana/static/autocrop.js";
import {
  escapeHtml,
  formatBytes,
  formatMoney,
  formatReceiptTotal,
  addressApprovalAction,
  describeNestedItem,
  describeBacklogEntry,
  getEnrichmentBadge,
  hasActiveEnrichment,
  inferMimeType,
  isEnrichmentActive,
  isLikelySupportedImage,
  isSupportedReceiptFile,
  renderEnrichmentBadgeHtml,
  statusLabel,
  summarizeQueueCounts,
  splitBacklogItems,
  backlogEnrichmentSummary,
} from "../rana/static/app.js";

class MemoryQueueStore {
  constructor(backingMap = new Map()) {
    this.backingMap = backingMap;
  }

  async getAll() {
    return Array.from(this.backingMap.values()).map((item) => ({ ...item }));
  }

  async get(id) {
    const item = this.backingMap.get(id);
    return item ? { ...item } : undefined;
  }

  async put(item) {
    this.backingMap.set(item.id, { ...item });
    return item;
  }

  async delete(id) {
    this.backingMap.delete(id);
  }
}

function makeBlob(bytes, type = "image/png") {
  return new Blob([new Uint8Array(bytes)], { type });
}

test("offline capture saves blob & metadata and survives queue reload", async () => {
  const backing = new Map();
  const payload = [0x89, 0x50, 0x4e, 0x47, 1, 2, 3, 4, 5, 6];
  const blob = makeBlob(payload, "image/png");

  const queue1 = new OfflineCaptureQueue({
    storage: new MemoryQueueStore(backing),
    fetchImpl: async () => {
      throw new TypeError("offline");
    },
    pollIntervalMs: 0,
  });

  const queued = await queue1.enqueue(blob, {
    filename: "offline.png",
    mimeType: "image/png",
  });
  assert.equal(queued.status, "pending");
  assert.equal(queued.filename, "offline.png");
  assert.equal(queued.sizeBytes, payload.length);

  // Simulate page reload / tab close with a fresh OfflineCaptureQueue on the same store.
  const queue2 = new OfflineCaptureQueue({
    storage: new MemoryQueueStore(backing),
    fetchImpl: async () => {
      throw new TypeError("offline");
    },
    pollIntervalMs: 0,
  });

  const items = await queue2.listItems();
  assert.equal(items.length, 1);
  assert.equal(items[0].id, queued.id);
  assert.equal(items[0].sha256, queued.sha256);
  const restoredBytes = Array.from(new Uint8Array(await items[0].blob.arrayBuffer()));
  assert.deepEqual(restoredBytes, payload);
});

test("an offline capture persists first and can be prepared after reopening", async () => {
  // Arrange
  const storage = new MemoryQueueStore();
  const original = makeBlob([1, 2, 3]);
  const adjusted = makeBlob([4, 5, 6], "image/jpeg");
  const fetches = [];
  const first = new OfflineCaptureQueue({ storage });
  const capture = await first.enqueue(original, { needsPreparation: true });
  const reopened = new OfflineCaptureQueue({
    storage,
    isOnline: () => false,
    preparePhoto: async (blob) => {
      assert.deepEqual(await blob.arrayBuffer(), await original.arrayBuffer());
      return adjusted;
    },
    fetchImpl: async (...args) => fetches.push(args),
  });

  // Act
  await reopened.checkHealthAndFlush();

  // Assert
  assert.equal(capture.status, "pending");
  assert.equal(capture.needsPreparation, true);
  assert.equal(capture.croppedBlob, null);
  const [item] = await reopened.listItems();
  assert.equal(item.status, "pending");
  assert.equal(item.needsPreparation, false);
  assert.equal(item.croppedBlob, adjusted);
  assert.deepEqual(fetches, []);
});

test("slow photo preparation does not delay saving the next capture", async () => {
  // Arrange
  const { promise: started, resolve: markStarted } = Promise.withResolvers();
  const { promise: unblock, resolve: finish } = Promise.withResolvers();
  const queue = new OfflineCaptureQueue({
    storage: new MemoryQueueStore(),
    isOnline: () => false,
    preparePhoto: async () => {
      markStarted();
      await unblock;
      return null;
    },
  });
  await queue.enqueue(makeBlob([1]), { needsPreparation: true });
  const processing = queue.flush();
  await started;

  // Act
  const next = await queue.enqueue(makeBlob([2]), { needsPreparation: true });

  // Assert
  try {
    assert.equal((await queue.listItems()).length, 2);
    assert.equal(next.status, "pending");
    assert.equal(next.needsPreparation, true);
  } finally {
    finish();
    await processing;
  }
});

test("a failed photo adjustment still uploads the original on sync", async () => {
  // Arrange
  const original = makeBlob([1, 2, 3]);
  let form;
  const queue = new OfflineCaptureQueue({
    storage: new MemoryQueueStore(),
    preparePhoto: async () => { throw new Error("could not adjust"); },
    fetchImpl: async (_url, request) => {
      form = request.body;
      return Response.json({ id: 1 }, { status: 201 });
    },
  });
  await queue.enqueue(original, { needsPreparation: true });

  // Act
  const result = await queue.flush();

  // Assert
  assert.equal(result.uploaded, 1);
  assert.deepEqual(await form.get("file").arrayBuffer(), await original.arrayBuffer());
  assert.equal(form.has("cropped_file"), false);
});

test("auto-flush on online event transitions pending -> uploading -> synced and releases blob", async () => {
  const backing = new Map();
  const eventTarget = new EventTarget();
  const transitions = [];
  const calls = [];
  const blob = makeBlob([0xff, 0xd8, 0xff, 0xe0, 9, 8, 7], "image/jpeg");

  const fetchImpl = async (url, init) => {
    calls.push({ url, method: init?.method || "GET" });
    if (url === "/api/health") {
      return new Response(JSON.stringify({ status: "ok" }), {
        status: 200,
        headers: { "content-type": "application/json" },
      });
    }
    if (url === "/api/receipts") {
      return new Response(JSON.stringify({ id: 77, duplicate: false, status: "ok" }), {
        status: 201,
        headers: { "content-type": "application/json" },
      });
    }
    throw new Error(`Unexpected URL: ${url}`);
  };

  const queue = new OfflineCaptureQueue({
    storage: new MemoryQueueStore(backing),
    fetchImpl,
    eventTarget,
    doc: null,
    pollIntervalMs: 0,
  });

  let syncedDetail = null;
  queue.on("synced", (evt) => {
    syncedDetail = evt.detail;
  });

  const donePromise = new Promise((resolve) => {
    queue.on("change", (evt) => {
      const item = evt.detail.items[0];
      if (item) {
        transitions.push(item.status);
        if (item.status === "synced") resolve();
      }
    });
  });

  await queue.enqueue(blob, { filename: "receipt.jpg", mimeType: "image/jpeg" });
  queue.startAutoSync();

  try {
    eventTarget.dispatchEvent(new Event("online"));
    await donePromise;

    assert.equal(syncedDetail.receipt.id, 77);
    assert.deepEqual(transitions, ["pending", "uploading", "synced"]);

    const items = await queue.listItems();
    assert.equal(items[0].status, "synced");
    assert.equal(items[0].receiptId, 77);
    assert.equal(items[0].blob, null);
    assert.equal(calls.some((c) => c.url === "/api/receipts" && c.method === "POST"), true);
  } finally {
    queue.stopAutoSync();
  }
});

test("idempotent re-submission handles HTTP 200 duplicate: true cleanly", async () => {
  const backing = new Map();
  const queue = new OfflineCaptureQueue({
    storage: new MemoryQueueStore(backing),
    fetchImpl: async () =>
      new Response(JSON.stringify({ id: 42, duplicate: true, status: "ok" }), {
        status: 200,
        headers: { "content-type": "application/json" },
      }),
    pollIntervalMs: 0,
  });

  await queue.enqueue(makeBlob([1, 2, 3, 4]), { filename: "dup.png", mimeType: "image/png" });
  const result = await queue.flush();

  assert.equal(result.uploaded, 1);
  assert.equal(result.failed, 0);

  const [item] = await queue.listItems();
  assert.equal(item.status, "synced");
  assert.equal(item.receiptId, 42);
  assert.equal(item.duplicate, true);
  assert.equal(item.blob, null);
});

test("network failure and HTTP 503 transition to retrying keeping blob intact", async () => {
  for (const mode of ["network", "503"]) {
    const backing = new Map();
    const payload = [10, 20, 30, 40];
    const queue = new OfflineCaptureQueue({
      storage: new MemoryQueueStore(backing),
      fetchImpl: async () => {
        if (mode === "network") {
          throw new TypeError("Failed to fetch");
        }
        return new Response("Service Unavailable", { status: 503 });
      },
      pollIntervalMs: 0,
    });

    await queue.enqueue(makeBlob(payload), { filename: "retry.png", mimeType: "image/png" });
    const result = await queue.flush();

    assert.equal(result.stopped, true);
    const [item] = await queue.listItems();
    assert.equal(item.status, "retrying");
    assert.equal(item.attempts, 1);
    assert.notEqual(item.blob, null);
    const keptBytes = Array.from(new Uint8Array(await item.blob.arrayBuffer()));
    assert.deepEqual(keptBytes, payload);
  }
});

test("HTTP 415 transitions to failed with server error detail", async () => {
  const backing = new Map();
  const queue = new OfflineCaptureQueue({
    storage: new MemoryQueueStore(backing),
    fetchImpl: async () =>
      new Response(JSON.stringify({ detail: "Only JPEG and PNG images are allowed." }), {
        status: 415,
        headers: { "content-type": "application/json" },
      }),
    pollIntervalMs: 0,
  });

  await queue.enqueue(makeBlob([37, 80, 68, 70]), {
    filename: "bad.pdf",
    mimeType: "application/pdf",
  });
  const result = await queue.flush();

  assert.equal(result.failed, 1);
  const [item] = await queue.listItems();
  assert.equal(item.status, "failed");
  assert.match(item.lastError, /JPEG and PNG/);
});

test("client-side SHA-256 deduplicates identical offline captures", async () => {
  const backing = new Map();
  const queue = new OfflineCaptureQueue({
    storage: new MemoryQueueStore(backing),
    fetchImpl: async () => new Response("{}", { status: 201 }),
    pollIntervalMs: 0,
  });

  const bytes = [5, 6, 7, 8, 9];
  const first = await queue.enqueue(makeBlob(bytes), { filename: "a.png", mimeType: "image/png" });
  const second = await queue.enqueue(makeBlob(bytes), { filename: "b.png", mimeType: "image/png" });

  assert.equal(second.id, first.id);
  const items = await queue.listItems();
  assert.equal(items.length, 1);
});

test('stale "uploading" item recovers to "pending" and syncs on flush', async () => {
  const backing = new Map();
  const staleId = "stale-upload-1";
  backing.set(staleId, {
    id: staleId,
    sha256: "abc123",
    filename: "interrupted.jpg",
    mimeType: "image/jpeg",
    sizeBytes: 4,
    blob: makeBlob([0xff, 0xd8, 0xff, 0xe0], "image/jpeg"),
    provider: null,
    status: "uploading",
    attempts: 0,
    lastError: null,
    receiptId: null,
    duplicate: false,
    createdAt: "2026-01-01T00:00:00.000Z",
    updatedAt: "2026-01-01T00:00:00.000Z",
  });

  const queue = new OfflineCaptureQueue({
    storage: new MemoryQueueStore(backing),
    fetchImpl: async () =>
      new Response(JSON.stringify({ id: 88, duplicate: false, status: "ok" }), {
        status: 201,
        headers: { "content-type": "application/json" },
      }),
    pollIntervalMs: 0,
  });

  const result = await queue.flush();
  assert.equal(result.uploaded, 1);
  const [item] = await queue.listItems();
  assert.equal(item.status, "synced");
  assert.equal(item.receiptId, 88);
});

test("item enqueued during an active flush is also flushed without waiting", async () => {
  const backing = new Map();
  let uploadCount = 0;
  let releaseFirstUpload;
  const firstUploadStarted = new Promise((resolve) => {
    releaseFirstUpload = resolve;
  });

  let queue;
  const fetchImpl = async () => {
    uploadCount += 1;
    if (uploadCount === 1) {
      await firstUploadStarted;
    }
    return new Response(JSON.stringify({ id: 100 + uploadCount, duplicate: false, status: "ok" }), {
      status: 201,
      headers: { "content-type": "application/json" },
    });
  };

  queue = new OfflineCaptureQueue({
    storage: new MemoryQueueStore(backing),
    fetchImpl,
    pollIntervalMs: 0,
  });

  await queue.enqueue(makeBlob([1, 2, 3]), { filename: "first.png", mimeType: "image/png" });
  const flushPromise = queue.flush();

  await queue.enqueue(makeBlob([4, 5, 6]), { filename: "second.png", mimeType: "image/png" });
  releaseFirstUpload();

  const result = await flushPromise;
  assert.equal(result.uploaded, 2);
  const items = await queue.listItems();
  assert.equal(items.length, 2);
  assert.ok(items.every((it) => it.status === "synced"));
});

test("croppedBlob is persisted, sent as cropped_file alongside original file, and released on sync", async () => {
  const backing = new Map();
  const originalBytes = [0xff, 0xd8, 0xff, 0xe0, 11, 22, 33, 44];
  const croppedBytes = [0xff, 0xd8, 0xff, 0xe0, 99, 88, 77];
  let receivedFileBytes = null;
  let receivedCroppedBytes = null;
  let receivedCroppedName = null;

  const queue = new OfflineCaptureQueue({
    storage: new MemoryQueueStore(backing),
    fetchImpl: async (url, init) => {
      assert.equal(url, "/api/receipts");
      const filePart = init.body.get("file");
      const croppedPart = init.body.get("cropped_file");
      assert.ok(filePart, "expected original file part in FormData");
      assert.ok(croppedPart, "expected cropped_file part in FormData");
      receivedFileBytes = Array.from(new Uint8Array(await filePart.arrayBuffer()));
      receivedCroppedBytes = Array.from(new Uint8Array(await croppedPart.arrayBuffer()));
      receivedCroppedName = croppedPart.name;
      return new Response(JSON.stringify({ id: 91, duplicate: false, status: "ok" }), {
        status: 201,
        headers: { "content-type": "application/json" },
      });
    },
    pollIntervalMs: 0,
  });

  const queued = await queue.enqueue(makeBlob(originalBytes, "image/jpeg"), {
    filename: "orig.jpg",
    mimeType: "image/jpeg",
    croppedBlob: makeBlob(croppedBytes, "image/jpeg"),
  });

  // Persisted before flush
  const [beforeFlush] = await queue.listItems();
  assert.equal(beforeFlush.id, queued.id);
  assert.ok(beforeFlush.croppedBlob instanceof Blob);

  const result = await queue.flush();
  assert.equal(result.uploaded, 1);
  assert.deepEqual(receivedFileBytes, originalBytes);
  assert.deepEqual(receivedCroppedBytes, croppedBytes);
  assert.equal(receivedCroppedName, "cropped.jpg");

  // Both blobs freed once synced
  const [afterFlush] = await queue.listItems();
  assert.equal(afterFlush.status, "synced");
  assert.equal(afterFlush.blob, null);
  assert.equal(afterFlush.croppedBlob, null);
});

test("classifyUploadStatus and flush mark 413/422 failed without blocking subsequent pending items", async () => {
  assert.equal(classifyUploadStatus(200), "synced");
  assert.equal(classifyUploadStatus(201), "synced");
  assert.equal(classifyUploadStatus(413), "failed");
  assert.equal(classifyUploadStatus(422), "failed");
  assert.equal(classifyUploadStatus(408), "retrying");
  assert.equal(classifyUploadStatus(429), "retrying");
  assert.equal(classifyUploadStatus(503), "retrying");

  const backing = new Map();
  let callIdx = 0;
  const queue = new OfflineCaptureQueue({
    storage: new MemoryQueueStore(backing),
    fetchImpl: async () => {
      callIdx += 1;
      if (callIdx === 1) {
        return new Response(JSON.stringify({ detail: "File too large (max 25 MB)" }), {
          status: 413,
          headers: { "content-type": "application/json" },
        });
      }
      if (callIdx === 2) {
        return new Response(JSON.stringify({ detail: "Unprocessable" }), {
          status: 422,
          headers: { "content-type": "application/json" },
        });
      }
      return new Response(JSON.stringify({ id: 303, duplicate: false, status: "ok" }), {
        status: 201,
        headers: { "content-type": "application/json" },
      });
    },
    pollIntervalMs: 0,
  });

  await queue.enqueue(makeBlob([1, 2, 3]), { filename: "huge.png", mimeType: "image/png" });
  await queue.enqueue(makeBlob([4, 5, 6]), { filename: "bad.png", mimeType: "image/png" });
  await queue.enqueue(makeBlob([7, 8, 9]), { filename: "good.png", mimeType: "image/png" });

  const result = await queue.flush();
  assert.equal(result.stopped, false);
  assert.equal(result.failed, 2);
  assert.equal(result.uploaded, 1);

  const items = await queue.listItems();
  assert.equal(items[0].status, "failed");
  assert.equal(items[1].status, "failed");
  assert.equal(items[2].status, "synced");
  assert.equal(items[2].receiptId, 303);
});

test("a false receipt edge at the photo border keeps the full photo", () => {
  // Arrange: the scanner picked the edge of the frame instead of the paper.
  const corners = {
    topLeft: { x: 30, y: 225 }, topRight: { x: 1356, y: 144 },
    bottomRight: { x: 1647, y: 2349 }, bottomLeft: { x: 0, y: 2397 },
  };

  // Act
  const bounds = planReceiptCrop(corners, 1807, 2400);

  // Assert
  assert.equal(bounds, null);
});

test("interior receipt edges give padded rectangular crop bounds", () => {
  // Arrange
  const corners = {
    topLeft: { x: 220.5, y: 110 }, topRight: { x: 550, y: 100.5 },
    bottomRight: { x: 620, y: 850.5 }, bottomLeft: { x: 200, y: 880 },
  };

  // Act
  const bounds = planReceiptCrop(corners, 800, 1000);

  // Assert
  assert.deepEqual(bounds, { x: 189, y: 89, width: 442, height: 802 });
});

test("planAutoCropSource and validateAutoCropOutput preserve tall receipts and reject bad crops", () => {
  const tall = planAutoCropSource(600, 3600);
  assert.equal(tall.skip, true);
  assert.equal(tall.reason, "already-tall");

  const phone = planAutoCropSource(3000, 4000);
  assert.equal(phone.skip, false);
  assert.equal(phone.width, 1800);
  assert.equal(phone.height, 2400);

  assert.equal(
    validateAutoCropOutput({ srcW: 1800, srcH: 2400, outW: 450, outH: 2160 }),
    true
  );
  // Reject narrow smudge on wide source
  assert.equal(
    validateAutoCropOutput({ srcW: 1200, srcH: 1600, outW: 210, outH: 900 }),
    false
  );
  // Reject full-frame no-op (areaRatio > 0.95)
  assert.equal(
    validateAutoCropOutput({ srcW: 1800, srcH: 2400, outW: 1790, outH: 2380 }),
    false
  );
});

test("sha256Fallback matches NIST vectors and WebCrypto computeSha256", async () => {
  const enc = new TextEncoder();
  const vectors = [
    [
      "",
      "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ],
    [
      "abc",
      "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
    ],
    [
      "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq".repeat(2),
      null,
    ],
  ];

  for (const [input, expectedHex] of vectors) {
    const bytes = enc.encode(input);
    const fallbackHex = sha256Fallback(bytes);
    const webCryptoHex = await computeSha256(bytes);
    assert.equal(fallbackHex, webCryptoHex);
    if (expectedHex !== null) {
      assert.equal(fallbackHex, expectedHex);
    }
  }
});

test("app.js pure helpers handle edge cases and canonical status tables", () => {
  assert.equal(formatMoney(null), "—");
  assert.equal(formatMoney(undefined), "—");
  assert.equal(formatMoney(""), "—");
  assert.equal(formatMoney("   "), "—");
  assert.equal(formatMoney(false), "—");
  assert.equal(formatMoney(true), "—");
  assert.equal(formatMoney(Infinity), "—");
  assert.equal(formatMoney(-Infinity), "—");
  assert.equal(formatMoney(NaN), "—");
  assert.equal(formatMoney(0), "$0.00");
  assert.equal(formatMoney("12.5"), "$12.50");

  assert.deepEqual(
    summarizeQueueCounts([
      { status: "pending" },
      { status: "pending" },
      { status: "failed" },
      { status: "unknown" },
    ]),
    { pending: 2, uploading: 0, retrying: 0, failed: 1, synced: 0 }
  );

  assert.equal(statusLabel("ok"), "OK");
  assert.equal(statusLabel("partial"), "Partial");
  assert.equal(statusLabel("unreadable"), "Unreadable");
  assert.equal(statusLabel(""), "Unknown");

  assert.equal(formatBytes(0), "0 B");
  assert.equal(formatBytes(512), "512 B");
  assert.equal(formatBytes(2048), "2.0 KB");
  assert.equal(formatBytes(2 * 1024 * 1024), "2.00 MB");

  assert.equal(escapeHtml(`<a href="x">'&'</a>`), "&lt;a href=&quot;x&quot;&gt;&#39;&amp;&#39;&lt;/a&gt;");

  assert.equal(isLikelySupportedImage({ type: "image/jpeg", name: "a.bin" }), true);
  assert.equal(isLikelySupportedImage({ type: "image/png", name: "a.bin" }), true);
  assert.equal(isLikelySupportedImage({ type: "", name: "receipt.JPG" }), true);
  assert.equal(isLikelySupportedImage({ type: "application/pdf", name: "r.pdf" }), false);
  assert.equal(isLikelySupportedImage(null), false);

  assert.equal(isSupportedReceiptFile({ type: "application/pdf", name: "r.pdf" }), true);
  assert.equal(isSupportedReceiptFile({ type: "", name: "scan.PDF" }), true);
  assert.equal(isSupportedReceiptFile({ type: "text/plain", name: "note.txt" }), false);

  assert.equal(inferMimeType({ type: "", name: "scan.pdf" }), "application/pdf");
  assert.equal(inferMimeType({ type: "", name: "photo.PNG" }), "image/png");
  assert.equal(inferMimeType({ type: "", name: "photo.jpeg" }), "image/jpeg");
  assert.equal(inferMimeType({ type: "", name: "unknown.bin" }), "application/octet-stream");
  assert.equal(inferMimeType({ type: "image/png", name: "x.jpg" }), "image/png");
});

test("enrichment badge helpers render safely and detect active polling states", () => {
  assert.deepEqual(getEnrichmentBadge({ provider: "ocria-nano" }), {
    status: "local_ok",
    label: "ocria-nano",
  });
  assert.deepEqual(getEnrichmentBadge({}), {
    status: "local_ok",
    label: "Local OK",
  });
  assert.deepEqual(
    getEnrichmentBadge({ enrichment_status: "enriching", enrichment_label: "Enriching" }),
    { status: "enriching", label: "Enriching" }
  );

  assert.equal(isEnrichmentActive({ enrichment_status: "queued" }), true);
  assert.equal(isEnrichmentActive({ enrichment_status: "enriching" }), true);
  assert.equal(isEnrichmentActive({ enrichment_status: "enriched" }), false);
  assert.equal(isEnrichmentActive({ enrichment_status: "deferred_offline" }), true);
  assert.equal(isEnrichmentActive({}), false);

  assert.equal(
    hasActiveEnrichment([{ enrichment_status: "local_ok" }, { enrichment_status: "queued" }]),
    true
  );
  assert.equal(
    hasActiveEnrichment([{ enrichment_status: "enriched" }, { enrichment_status: "kept_local" }]),
    false
  );
  assert.equal(hasActiveEnrichment([]), false);

  const badgeHtml = renderEnrichmentBadgeHtml({
    enrichment_status: "queued<script>",
    enrichment_label: "Queued & Waiting",
  });
  assert.equal(
    badgeHtml,
    `<span class="tag tag-enrich-queued&lt;script&gt;">Queued &amp; Waiting</span>`
  );
});

test("batch import file picker accepts multiple receipts", async () => {
  const { readFile } = await import("node:fs/promises");
  const html = await readFile(new URL("../rana/static/index.html", import.meta.url), "utf8");
  const input = html.match(/<input id="batch-files-input"[^>]*>/)?.[0] ?? "";
  assert.match(input, /\smultiple\s/);
});

test("backlog splits cloud-enriching items from manual review", () => {
  const items = [
    { id: 1, enrichment_status: "enriching" },
    { id: 2, enrichment_status: "queued" },
    { id: 3, enrichment_status: "deferred_offline" },
    { id: 4, enrichment_status: "kept_local" },
    { id: 5, enrichment_status: "queued", backlog_status: "rejected" },
  ];
  const { enriching, manual } = splitBacklogItems(items);
  assert.deepEqual(enriching.map((r) => r.id), [1, 2]);
  assert.deepEqual(manual.map((r) => r.id), [3, 4, 5]);
  assert.equal(
    backlogEnrichmentSummary(enriching, items),
    "Cloud enrichment: 1 running, 1 queued · 1 offline (moved to manual review)"
  );
});

test("formatReceiptTotal shows naira with a USD equivalent", () => {
  assert.equal(formatReceiptTotal({ currency: "USD", total: 12.5 }), "$12.50");
  assert.equal(
    formatReceiptTotal({
      currency: "NGN",
      total: 88000,
      total_display: "₦88,000.00",
      total_usd_display: "$57.20",
    }),
    "₦88,000.00 (≈ $57.20)"
  );
  assert.equal(formatMoney(5000, "NGN"), "₦5,000.00");
});

test("addressApprovalAction offers approval only when the address is unusable", () => {
  assert.equal(addressApprovalAction({ address: "ACCRA MALL", address_key: null }), "approve");
  assert.equal(
    addressApprovalAction({ address: "ACCRA MALL", address_key: "accra mall", address_approved: true }),
    "revoke"
  );
  assert.equal(addressApprovalAction({ address: "12 Main St", address_key: "12 main st" }), null);
  assert.equal(addressApprovalAction({ address: "  ", address_key: null }), null);
  assert.equal(addressApprovalAction({}), null);
});

test("describeNestedItem explains the final price and flags mismatches", () => {
  assert.equal(describeNestedItem({ price: 5 }), null);
  assert.deepEqual(
    describeNestedItem({ list_price: 36, discount: 3.61, price: 32.39 }),
    { text: "List $36.00 − discounts $3.61", reconciled: true }
  );
  assert.deepEqual(
    describeNestedItem({ list_price: 24, discount: 0, price: 21.6 }),
    { text: "List $24.00", reconciled: false }
  );
});

test("describeBacklogEntry shows review status and date added", () => {
  assert.deepEqual(
    describeBacklogEntry({ backlog_status: "pending", backlog_added_at: "2026-12-21T22:33:03.5+00:00" }),
    { status: "pending", statusLabel: "Pending review", addedLabel: "Added 2026-12-21" }
  );
  assert.equal(describeBacklogEntry({ backlog_status: "rejected" }).statusLabel, "Rejected");
  assert.equal(describeBacklogEntry({}).statusLabel, "Pending review");
  assert.equal(describeBacklogEntry({}).addedLabel, null);
});
