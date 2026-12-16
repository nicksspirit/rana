import test from "node:test";
import assert from "node:assert/strict";
import { OfflineCaptureQueue } from "../rana/static/queue.js";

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
