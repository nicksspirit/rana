// Pure-JS SHA-256 fallback for non-secure contexts (e.g. HTTP over LAN IP).
const K = new Uint32Array([
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]);

function rotr(x, n) {
  return (x >>> n) | (x << (32 - n));
}

export function sha256Fallback(bytes) {
  const len = bytes.length;
  const bitLen = len * 8;
  const paddedLen = Math.ceil((len + 9) / 64) * 64;
  const padded = new Uint8Array(paddedLen);
  padded.set(bytes);
  padded[len] = 0x80;
  const view = new DataView(padded.buffer);
  view.setUint32(paddedLen - 8, Math.floor(bitLen / 0x100000000), false);
  view.setUint32(paddedLen - 4, bitLen >>> 0, false);

  const h = new Uint32Array([
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
    0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
  ]);
  const w = new Uint32Array(64);

  for (let offset = 0; offset < paddedLen; offset += 64) {
    for (let i = 0; i < 16; i++) w[i] = view.getUint32(offset + i * 4, false);
    for (let i = 16; i < 64; i++) {
      const s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >>> 3);
      const s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >>> 10);
      w[i] = (w[i - 16] + s0 + w[i - 7] + s1) >>> 0;
    }
    let [a, b, c, d, e, f, g, hh] = h;
    for (let i = 0; i < 64; i++) {
      const S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const ch = (e & f) ^ (~e & g);
      const temp1 = (hh + S1 + ch + K[i] + w[i]) >>> 0;
      const S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      const maj = (a & b) ^ (a & c) ^ (b & c);
      const temp2 = (S0 + maj) >>> 0;
      hh = g; g = f; f = e; e = (d + temp1) >>> 0;
      d = c; c = b; b = a; a = (temp1 + temp2) >>> 0;
    }
    h[0] = (h[0] + a) >>> 0; h[1] = (h[1] + b) >>> 0;
    h[2] = (h[2] + c) >>> 0; h[3] = (h[3] + d) >>> 0;
    h[4] = (h[4] + e) >>> 0; h[5] = (h[5] + f) >>> 0;
    h[6] = (h[6] + g) >>> 0; h[7] = (h[7] + hh) >>> 0;
  }
  return Array.from(h, (v) => v.toString(16).padStart(8, "0")).join("");
}

export async function computeSha256(input, hashImpl = null) {
  const bytes =
    input instanceof Uint8Array
      ? input
      : input instanceof ArrayBuffer
        ? new Uint8Array(input)
        : new Uint8Array(await input.arrayBuffer());

  if (hashImpl) {
    return hashImpl(bytes);
  }
  const subtle = globalThis.crypto?.subtle;
  if (subtle && typeof subtle.digest === "function") {
    const digest = await subtle.digest("SHA-256", bytes);
    return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, "0")).join("");
  }
  return sha256Fallback(bytes);
}

export class IndexedDBQueueStore {
  constructor(idbFactory = globalThis.indexedDB, dbName = "rana-offline-db", storeName = "captures") {
    this.idbFactory = idbFactory;
    this.dbName = dbName;
    this.storeName = storeName;
    this._dbPromise = null;
  }

  open() {
    if (this._dbPromise) return this._dbPromise;
    this._dbPromise = new Promise((resolve, reject) => {
      if (!this.idbFactory) {
        this._dbPromise = null;
        reject(new Error("IndexedDB is not available in this environment"));
        return;
      }
      const req = this.idbFactory.open(this.dbName, 1);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(this.storeName)) {
          db.createObjectStore(this.storeName, { keyPath: "id" });
        }
      };
      req.onsuccess = () => {
        const db = req.result;
        db.onclose = () => {
          this._dbPromise = null;
        };
        db.onversionchange = () => {
          this._dbPromise = null;
          db.close();
        };
        resolve(db);
      };
      req.onerror = () => {
        this._dbPromise = null;
        reject(req.error || new Error("Failed to open IndexedDB"));
      };
      req.onblocked = () => {
        this._dbPromise = null;
        reject(new Error("IndexedDB open blocked"));
      };
    });
    return this._dbPromise;
  }

  async _tx(mode, fn) {
    const db = await this.open();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(this.storeName, mode);
      const store = tx.objectStore(this.storeName);
      const req = fn(store);
      tx.oncomplete = () => resolve(req ? req.result : undefined);
      tx.onerror = () => reject(tx.error || req?.error || new Error("IndexedDB transaction failed"));
      tx.onabort = () => reject(tx.error || new Error("IndexedDB transaction aborted"));
    });
  }

  async getAll() {
    const items = await this._tx("readonly", (store) => store.getAll());
    return Array.isArray(items) ? items : [];
  }

  async get(id) {
    return this._tx("readonly", (store) => store.get(id));
  }

  async put(item) {
    await this._tx("readwrite", (store) => store.put(item));
    return item;
  }

  async delete(id) {
    await this._tx("readwrite", (store) => store.delete(id));
  }
}

function makeId() {
  if (globalThis.crypto?.randomUUID) {
    return globalThis.crypto.randomUUID();
  }
  return `cap-${Date.now()}-${Math.random().toString(16).slice(2, 10)}`;
}

export function classifyUploadStatus(status) {
  if (status === 200 || status === 201) return "synced";
  if (status >= 400 && status < 500 && status !== 408 && status !== 429) return "failed";
  return "retrying";
}

export class OfflineCaptureQueue {
  constructor(options = {}) {
    this.storage = options.storage || new IndexedDBQueueStore();
    this.fetchImpl =
      options.fetchImpl || (typeof fetch === "function" ? fetch.bind(globalThis) : null);
    this.hashImpl = options.hashImpl || null;
    this.preparePhoto = options.preparePhoto || (() => null);
    this.isOnline = options.isOnline || (() => globalThis.navigator?.onLine !== false);
    this.eventTarget =
      options.eventTarget || (typeof window !== "undefined" ? window : new EventTarget());
    this.doc = options.doc !== undefined ? options.doc : typeof document !== "undefined" ? document : null;
    this.onSynced = options.onSynced || null;
    this.pollIntervalMs = options.pollIntervalMs ?? 15000;
    this._flushing = false;
    this._flushPromise = null;
    this._autoSyncCleanup = null;
  }

  _emit(name, detail) {
    if (!this.eventTarget || typeof this.eventTarget.dispatchEvent !== "function") return;
    const EventCtor = typeof CustomEvent === "function" ? CustomEvent : Event;
    const evt = new EventCtor(`rana:queue:${name}`, { detail });
    if (evt.detail === undefined) evt.detail = detail;
    this.eventTarget.dispatchEvent(evt);
  }

  on(name, handler) {
    const eventName = `rana:queue:${name}`;
    this.eventTarget.addEventListener(eventName, handler);
    return () => this.eventTarget.removeEventListener(eventName, handler);
  }

  async listItems() {
    const items = await this.storage.getAll();
    return [...items].sort((a, b) => (a.createdAt < b.createdAt ? -1 : a.createdAt > b.createdAt ? 1 : 0));
  }

  async enqueue(fileOrBlob, { filename, mimeType, provider, croppedBlob = null, needsPreparation = false } = {}) {
    const bytes =
      fileOrBlob instanceof Uint8Array
        ? fileOrBlob
        : fileOrBlob instanceof ArrayBuffer
          ? new Uint8Array(fileOrBlob)
          : new Uint8Array(await fileOrBlob.arrayBuffer());
    const sha256 = await computeSha256(bytes, this.hashImpl);
    const existing = (await this.listItems()).find(
      (item) => item.sha256 === sha256 && item.status !== "synced"
    );
    if (existing) {
      return existing;
    }

    const resolvedMime = mimeType || fileOrBlob.type || "application/octet-stream";
    const storedBlob =
      typeof Blob !== "undefined" ? new Blob([bytes], { type: resolvedMime }) : bytes;
    let storedCroppedBlob = null;
    if (croppedBlob) {
      if (croppedBlob instanceof Blob) {
        storedCroppedBlob = croppedBlob;
      } else {
        const cropBytes =
          croppedBlob instanceof Uint8Array
            ? croppedBlob
            : croppedBlob instanceof ArrayBuffer
              ? new Uint8Array(croppedBlob)
              : new Uint8Array(await croppedBlob.arrayBuffer());
        storedCroppedBlob =
          typeof Blob !== "undefined" ? new Blob([cropBytes], { type: "image/jpeg" }) : cropBytes;
      }
    }
    const sizeBytes = bytes.byteLength ?? fileOrBlob.size ?? 0;
    const now = new Date().toISOString();
    const item = {
      id: makeId(),
      sha256,
      filename: filename || fileOrBlob.name || "receipt.jpg",
      mimeType: resolvedMime,
      sizeBytes,
      blob: storedBlob,
      croppedBlob: storedCroppedBlob,
      needsPreparation: needsPreparation && !storedCroppedBlob,
      provider: provider || null,
      status: "pending",
      attempts: 0,
      lastError: null,
      receiptId: null,
      duplicate: false,
      createdAt: now,
      updatedAt: now,
    };
    await this.storage.put(item);
    this._emit("change", { items: await this.listItems() });
    return item;
  }

  async recoverStaleUploads() {
    const items = await this.listItems();
    const stale = items.filter((item) => item.status === "uploading");
    if (!stale.length) return 0;
    const now = new Date().toISOString();
    for (const item of stale) {
      await this.storage.put({
        ...item,
        status: "pending",
        updatedAt: now,
      });
    }
    this._emit("change", { items: await this.listItems() });
    return stale.length;
  }

  async flush() {
    if (this._flushing && this._flushPromise) {
      return this._flushPromise;
    }
    this._flushing = true;
    this._flushPromise = this._runFlush().finally(() => {
      this._flushing = false;
      this._flushPromise = null;
    });
    return this._flushPromise;
  }

  async _prepareItem(item) {
    let croppedBlob = null;
    try {
      croppedBlob = await this.preparePhoto(item.blob);
    } catch {
      // An adjustment failure must not block or discard the original.
    }
    const current = await this.storage.get(item.id);
    if (!current?.needsPreparation) return current;
    const prepared = { ...current, croppedBlob, needsPreparation: false };
    await this.storage.put(prepared);
    this._emit("change", { items: await this.listItems() });
    return prepared;
  }

  async _runFlush() {
    if (!this.fetchImpl) {
      throw new Error("fetchImpl is required to flush captures");
    }
    await this.recoverStaleUploads();
    let uploaded = 0;
    let failed = 0;
    let stopped = false;

    const pending = (item) => item?.status === "pending" || item?.status === "retrying";
    while (true) {
      const items = await this.listItems();
      const canUpload = !stopped && this.isOnline();
      const queue = items.filter((item) => pending(item) && (canUpload || item.needsPreparation));
      if (!queue.length) break;

      for (const queued of queue) {
        let item = await this.storage.get(queued.id);
        if (!pending(item)) continue;
        if (item.needsPreparation) item = await this._prepareItem(item);
        if (!pending(item) || stopped || !this.isOnline()) continue;
        const uploadingItem = {
          ...item,
          status: "uploading",
          updatedAt: new Date().toISOString(),
        };
        await this.storage.put(uploadingItem);
        this._emit("change", { items: await this.listItems() });

        try {
          const formData = new FormData();
          const filePayload =
            uploadingItem.blob instanceof Blob
              ? uploadingItem.blob
              : new Blob([uploadingItem.blob], { type: uploadingItem.mimeType || "application/octet-stream" });
          formData.append("file", filePayload, uploadingItem.filename);
          if (uploadingItem.croppedBlob) {
            const croppedPayload =
              uploadingItem.croppedBlob instanceof Blob
                ? uploadingItem.croppedBlob
                : new Blob([uploadingItem.croppedBlob], { type: "image/jpeg" });
            formData.append("cropped_file", croppedPayload, "cropped.jpg");
          }

          const url = uploadingItem.provider
            ? `/api/receipts?provider=${encodeURIComponent(uploadingItem.provider)}`
            : "/api/receipts";

          const res = await this.fetchImpl(url, { method: "POST", body: formData });
          const outcome = classifyUploadStatus(res.status);

          if (outcome === "synced") {
            const receipt = await res.json();
            const syncedItem = {
              ...uploadingItem,
              status: "synced",
              receiptId: receipt.id,
              duplicate: Boolean(receipt.duplicate),
              lastError: null,
              blob: null,
              croppedBlob: null,
              updatedAt: new Date().toISOString(),
            };
            await this.storage.put(syncedItem);
            uploaded += 1;
            this._emit("synced", { receipt, item: syncedItem });
            this._emit("change", { items: await this.listItems() });
            if (typeof this.onSynced === "function") {
              this.onSynced(receipt, syncedItem);
            }
            continue;
          }

          if (outcome === "failed") {
            const body = await res.json().catch(() => null);
            const detail = body?.detail || `Rejected by server (HTTP ${res.status})`;
            const failedItem = {
              ...uploadingItem,
              status: "failed",
              attempts: uploadingItem.attempts + 1,
              lastError: detail,
              updatedAt: new Date().toISOString(),
            };
            await this.storage.put(failedItem);
            failed += 1;
            this._emit("change", { items: await this.listItems() });
            continue;
          }

          throw new Error(`Server error (HTTP ${res.status})`);
        } catch (err) {
          const retryingItem = {
            ...uploadingItem,
            status: "retrying",
            attempts: uploadingItem.attempts + 1,
            lastError: err?.message || "Network unreachable",
            updatedAt: new Date().toISOString(),
          };
          await this.storage.put(retryingItem);
          this._emit("change", { items: await this.listItems() });
          stopped = true;
        }
      }
    }

    return { uploaded, failed, stopped };
  }

  async checkHealthAndFlush() {
    if (!this.fetchImpl) return false;
    const items = await this.listItems();
    const pending = items.filter((i) => i.status === "pending" || i.status === "retrying");
    if (!pending.length) return false;

    try {
      if (pending.some((i) => i.needsPreparation)) {
        return (await this.flush()).uploaded > 0;
      }
      if (!this.isOnline()) return false;
      const res = await this.fetchImpl("/api/health", { method: "GET" });
      if (res.ok) {
        await this.flush();
        return true;
      }
    } catch {
      // Backend still unreachable; keep items safely in IndexedDB.
    }
    return false;
  }

  startAutoSync() {
    if (this._autoSyncCleanup) return this._autoSyncCleanup;
    void this.recoverStaleUploads();

    const onOnline = () => {
      void this.checkHealthAndFlush();
    };
    const onVisibility = () => {
      if (this.doc && this.doc.visibilityState === "visible") {
        void this.checkHealthAndFlush();
      }
    };

    if (this.eventTarget && typeof this.eventTarget.addEventListener === "function") {
      this.eventTarget.addEventListener("online", onOnline);
    }
    if (this.doc && typeof this.doc.addEventListener === "function") {
      this.doc.addEventListener("visibilitychange", onVisibility);
    }

    const timerId =
      this.pollIntervalMs > 0
        ? setInterval(() => {
            void this.checkHealthAndFlush();
          }, this.pollIntervalMs)
        : null;

    this._autoSyncCleanup = () => {
      if (this.eventTarget && typeof this.eventTarget.removeEventListener === "function") {
        this.eventTarget.removeEventListener("online", onOnline);
      }
      if (this.doc && typeof this.doc.removeEventListener === "function") {
        this.doc.removeEventListener("visibilitychange", onVisibility);
      }
      if (timerId !== null) {
        clearInterval(timerId);
      }
      this._autoSyncCleanup = null;
    };

    return this._autoSyncCleanup;
  }

  stopAutoSync() {
    if (this._autoSyncCleanup) {
      this._autoSyncCleanup();
    }
  }

  async retryItem(id) {
    const item = await this.storage.get(id);
    if (!item || item.status === "synced") return null;
    const updated = {
      ...item,
      status: "pending",
      lastError: null,
      updatedAt: new Date().toISOString(),
    };
    await this.storage.put(updated);
    this._emit("change", { items: await this.listItems() });
    void this.flush();
    return updated;
  }

  async removeItem(id) {
    await this.storage.delete(id);
    this._emit("change", { items: await this.listItems() });
  }

  async clearSynced() {
    const items = await this.listItems();
    for (const item of items) {
      if (item.status === "synced") {
        await this.storage.delete(item.id);
      }
    }
    this._emit("change", { items: await this.listItems() });
  }
}
