import { OfflineCaptureQueue } from "./queue.js";

const RECEIPTS_CACHE_KEY = "rana:receipts-cache";
const PROVIDER_PREF_KEY = "rana:provider-pref";

const state = {
  receipts: [],
  providers: [],
  filter: "all",
  activeReceiptId: null,
  deferredInstallPrompt: null,
};

const els = {
  networkPill: document.getElementById("network-pill"),
  networkLabel: document.getElementById("network-label"),
  installBtn: document.getElementById("install-btn"),
  providerSelect: document.getElementById("provider-select"),
  toastBanner: document.getElementById("toast-banner"),
  captureDropzone: document.getElementById("capture-dropzone"),
  snapBtn: document.getElementById("snap-btn"),
  chooseBtn: document.getElementById("choose-btn"),
  cameraInput: document.getElementById("camera-input"),
  fileInput: document.getElementById("file-input"),
  syncNowBtn: document.getElementById("sync-now-btn"),
  clearSyncedBtn: document.getElementById("clear-synced-btn"),
  queueSummary: document.getElementById("queue-summary"),
  queueList: document.getElementById("queue-list"),
  queueEmpty: document.getElementById("queue-empty"),
  receiptsCount: document.getElementById("receipts-count"),
  receiptsList: document.getElementById("receipts-list"),
  receiptsEmpty: document.getElementById("receipts-empty"),
  filterPills: Array.from(document.querySelectorAll(".filter-pills .pill")),
  detailModal: document.getElementById("detail-modal"),
  detailTitle: document.getElementById("detail-title"),
  detailStatusBadge: document.getElementById("detail-status-badge"),
  detailBody: document.getElementById("detail-body"),
  modalCloseBtn: document.getElementById("modal-close-btn"),
  retakeCameraInput: document.getElementById("retake-camera-input"),
  retakeFileInput: document.getElementById("retake-file-input"),
};

function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function formatMoney(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return "—";
  }
  return `$${Number(value).toFixed(2)}`;
}

function formatBytes(bytes) {
  if (!bytes) return "0 B";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function statusLabel(status) {
  if (status === "ok") return "OK";
  if (status === "partial") return "Partial";
  if (status === "unreadable") return "Unreadable";
  return status || "Unknown";
}

let toastTimer = null;
function showToast(message, tone = "ok") {
  if (!els.toastBanner) return;
  els.toastBanner.textContent = message;
  els.toastBanner.className = `toast toast-${tone}`;
  els.toastBanner.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    els.toastBanner.hidden = true;
  }, 5000);
}

function updateNetworkStatus() {
  const online = navigator.onLine;
  els.networkPill.className = `status-pill ${online ? "status-online" : "status-offline"}`;
  els.networkLabel.textContent = online ? "Online" : "Offline";
}

function isLikelySupportedImage(file) {
  if (file.type === "image/jpeg" || file.type === "image/jpg" || file.type === "image/png") return true;
  if (!file.type && /\.(jpe?g|png)$/i.test(file.name || "")) return true;
  return false;
}

const queue = new OfflineCaptureQueue({
  onSynced(receipt) {
    const label = receipt.merchant || `Receipt #${receipt.id}`;
    if (receipt.duplicate) {
      showToast(`Already captured: ${label} (#${receipt.id})`, "warn");
    } else if (receipt.status === "unreadable") {
      showToast(`Uploaded ${label}, but image was unreadable — tap to retake`, "warn");
    } else {
      showToast(`Synced ${label} (${statusLabel(receipt.status)})`, "ok");
    }
    void refreshReceipts();
    if (state.activeReceiptId === receipt.id) {
      void openReceiptDetail(receipt.id);
    }
  },
});

async function handleFiles(fileList) {
  const files = Array.from(fileList || []);
  if (!files.length) return;

  const provider = els.providerSelect.value || null;
  for (const file of files) {
    if (!isLikelySupportedImage(file)) {
      showToast(
        `${file.name || "File"} is not a JPG or PNG image — queuing for server check.`,
        "warn"
      );
    }
    const item = await queue.enqueue(file, {
      filename: file.name || "receipt.jpg",
      mimeType: file.type || "image/jpeg",
      provider,
    });
    showToast(
      navigator.onLine
        ? `Queued ${item.filename} — syncing...`
        : `Saved ${item.filename} offline — will sync when online`,
      navigator.onLine ? "ok" : "warn"
    );
  }

  if (navigator.onLine) {
    void queue.flush();
  }
}

function renderQueue(items) {
  const counts = { pending: 0, uploading: 0, retrying: 0, failed: 0, synced: 0 };
  for (const item of items) {
    if (counts[item.status] !== undefined) counts[item.status] += 1;
  }

  const badges = [
    ["Pending", counts.pending, "pending"],
    ["Uploading", counts.uploading, "uploading"],
    ["Retrying", counts.retrying, "retrying"],
    ["Failed", counts.failed, "failed"],
    ["Synced", counts.synced, "synced"],
  ]
    .filter(([, count]) => count > 0)
    .map(
      ([label, count, cls]) =>
        `<span class="badge badge-${cls}">${escapeHtml(label)}: ${count}</span>`
    );

  els.queueSummary.innerHTML = badges.join("");
  els.queueEmpty.hidden = items.length > 0;

  els.queueList.innerHTML = items
    .slice()
    .reverse()
    .map((item) => {
      const shortHash = item.sha256 ? item.sha256.slice(0, 8) : "—";
      const showRetry = item.status === "retrying" || item.status === "failed";
      const errorHtml = item.lastError
        ? `<div class="queue-item-error">${escapeHtml(item.lastError)}</div>`
        : "";
      const dupTag = item.duplicate ? " · duplicate" : "";
      return `
        <li class="queue-item" data-id="${escapeHtml(item.id)}">
          <div class="queue-item-meta">
            <div class="queue-item-title">${escapeHtml(item.filename)}</div>
            <div class="queue-item-sub">
              <span class="badge badge-${escapeHtml(item.status)}">${escapeHtml(item.status)}</span>
              · ${escapeHtml(formatBytes(item.sizeBytes))} · #${escapeHtml(shortHash)}${dupTag}
            </div>
            ${errorHtml}
          </div>
          <div class="queue-item-actions">
            ${
              showRetry
                ? `<button class="btn btn-secondary btn-sm" type="button" data-action="retry" data-id="${escapeHtml(item.id)}">Retry</button>`
                : ""
            }
            <button class="btn btn-ghost btn-sm" type="button" data-action="remove" data-id="${escapeHtml(item.id)}">Remove</button>
          </div>
        </li>
      `;
    })
    .join("");
}

function loadCachedReceipts() {
  try {
    const raw = localStorage.getItem(RECEIPTS_CACHE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function saveCachedReceipts(receipts) {
  try {
    localStorage.setItem(RECEIPTS_CACHE_KEY, JSON.stringify(receipts));
  } catch {
    // Ignore storage quota errors.
  }
}

async function refreshReceipts() {
  try {
    const res = await fetch("/api/receipts");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    state.receipts = Array.isArray(data.receipts) ? data.receipts : [];
    saveCachedReceipts(state.receipts);
  } catch {
    if (!state.receipts.length) {
      state.receipts = loadCachedReceipts();
    }
  }
  renderReceipts();
}

function renderReceipts() {
  const filtered =
    state.filter === "all"
      ? state.receipts
      : state.receipts.filter((r) => r.status === state.filter);

  els.receiptsCount.textContent = `${filtered.length} shown`;
  els.receiptsEmpty.hidden = filtered.length > 0;

  els.receiptsList.innerHTML = filtered
    .map((r) => {
      const merchant = r.merchant || `Receipt #${r.id}`;
      const dateStr = r.receipt_date || r.created_at?.slice(0, 10) || "No date";
      const itemCount = Array.isArray(r.line_items) ? r.line_items.length : 0;
      const retakeCue =
        r.status === "unreadable" ? `<span class="retake-cue">· Retake needed</span>` : "";

      return `
        <button class="receipt-card" type="button" data-receipt-id="${r.id}">
          <div class="receipt-card-top">
            <span class="receipt-merchant">${escapeHtml(merchant)}</span>
            <span class="receipt-total">${escapeHtml(formatMoney(r.total))}</span>
          </div>
          <div class="receipt-card-meta">
            <span class="badge badge-${escapeHtml(r.status)}">${escapeHtml(statusLabel(r.status))}</span>
            <span>${escapeHtml(dateStr)}</span>
            <span>· ${itemCount} item${itemCount === 1 ? "" : "s"}</span>
            <span class="badge">${escapeHtml(r.provider)}</span>
            ${retakeCue}
          </div>
        </button>
      `;
    })
    .join("");
}

async function loadProviders() {
  try {
    const res = await fetch("/api/providers");
    if (!res.ok) return;
    const data = await res.json();
    state.providers = Array.isArray(data.providers) ? data.providers : [];

    const savedPref = localStorage.getItem(PROVIDER_PREF_KEY);
    const configured = state.providers.filter((p) => p.configured || p.is_default);
    if (configured.length) {
      els.providerSelect.innerHTML = configured
        .map((p) => {
          const suffix = p.is_default ? " (default)" : ` (${p.kind})`;
          return `<option value="${escapeHtml(p.name)}">${escapeHtml(p.name + suffix)}</option>`;
        })
        .join("");
      if (savedPref && configured.some((p) => p.name === savedPref)) {
        els.providerSelect.value = savedPref;
      }
    }
  } catch {
    // Offline: keep default option.
  }
}

function renderReceiptDetail(receipt) {
  state.activeReceiptId = receipt.id;
  els.detailTitle.textContent = receipt.merchant || `Receipt #${receipt.id}`;
  els.detailStatusBadge.className = `badge badge-${receipt.status}`;
  els.detailStatusBadge.textContent = statusLabel(receipt.status);

  const banners = [];
  if (receipt.status === "unreadable") {
    banners.push(`
      <div class="alert-banner alert-err">
        <strong>Unreadable receipt:</strong>
        ${escapeHtml(receipt.unreadable_reason || "OCR could not read enough text from this photo.")}
        <div class="alert-actions">
          <button class="btn btn-primary btn-sm" type="button" id="detail-retake-camera-btn">Retake with Camera</button>
          <button class="btn btn-secondary btn-sm" type="button" id="detail-retake-file-btn">Replace Photo</button>
        </div>
      </div>
    `);
  } else if (receipt.status === "partial") {
    const missingTotalNote =
      receipt.total === null || receipt.total === undefined
        ? " The total is missing because the final chunk failed."
        : "";
    banners.push(`
      <div class="alert-banner alert-warn">
        <strong>Partial extraction:</strong>
        ${receipt.chunks_succeeded} of ${receipt.chunks_total} chunks succeeded.
        Missing lines were not guessed.${escapeHtml(missingTotalNote)}
      </div>
    `);
  }

  const providerLabel = receipt.fallback_from
    ? `${receipt.provider} (fallback from ${receipt.fallback_from})`
    : receipt.provider;

  const cloudProviders = state.providers.filter((p) => p.kind !== "local" && p.configured);
  const enrichHtml = cloudProviders.length
    ? `
      <div class="enrich-bar">
        <label for="enrich-provider-select" class="muted" style="margin:0">Enrich with:</label>
        <select id="enrich-provider-select" class="provider-select">
          ${cloudProviders
            .map((p) => `<option value="${escapeHtml(p.name)}">${escapeHtml(p.name)}</option>`)
            .join("")}
        </select>
        <button class="btn btn-secondary btn-sm" type="button" id="detail-enrich-btn">Enrich</button>
      </div>
    `
    : "";

  const items = Array.isArray(receipt.line_items) ? receipt.line_items : [];
  const multiChunk = (receipt.chunks_total || 1) > 1;
  const itemsHtml = items.length
    ? `
      <div>
        <h3 style="margin:0 0 8px;font-size:0.95rem">Line Items (${items.length})</h3>
        <table class="items-table">
          <thead>
            <tr>
              <th>Item</th>
              <th>Qty</th>
              <th class="num">Price</th>
            </tr>
          </thead>
          <tbody>
            ${items
              .map((it) => {
                const qtyText =
                  it.quantity !== null && it.quantity !== undefined
                    ? `${it.quantity}${it.unit ? ` ${it.unit}` : ""}`
                    : "—";
                const chunkBadge = multiChunk
                  ? ` <span class="badge">C${(it.chunk_index ?? 0) + 1}</span>`
                  : "";
                return `
                  <tr>
                    <td>${escapeHtml(it.name)}${chunkBadge}</td>
                    <td>${escapeHtml(qtyText)}</td>
                    <td class="num">${escapeHtml(formatMoney(it.price))}</td>
                  </tr>
                `;
              })
              .join("")}
          </tbody>
        </table>
      </div>
    `
    : `<p class="muted">No line items extracted.</p>`;

  const chunksHtml =
    multiChunk && Array.isArray(receipt.chunks) && receipt.chunks.length
      ? `
        <details class="collapsible">
          <summary>Chunk Details (${receipt.chunks_succeeded}/${receipt.chunks_total} OK)</summary>
          <ul class="queue-list" style="margin-top:10px">
            ${receipt.chunks
              .map(
                (ch) => `
              <li class="queue-item">
                <div class="queue-item-meta">
                  <div class="queue-item-title">
                    Chunk ${ch.chunk_index + 1} (y: ${ch.y_start}–${ch.y_end})
                    <span class="badge badge-${ch.status === "ok" ? "ok" : "failed"}">${escapeHtml(ch.status)}</span>
                  </div>
                  <div class="queue-item-sub">${ch.item_count} items · Total: ${escapeHtml(formatMoney(ch.extracted_total))}</div>
                  ${ch.error ? `<div class="queue-item-error">${escapeHtml(ch.error)}</div>` : ""}
                </div>
              </li>
            `
              )
              .join("")}
          </ul>
        </details>
      `
      : "";

  const rawTextHtml = `
    <details class="collapsible">
      <summary>Raw OCR Text</summary>
      <pre class="raw-text">${escapeHtml(receipt.raw_text || "(empty)")}</pre>
    </details>
  `;

  const baseImgUrl = receipt.image_url || `/api/receipts/${receipt.id}/image`;
  const imgUrl = `${baseImgUrl}?v=${encodeURIComponent(receipt.updated_at || Date.now())}`;

  els.detailBody.innerHTML = `
    ${banners.join("")}
    <div class="detail-image-wrap">
      <img class="detail-image" src="${escapeHtml(imgUrl)}" alt="Receipt #${receipt.id}">
    </div>
    <div class="fields-grid">
      <div class="field-box"><div class="field-label">Merchant</div><div class="field-value">${escapeHtml(receipt.merchant || "—")}</div></div>
      <div class="field-box"><div class="field-label">Date</div><div class="field-value">${escapeHtml(receipt.receipt_date || "—")}</div></div>
      <div class="field-box"><div class="field-label">Address</div><div class="field-value">${escapeHtml(receipt.address || "—")}</div></div>
      <div class="field-box"><div class="field-label">Card Last 4</div><div class="field-value">${escapeHtml(receipt.card_last4 ? `•••• ${receipt.card_last4}` : "—")}</div></div>
      <div class="field-box"><div class="field-label">Subtotal</div><div class="field-value">${escapeHtml(formatMoney(receipt.subtotal))}</div></div>
      <div class="field-box"><div class="field-label">Tax</div><div class="field-value">${escapeHtml(formatMoney(receipt.tax))}</div></div>
      <div class="field-box"><div class="field-label">Fees</div><div class="field-value">${escapeHtml(formatMoney(receipt.fees))}</div></div>
      <div class="field-box"><div class="field-label">Total</div><div class="field-value">${escapeHtml(formatMoney(receipt.total))}</div></div>
      <div class="field-box"><div class="field-label">Provider</div><div class="field-value">${escapeHtml(providerLabel)}</div></div>
      <div class="field-box"><div class="field-label">Image</div><div class="field-value">${escapeHtml(formatBytes(receipt.image_size_bytes))} · #${escapeHtml((receipt.image_sha256 || "").slice(0, 8))}</div></div>
    </div>
    ${enrichHtml}
    ${itemsHtml}
    ${chunksHtml}
    ${rawTextHtml}
  `;

  els.detailModal.hidden = false;

  const retakeCamBtn = document.getElementById("detail-retake-camera-btn");
  const retakeFileBtn = document.getElementById("detail-retake-file-btn");
  const enrichBtn = document.getElementById("detail-enrich-btn");

  if (retakeCamBtn) {
    retakeCamBtn.addEventListener("click", () => {
      els.retakeCameraInput.value = "";
      els.retakeCameraInput.click();
    });
  }
  if (retakeFileBtn) {
    retakeFileBtn.addEventListener("click", () => {
      els.retakeFileInput.value = "";
      els.retakeFileInput.click();
    });
  }
  if (enrichBtn) {
    enrichBtn.addEventListener("click", async () => {
      const sel = document.getElementById("enrich-provider-select");
      const target = sel ? sel.value : "";
      enrichBtn.disabled = true;
      enrichBtn.textContent = "Enriching...";
      try {
        const res = await fetch(
          `/api/receipts/${receipt.id}/enrich?provider=${encodeURIComponent(target)}`,
          { method: "POST" }
        );
        if (!res.ok) {
          const errBody = await res.json().catch(() => null);
          throw new Error(errBody?.detail || `HTTP ${res.status}`);
        }
        const updated = await res.json();
        showToast(`Enriched receipt #${updated.id} with ${updated.provider}`, "ok");
        renderReceiptDetail(updated);
        void refreshReceipts();
      } catch (err) {
        showToast(`Enrich failed: ${err.message}`, "err");
        enrichBtn.disabled = false;
        enrichBtn.textContent = "Enrich";
      }
    });
  }
}

async function openReceiptDetail(id) {
  const cached = state.receipts.find((r) => r.id === id);
  if (cached) {
    renderReceiptDetail(cached);
  }
  if (!navigator.onLine) return;

  try {
    const res = await fetch(`/api/receipts/${id}`);
    if (res.ok) {
      const fresh = await res.json();
      renderReceiptDetail(fresh);
    }
  } catch {
    // Keep cached view when offline.
  }
}

async function handleRetakeFile(file) {
  if (!file || !state.activeReceiptId) return;
  if (!navigator.onLine) {
    showToast("You are offline — retake requires a connection to upload.", "err");
    return;
  }
  const formData = new FormData();
  formData.append("file", file, file.name || "retake.jpg");
  const provider = els.providerSelect.value;
  const url = provider
    ? `/api/receipts/${state.activeReceiptId}/retake?provider=${encodeURIComponent(provider)}`
    : `/api/receipts/${state.activeReceiptId}/retake`;

  try {
    showToast("Uploading retake...", "ok");
    const res = await fetch(url, { method: "POST", body: formData });
    if (!res.ok) {
      const errBody = await res.json().catch(() => null);
      throw new Error(errBody?.detail || `Retake failed (HTTP ${res.status})`);
    }
    const updated = await res.json();
    showToast(`Updated receipt #${updated.id} (${statusLabel(updated.status)})`, "ok");
    renderReceiptDetail(updated);
    void refreshReceipts();
  } catch (err) {
    showToast(err.message, "err");
  }
}

function bindEvents() {
  window.addEventListener("online", updateNetworkStatus);
  window.addEventListener("offline", updateNetworkStatus);

  window.addEventListener("beforeinstallprompt", (event) => {
    event.preventDefault();
    state.deferredInstallPrompt = event;
    els.installBtn.hidden = false;
  });

  els.installBtn.addEventListener("click", async () => {
    if (!state.deferredInstallPrompt) return;
    state.deferredInstallPrompt.prompt();
    await state.deferredInstallPrompt.userChoice;
    state.deferredInstallPrompt = null;
    els.installBtn.hidden = true;
  });

  els.providerSelect.addEventListener("change", () => {
    localStorage.setItem(PROVIDER_PREF_KEY, els.providerSelect.value);
  });

  els.snapBtn.addEventListener("click", () => {
    els.cameraInput.value = "";
    els.cameraInput.click();
  });
  els.chooseBtn.addEventListener("click", () => {
    els.fileInput.value = "";
    els.fileInput.click();
  });

  els.cameraInput.addEventListener("change", (e) => void handleFiles(e.target.files));
  els.fileInput.addEventListener("change", (e) => void handleFiles(e.target.files));

  els.captureDropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    els.captureDropzone.classList.add("drag-over");
  });
  els.captureDropzone.addEventListener("dragleave", () => {
    els.captureDropzone.classList.remove("drag-over");
  });
  els.captureDropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    els.captureDropzone.classList.remove("drag-over");
    void handleFiles(e.dataTransfer?.files);
  });

  els.syncNowBtn.addEventListener("click", async () => {
    const res = await queue.flush();
    if (res.stopped) {
      showToast("Backend unreachable — queued items kept safely offline.", "warn");
    }
  });
  els.clearSyncedBtn.addEventListener("click", () => void queue.clearSynced());

  els.queueList.addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-action]");
    if (!btn) return;
    const { action, id } = btn.dataset;
    if (action === "retry") void queue.retryItem(id);
    if (action === "remove") void queue.removeItem(id);
  });

  for (const pill of els.filterPills) {
    pill.addEventListener("click", () => {
      state.filter = pill.dataset.filter || "all";
      for (const p of els.filterPills) {
        const active = p === pill;
        p.classList.toggle("active", active);
        p.setAttribute("aria-selected", String(active));
      }
      renderReceipts();
    });
  }

  els.receiptsList.addEventListener("click", (e) => {
    const card = e.target.closest("[data-receipt-id]");
    if (!card) return;
    const id = Number(card.dataset.receiptId);
    if (id) void openReceiptDetail(id);
  });

  els.modalCloseBtn.addEventListener("click", () => {
    els.detailModal.hidden = true;
    state.activeReceiptId = null;
  });
  els.detailModal.addEventListener("click", (e) => {
    if (e.target === els.detailModal) {
      els.detailModal.hidden = true;
      state.activeReceiptId = null;
    }
  });

  els.retakeCameraInput.addEventListener("change", (e) => void handleRetakeFile(e.target.files?.[0]));
  els.retakeFileInput.addEventListener("change", (e) => void handleRetakeFile(e.target.files?.[0]));

  queue.on("change", (e) => renderQueue(e.detail?.items || []));
}

async function init() {
  updateNetworkStatus();
  bindEvents();

  if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("/sw.js").catch(() => {});
  }

  state.receipts = loadCachedReceipts();
  renderReceipts();

  const items = await queue.listItems();
  renderQueue(items);
  queue.startAutoSync();

  await Promise.all([loadProviders(), refreshReceipts()]);
  if (navigator.onLine) {
    void queue.checkHealthAndFlush();
  }
}

void init();
