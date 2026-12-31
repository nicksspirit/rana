import { OfflineCaptureQueue } from "./queue.js";
import { autoCropReceipt, canvasToJpegBlob, drawReceiptImage, loadImageFromBlob } from "./autocrop.js";
import { renderDashboardView } from "./views.js";

const RECEIPTS_CACHE_KEY = "rana:receipts-cache";
const PROVIDER_PREF_KEY = "rana:provider-pref";
const AUTOCROP_PREF_KEY = "rana:autocrop-pref";

const HIGHLIGHT_KINDS = [
  { kind: "merchant", label: "Merchant", color: "#1d4ed8" },
  { kind: "address", label: "Address", color: "#0f766e" },
  { kind: "date", label: "Date", color: "#475569" },
  { kind: "item", label: "Item", color: "#15803d" },
  { kind: "tax", label: "Tax", color: "#b45309" },
  { kind: "total", label: "Total", color: "#b91c1c" },
  { kind: "text", label: "Text", color: "rgba(71, 85, 105, 0.35)" },
];

const KIND_LABELS = Object.fromEntries(HIGHLIGHT_KINDS.map((k) => [k.kind, k.label]));

const ICONS = {
  camera: `<svg class="icon" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/><circle cx="12" cy="13" r="4"/></svg>`,
  image: `<svg class="icon" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/><path d="M21 15l-5-5L5 21"/></svg>`,
  refresh: `<svg class="icon" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 12a9 9 0 0 0-9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/><path d="M3 3v5h5"/><path d="M3 12a9 9 0 0 0 9 9 9.75 9.75 0 0 0 6.74-2.74L21 16"/><path d="M16 16h5v5"/></svg>`,
  scan: `<svg class="icon" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 7V5a2 2 0 0 1 2-2h2M17 3h2a2 2 0 0 1 2 2v2M21 17v2a2 2 0 0 1-2 2h-2M7 21H5a2 2 0 0 1-2-2v-2"/><rect x="7" y="7" width="10" height="10" rx="1"/></svg>`,
};

const MAX_UPLOAD_BYTES = 25 * 1024 * 1024;

const state = {
  reprocessChoice: {},
  receipts: [],
  backlog: { items: [], total: 0, counts_by_reason: {} },
  aliasSuggestions: [],
  providers: [],
  view: "receipts",
  filter: "all",
  backlogReason: "all",
  activeReceiptId: null,
  editMode: false,
  confirmDelete: false,
  deferredInstallPrompt: null,
  enrichmentPollTimer: null,
};

let detailRenderSeq = 0;
let detailActionBusy = false;
let photoReviewBusy = false;
let enrichmentPollInFlight = false;

const highlightsCache = new Map();

const RECEIPT_STATUS_LABELS = {
  ok: "OK",
  partial: "Partial",
  unreadable: "Unreadable",
};

const QUEUE_STATUS_SPECS = [
  ["pending", "Pending"],
  ["uploading", "Uploading"],
  ["retrying", "Retrying"],
  ["failed", "Failed"],
  ["synced", "Synced"],
];

const els =
  typeof document !== "undefined"
    ? {
        networkPill: document.getElementById("network-pill"),
        networkLabel: document.getElementById("network-label"),
        installBtn: document.getElementById("install-btn"),
        providerSelect: document.getElementById("provider-select"),
        autocropToggle: document.getElementById("autocrop-toggle"),
        toastBanner: document.getElementById("toast-banner"),
        captureDropzone: document.getElementById("capture-dropzone"),
        snapBtn: document.getElementById("snap-btn"),
        chooseBtn: document.getElementById("choose-btn"),
        cameraInput: document.getElementById("camera-input"),
        fileInput: document.getElementById("file-input"),
        photoReview: document.getElementById("photo-review"),
        batchChooseBtn: document.getElementById("batch-choose-files-btn"),
        batchFilesInput: document.getElementById("batch-files-input"),
        syncNowBtn: document.getElementById("sync-now-btn"),
        clearSyncedBtn: document.getElementById("clear-synced-btn"),
        queueSummary: document.getElementById("queue-summary"),
        queueList: document.getElementById("queue-list"),
        queueEmpty: document.getElementById("queue-empty"),
        receiptsCount: document.getElementById("receipts-count"),
        receiptsList: document.getElementById("receipts-list"),
        receiptsEmpty: document.getElementById("receipts-empty"),
        receiptsSection: document.getElementById("receipts-section"),
        backlogSection: document.getElementById("backlog-section"),
        backlogCount: document.getElementById("backlog-count"),
        backlogList: document.getElementById("backlog-list"),
        backlogEmpty: document.getElementById("backlog-empty"),
        backlogFilterTabs: Array.from(document.querySelectorAll("#backlog-filter-tabs .filter-tab")),
        checkImagesBtn: document.getElementById("check-images-btn"),
        aliasSuggestionsBanner: document.getElementById("alias-suggestions-banner"),
        navReceiptsTab: document.getElementById("nav-receipts-tab"),
        navBacklogTab: document.getElementById("nav-backlog-tab"),
        navBacklogCount: document.getElementById("nav-backlog-count"),
        navDashboardTab: document.getElementById("nav-dashboard-tab"),
        navBackupTab: document.getElementById("nav-backup-tab"),
        dashboardSection: document.getElementById("dashboard-section"),
        backupSection: document.getElementById("backup-section"),
        backupStatusBanner: document.getElementById("backup-status-banner"),
        backupDownloadBtn: document.getElementById("backup-download-btn"),
        backupRestoreForm: document.getElementById("backup-restore-form"),
        backupFileInput: document.getElementById("backup-file-input"),
        dashboardFilterForm: document.getElementById("dashboard-filter-form"),
        dashQInput: document.getElementById("dash-q-input"),
        dashFromInput: document.getElementById("dash-from-input"),
        dashToInput: document.getElementById("dash-to-input"),
        dashClearBtn: document.getElementById("dash-clear-btn"),
        dashboardContent: document.getElementById("dashboard-content"),
        reattachFileInput: document.getElementById("reattach-file-input"),
        filterTabs: Array.from(document.querySelectorAll("#receipts-section .filter-tabs .filter-tab")),
        detailModal: document.getElementById("detail-modal"),
        detailTitle: document.getElementById("detail-title"),
        detailStatusBadge: document.getElementById("detail-status-badge"),
        detailBody: document.getElementById("detail-body"),
        modalCloseBtn: document.getElementById("modal-close-btn"),
        retakeCameraInput: document.getElementById("retake-camera-input"),
        retakeFileInput: document.getElementById("retake-file-input"),
      }
    : {};

export function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

export function formatMoney(value, currency = "USD") {
  if (value === null || value === undefined || typeof value === "boolean") {
    return "—";
  }
  if (typeof value === "string" && value.trim() === "") {
    return "—";
  }
  const num = Number(value);
  if (!Number.isFinite(num)) {
    return "—";
  }
  try {
    return new Intl.NumberFormat("en-US", { style: "currency", currency, currencyDisplay: "narrowSymbol" }).format(num);
  } catch {
    return `$${num.toFixed(2)}`;
  }
}

// "₦88,000.00 (≈ $57.20)" for foreign-currency receipts, plain "$12.50" for USD.
export function formatReceiptTotal(receipt) {
  const code = receipt?.currency || "USD";
  const own = receipt?.total_display || formatMoney(receipt?.total, code);
  if (code === "USD" || receipt?.total === null || receipt?.total === undefined) {
    return own;
  }
  const usd = receipt?.total_usd_display || formatMoney(receipt?.total_usd);
  return `${own} (≈ ${usd})`;
}

export function formatBytes(bytes) {
  if (!bytes) return "0 B";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function statusLabel(status) {
  return RECEIPT_STATUS_LABELS[status] || status || "Unknown";
}

// Nested receipts (list price, discounts, final price) show how the final price adds up.
export function describeNestedItem(item, currency = "USD") {
  if (item?.list_price === null || item?.list_price === undefined) return null;
  const discount = Number(item.discount ?? 0);
  const reconciled =
    item.discount === null ||
    item.discount === undefined ||
    item.price_manually_edited ||
    Math.abs(item.list_price - discount - item.price) <= 0.01;
  const text =
    discount === 0
      ? `List ${formatMoney(item.list_price, currency)}`
      : `List ${formatMoney(item.list_price, currency)} − discounts ${formatMoney(discount, currency)}`;
  return { text, reconciled };
}

// "approve": address text exists but can't be used as a duplicate key yet.
// "revoke": a human approved this place name. null: nothing to offer.
export function addressApprovalAction(receipt) {
  if (!receipt?.address || !String(receipt.address).trim()) return null;
  if (receipt.address_approved) return "revoke";
  return receipt.address_key ? null : "approve";
}

export function getEnrichmentBadge(receipt) {
  const status = receipt?.enrichment_status || "local_ok";
  const label = receipt?.enrichment_label || receipt?.provider || "Local OK";
  return { status, label };
}

export function isEnrichmentActive(receipt) {
  const status = receipt?.enrichment_status || "local_ok";
  return status === "queued" || status === "enriching" || status === "deferred_offline";
}

export function hasActiveEnrichment(receipts) {
  return Array.isArray(receipts) && receipts.some(isEnrichmentActive);
}

export function renderEnrichmentBadgeHtml(receipt) {
  const { status, label } = getEnrichmentBadge(receipt);
  return `<span class="tag tag-enrich-${escapeHtml(status)}">${escapeHtml(label)}</span>`;
}

export function summarizeQueueCounts(items) {
  const counts = Object.fromEntries(QUEUE_STATUS_SPECS.map(([status]) => [status, 0]));
  for (const item of items || []) {
    if (counts[item?.status] !== undefined) counts[item.status] += 1;
  }
  return counts;
}

function isAutoCropEnabled() {
  return els.autocropToggle ? Boolean(els.autocropToggle.checked) : true;
}

function loadAutoCropPref() {
  if (!els.autocropToggle) return;
  try {
    const saved = localStorage.getItem(AUTOCROP_PREF_KEY);
    if (saved !== null) {
      els.autocropToggle.checked = saved === "true";
    }
  } catch {
    // Ignore storage access errors.
  }
}

function clearHighlightsForReceipt(receiptId) {
  const prefix = `${receiptId}:`;
  for (const key of Array.from(highlightsCache.keys())) {
    if (key.startsWith(prefix)) {
      highlightsCache.delete(key);
    }
  }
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
  els.networkPill.className = `status-tag ${online ? "status-online" : "status-offline"}`;
  els.networkLabel.textContent = online ? "Online" : "Offline";
}

export function isLikelySupportedImage(file) {
  if (!file) return false;
  if (file.type === "image/jpeg" || file.type === "image/jpg" || file.type === "image/png") return true;
  if (!file.type && /\.(jpe?g|png)$/i.test(file.name || "")) return true;
  return false;
}

export function isSupportedReceiptFile(file) {
  if (isLikelySupportedImage(file)) return true;
  if (!file) return false;
  if (file.type === "application/pdf" || file.type === "application/x-pdf") return true;
  if (!file.type && /\.pdf$/i.test(file.name || "")) return true;
  return false;
}

export function inferMimeType(file) {
  if (file?.type) return file.type;
  const name = (file?.name || "").toLowerCase();
  if (/\.pdf$/.test(name)) return "application/pdf";
  if (/\.png$/.test(name)) return "image/png";
  if (/\.jpe?g$/.test(name)) return "image/jpeg";
  return "application/octet-stream";
}

const queue = new OfflineCaptureQueue({
  preparePhoto: autoCropReceipt,
  onSynced(receipt) {
    const label = receipt.merchant || `Receipt #${receipt.id}`;
    if (receipt.duplicate) {
      showToast(`Already captured: ${label} (#${receipt.id})`, "warn");
    } else if (receipt.status === "unreadable") {
      showToast(`Uploaded ${label}, but image was unreadable. Open to retake`, "warn");
    } else {
      showToast(`Synced ${label} (${statusLabel(receipt.status)})`, "ok");
    }
    void refreshReceipts();
    if (state.activeReceiptId === receipt.id) {
      void openReceiptDetail(receipt.id);
    }
  },
});

// undefined means no change; null restores the original without adjustments.
async function reviewSavedPhoto(adjustedPhoto, originalPhoto) {
  const dialog = els.photoReview;
  if (!dialog?.showModal || photoReviewBusy) return undefined;
  photoReviewBusy = true;

  const preview = dialog.querySelector("canvas");
  const rotate = dialog.querySelector("[data-rotate]");
  const toggle = dialog.querySelector("[data-original]");
  let adjusted, original;
  try {
    adjusted = await loadImageFromBlob(adjustedPhoto);
    original = await loadImageFromBlob(originalPhoto);
    let turns = 0;
    let useOriginal = false;
    const image = () => useOriginal ? original.img : adjusted.img;
    const render = () => drawReceiptImage(preview, image(), turns, 800);
    render();
    rotate.onclick = () => {
      turns = (turns + 1) % 4;
      render();
    };
    toggle.onclick = () => {
      useOriginal = !useOriginal;
      turns = 0;
      toggle.textContent = useOriginal ? "Show adjusted" : "Show original";
      render();
    };
    dialog.returnValue = "";
    dialog.showModal();
    await new Promise((resolve) => dialog.addEventListener("close", resolve, { once: true }));
    if (dialog.returnValue !== "use" || (!useOriginal && !turns)) return undefined;
    if (!turns) return null;
    drawReceiptImage(preview, image(), turns);
    return await canvasToJpegBlob(preview);
  } finally {
    rotate.onclick = toggle.onclick = null;
    toggle.textContent = "Show original";
    preview.width = preview.height = 0;
    adjusted?.revoke();
    original?.revoke();
    photoReviewBusy = false;
  }
}

async function handleFiles(fileList) {
  const files = Array.from(fileList || []);
  if (!files.length) return;

  const provider = els.providerSelect.value || null;
  const cropEnabled = isAutoCropEnabled();

  const single = files.length === 1;
  let queued = 0;
  for (const file of files) {
    if (file.size > MAX_UPLOAD_BYTES) {
      showToast(`${file.name || "File"} exceeds 25 MB limit`, "err");
      continue;
    }

    if (!isSupportedReceiptFile(file)) {
      showToast(
        `${file.name || "File"} is not a JPG, PNG, or PDF. Queuing for server check`,
        "warn"
      );
    }

    try {
      const item = await queue.enqueue(file, {
        filename: file.name || "receipt.jpg",
        mimeType: inferMimeType(file),
        provider,
        needsPreparation: cropEnabled && isLikelySupportedImage(file),
      });
      queued += 1;
      if (single) showToast(
        navigator.onLine ? `Queued ${item.filename}` : `Saved ${item.filename} offline`,
        navigator.onLine ? "ok" : "warn"
      );
    } catch (err) {
      showToast(`Could not queue ${file.name || "photo"}: ${err?.message || "Storage error"}`, "err");
    }
  }

  if (!single && queued) {
    showToast(
      navigator.onLine ? `Queued ${queued} files` : `Saved ${queued} files offline`,
      navigator.onLine ? "ok" : "warn"
    );
  }

  if (queued) void queue.flush().catch(() => showToast("Queue paused. Try Sync now", "warn"));
}

function renderQueue(items) {
  const counts = summarizeQueueCounts(items);

  const tags = QUEUE_STATUS_SPECS
    .filter(([status]) => counts[status] > 0)
    .map(
      ([status, label]) =>
        `<span class="tag tag-${status}">${escapeHtml(label)} <span class="mono">${counts[status]}</span></span>`
    );

  els.queueSummary.innerHTML = tags.join("");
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
      const cropTag = item.croppedBlob ? " · photo adjusted" : item.needsPreparation ? " · auto-crop pending" : "";
      return `
        <li class="queue-item" data-id="${escapeHtml(item.id)}">
          <div class="queue-item-meta">
            <div class="queue-item-title">${escapeHtml(item.filename)}</div>
            <div class="queue-item-sub">
              <span class="tag tag-${escapeHtml(item.status)}">${escapeHtml(item.status)}</span>
              <span class="mono">${escapeHtml(formatBytes(item.sizeBytes))}</span>
              <span class="mono">#${escapeHtml(shortHash)}</span>${cropTag}${dupTag}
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
  syncEnrichmentPolling(state.receipts);
}

function renderReceipts() {
  const filtered =
    state.filter === "all"
      ? state.receipts
      : state.receipts.filter((r) => r.status === state.filter);

  els.receiptsCount.textContent = `${filtered.length} receipt${filtered.length === 1 ? "" : "s"}`;
  els.receiptsEmpty.hidden = filtered.length > 0;

  els.receiptsList.innerHTML = filtered
    .map((r) => {
      const merchant = r.merchant || `Receipt #${r.id}`;
      const dateStr = r.receipt_date || r.created_at?.slice(0, 10) || "No date";
      const itemCount = Array.isArray(r.line_items) ? r.line_items.length : 0;
      const retakeCue =
        r.status === "unreadable" ? `<span class="retake-cue">Retake needed</span>` : "";

      return `
        <button class="ledger-row" type="button" data-receipt-id="${r.id}">
          <div class="ledger-row-top">
            <span class="ledger-merchant">${escapeHtml(merchant)}</span>
            <span class="ledger-total">${escapeHtml(formatReceiptTotal(r))}</span>
          </div>
          <div class="ledger-row-meta">
            <span class="tag tag-${escapeHtml(r.status)}">${escapeHtml(statusLabel(r.status))}</span>
            <span class="mono">${escapeHtml(dateStr)}</span>
            <span class="mono">${itemCount} item${itemCount === 1 ? "" : "s"}</span>
            ${renderEnrichmentBadgeHtml(r)}
            ${retakeCue}
          </div>
        </button>
      `;
    })
    .join("");
}

function getConfiguredProviders() {
  const configured = state.providers.filter((p) => p.configured || p.is_default);
  if (configured.length) return configured;
  return [{ name: "ocria-nano", kind: "local", configured: true, is_default: true }];
}

async function loadProviders() {
  try {
    const res = await fetch("/api/providers");
    if (!res.ok) return;
    const data = await res.json();
    state.providers = Array.isArray(data.providers) ? data.providers : [];

    const savedPref = localStorage.getItem(PROVIDER_PREF_KEY);
    const configured = getConfiguredProviders();
    els.providerSelect.innerHTML = configured
      .map((p) => {
        const suffix = p.is_default ? " (default)" : ` (${p.kind})`;
        return `<option value="${escapeHtml(p.name)}">${escapeHtml(p.name + suffix)}</option>`;
      })
      .join("");
    if (savedPref && configured.some((p) => p.name === savedPref)) {
      els.providerSelect.value = savedPref;
    }
  } catch {
    // Offline: keep default option.
  }
}

function buildReprocessOptionsHtml(receipt) {
  const providers = getConfiguredProviders();
  const preferredName =
    state.reprocessChoice[receipt?.id] || els.providerSelect?.value || receipt?.provider;
  const preferred =
    providers.find((p) => p.name === preferredName)?.name ||
    providers.find((p) => p.name === "ocria-nano")?.name ||
    providers.find((p) => p.is_default)?.name ||
    providers[0]?.name ||
    "ocria-nano";

  return providers
    .map((p) => {
      const selected = p.name === preferred ? " selected" : "";
      return `<option value="${escapeHtml(p.name)}"${selected}>${escapeHtml(p.name)}</option>`;
    })
    .join("");
}

function renderHighlightsOverlay(layerEl, legendEl, inspectorEl, data) {
  const boxes = Array.isArray(data?.boxes) ? data.boxes : [];
  if (!boxes.length) {
    layerEl.innerHTML = "";
    layerEl.hidden = false;
    legendEl.hidden = true;
    inspectorEl.hidden = false;
    inspectorEl.innerHTML = `<span>No OCR bounding boxes returned for this receipt</span>`;
    return;
  }

  layerEl.innerHTML = boxes
    .map((box, idx) => {
      const left = Math.max(0, Math.min(100, (Number(box.x) || 0) * 100));
      const top = Math.max(0, Math.min(100, (Number(box.y) || 0) * 100));
      const width = Math.max(0.5, Math.min(100 - left, (Number(box.w) || 0) * 100));
      const height = Math.max(0.5, Math.min(100 - top, (Number(box.h) || 0) * 100));
      const kind = box.kind || "text";
      const label = `${KIND_LABELS[kind] || kind}: ${box.text || ""}`;
      return `<button type="button" class="hl-box" data-kind="${escapeHtml(kind)}" data-box-index="${idx}" style="left:${left.toFixed(3)}%;top:${top.toFixed(3)}%;width:${width.toFixed(3)}%;height:${height.toFixed(3)}%" aria-label="${escapeHtml(label)}"></button>`;
    })
    .join("");

  const presentKinds = new Set(boxes.map((b) => b.kind || "text"));
  legendEl.innerHTML = HIGHLIGHT_KINDS.filter((k) => presentKinds.has(k.kind))
    .map(
      (k) =>
        `<span class="hl-legend-item"><span class="hl-swatch" style="background-color:${k.color}"></span>${escapeHtml(k.label)}</span>`
    )
    .join("");

  layerEl.hidden = false;
  legendEl.hidden = false;
  inspectorEl.hidden = false;
  inspectorEl.innerHTML = `<span>${boxes.length} box${boxes.length === 1 ? "" : "es"} detected. Select a box to inspect OCR text</span>`;

  layerEl.onclick = (e) => {
    const btn = e.target.closest(".hl-box");
    if (!btn) return;
    const idx = Number(btn.dataset.boxIndex);
    const box = boxes[idx];
    if (!box) return;
    for (const other of layerEl.querySelectorAll(".hl-box.selected")) {
      other.classList.remove("selected");
    }
    btn.classList.add("selected");
    const kindLabel = KIND_LABELS[box.kind] || box.kind || "Text";
    const confText =
      typeof box.confidence === "number" && !Number.isNaN(box.confidence)
        ? `${Math.round(box.confidence <= 1 ? box.confidence * 100 : box.confidence)}%`
        : "—";
    inspectorEl.innerHTML = `
      <span class="tag">${escapeHtml(kindLabel)}</span>
      <span class="mono">${escapeHtml(confText)}</span>
      <span class="hl-inspector-text">"${escapeHtml(box.text || "")}"</span>
    `;
  };
}

function nestedItemHtml(item, currency) {
  const nested = describeNestedItem(item, currency);
  if (!nested) return "";
  const warn = nested.reconciled ? "" : ' <span class="tag tag-failed">Doesn\'t add up</span>';
  return `<div class="item-norm-sub mono-meta">${escapeHtml(nested.text)}${warn}</div>`;
}

function renderAddressApprovalHtml(receipt) {
  const action = addressApprovalAction(receipt);
  if (action === "approve") {
    return `<button class="btn btn-ghost btn-sm" type="button" id="detail-address-approval-btn" data-approval="approve" title="Use this place name to check for duplicates">Approve as location</button>`;
  }
  if (action === "revoke") {
    return `<span class="tag tag-enrich-enriched">Approved location</span> <button class="btn btn-ghost btn-sm" type="button" id="detail-address-approval-btn" data-approval="revoke">Revoke</button>`;
  }
  return "";
}

async function toggleAddressApproval(receipt, action) {
  if (detailActionBusy) return;
  if (!navigator.onLine) {
    showToast("You are offline. Address approval requires a connection", "err");
    return;
  }
  detailActionBusy = true;
  try {
    const res = await fetch(`/api/receipts/${receipt.id}/address-approval`, {
      method: action === "approve" ? "PUT" : "DELETE",
    });
    if (!res.ok) {
      const errBody = await res.json().catch(() => null);
      throw new Error(errBody?.detail || `HTTP ${res.status}`);
    }
    const updated = await res.json();
    void refreshReceipts();
    detailActionBusy = false;
    if (state.activeReceiptId === receipt.id) renderReceiptDetail(updated);
    showToast(
      action === "approve" ? "Address approved for duplicate checks" : "Address approval revoked",
      "ok"
    );
  } catch (err) {
    showToast(`Address approval failed: ${err.message}`, "err");
  } finally {
    detailActionBusy = false;
  }
}

function renderReceiptDetail(receipt) {
  detailRenderSeq += 1;
  state.activeReceiptId = receipt.id;
  state.activeReceipt = receipt;
  els.detailTitle.textContent = receipt.merchant || `Receipt #${receipt.id}`;
  els.detailStatusBadge.className = `tag tag-${receipt.status}`;
  els.detailStatusBadge.textContent = statusLabel(receipt.status);

  const banners = [];
  if (receipt.status === "unreadable") {
    banners.push(`
      <div class="alert-banner alert-err">
        <strong>Unreadable receipt:</strong>
        ${escapeHtml(receipt.unreadable_reason || "OCR could not read enough text from this photo.")}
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
  if (receipt.enrichment_error) {
    banners.push(`
      <div class="alert-banner alert-warn">
        <strong>Provider note:</strong>
        ${escapeHtml(receipt.enrichment_error)}
      </div>
    `);
  }
  if (receipt.normalization_failed) {
    banners.push(`
      <div class="alert-banner alert-warn">
        <strong>Normalization failed:</strong>
        Raw OCR line items were preserved.${receipt.normalization_error ? ` (${escapeHtml(receipt.normalization_error)})` : ""}
      </div>
    `);
  }
  if (receipt.totals_mismatch) {
    banners.push(`
      <div class="alert-banner alert-warn">
        <strong>Totals mismatch:</strong>
        ${escapeHtml(receipt.totals_mismatch_reason || "Items do not reconcile with total.")}
      </div>
    `);
  }
  if (receipt.duplicate_status === "skipped_missing_fields") {
    banners.push(`
      <div class="alert-banner alert-warn">
        <strong>Duplicate check skipped:</strong>
        ${escapeHtml(receipt.duplicate_skip_reason || "Missing required fields.")}
      </div>
    `);
  }
  if (receipt.missing_image) {
    banners.push(`
      <div class="alert-banner alert-warn">
        <strong>Missing image:</strong>
        Stored file was not found on disk. Re-attach the receipt file to restore it.
      </div>
    `);
  }

  const dupBarHtml =
    receipt.duplicate_status === "suspected_duplicate"
      ? `
        <div class="dup-bar">
          <span><strong>Suspected duplicate</strong> of receipt #${escapeHtml(String(receipt.duplicate_of_receipt_id ?? "?"))}: same street address, date and total. Compare them before deleting either.</span>
          <div id="dup-compare" class="dup-compare">Loading the other receipt…</div>
          <div class="danger-row">
            <button class="btn btn-secondary btn-sm" type="button" id="dup-keep-both-btn">Keep both</button>
            <button class="btn btn-ghost btn-sm" type="button" id="dup-delete-btn">Delete #${receipt.id} (this one)</button>
            <button class="btn btn-ghost btn-sm" type="button" id="dup-delete-other-btn" hidden>Delete #${escapeHtml(String(receipt.duplicate_of_receipt_id ?? "?"))} (the other)</button>
          </div>
        </div>
      `
      : "";

  const storeTypeLabel =
    receipt.store_type === "grocery"
      ? "Grocery"
      : receipt.store_type === "restaurant"
      ? "Restaurant"
      : "Other";

  const providerLabel = receipt.fallback_from
    ? `${receipt.provider} (fallback from ${receipt.fallback_from})`
    : receipt.provider;

  const items = Array.isArray(receipt.line_items) ? receipt.line_items : [];
  const multiChunk = (receipt.chunks_total || 1) > 1;
  const itemsHtml = items.length
    ? `
      <div>
        <h3 class="items-section-title">Line items <span class="mono-meta">(${items.length})</span></h3>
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
                const chunkTag = multiChunk
                  ? ` <span class="tag mono">C${(it.chunk_index ?? 0) + 1}</span>`
                  : "";
                const hierLabel = [it.parent_category, it.subcategory].filter(Boolean).join(" › ");
                let normMetaHtml = "";
                if (it.normalization_status === "matched" && it.canonical_name) {
                  const scopeHtml =
                    it.item_type === "restaurant" && it.restaurant_scope_key
                      ? ` <span class="norm-scope mono" title="${escapeHtml(it.restaurant_scope_key)}">location-scoped</span>`
                      : "";
                  normMetaHtml = `
                    <div class="item-norm-sub">
                      <span class="norm-canonical">${escapeHtml(it.canonical_name)}</span>
                      ${hierLabel ? `<span class="tag">${escapeHtml(hierLabel)}</span>` : ""}
                      ${scopeHtml}
                    </div>
                  `;
                } else if (it.normalization_status === "unknown") {
                  normMetaHtml = `<div class="item-norm-sub"><span class="tag tag-pending">Unknown</span></div>`;
                } else if (it.normalization_status === "failed") {
                  normMetaHtml = `<div class="item-norm-sub"><span class="tag tag-failed">Norm failed</span></div>`;
                }
                return `
                  <tr>
                    <td>
                      <div>${escapeHtml(it.name)}${chunkTag}</div>
                      ${normMetaHtml}
                      ${nestedItemHtml(it, receipt.currency)}
                    </td>
                    <td class="mono">${escapeHtml(qtyText)}</td>
                    <td class="num">${escapeHtml(formatMoney(it.price, receipt.currency))}</td>
                  </tr>
                `;
              })
              .join("")}
          </tbody>
        </table>
      </div>
    `
    : `<p class="empty-inline">No line items extracted</p>`;

  const chunksHtml =
    multiChunk && Array.isArray(receipt.chunks) && receipt.chunks.length
      ? `
        <details class="collapsible">
          <summary>Chunk details (${receipt.chunks_succeeded}/${receipt.chunks_total} OK)</summary>
          <ul class="queue-list">
            ${receipt.chunks
              .map(
                (ch) => `
              <li class="queue-item">
                <div class="queue-item-meta">
                  <div class="queue-item-title">
                    Chunk ${ch.chunk_index + 1} <span class="mono">(y: ${ch.y_start}–${ch.y_end})</span>
                    <span class="tag tag-${ch.status === "ok" ? "ok" : "failed"}">${escapeHtml(ch.status)}</span>
                  </div>
                  <div class="queue-item-sub">
                    <span class="mono">${ch.item_count} items</span>
                    <span class="mono">Total ${escapeHtml(formatMoney(ch.extracted_total, receipt.currency))}</span>
                  </div>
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
      <summary>Raw OCR text</summary>
      <pre class="raw-text">${escapeHtml(receipt.raw_text || "(empty)")}</pre>
    </details>
  `;

  const isPdf = receipt.mime_type === "application/pdf";
  const baseImgUrl = receipt.image_url || `/api/receipts/${receipt.id}/image`;
  const imgUrl = `/api/receipts/${receipt.id}/preview?v=${encodeURIComponent(receipt.updated_at || Date.now())}`;
  const pdfLinkHtml = isPdf
    ? `<a class="btn btn-ghost btn-sm" href="${escapeHtml(baseImgUrl)}" target="_blank" rel="noopener">Open PDF</a>`
    : "";

  els.detailBody.innerHTML = `
    ${banners.join("")}
    ${dupBarHtml}
    <div class="detail-store-strip">
      <span class="tag">${escapeHtml(storeTypeLabel)}</span>
      ${receipt.is_manual_edit ? `<span class="tag tag-ok">Sticky edit</span>` : ""}
      ${receipt.totals_mismatch ? `<span class="tag tag-partial">Totals mismatch</span>` : ""}
      ${receipt.missing_image ? `<span class="tag tag-failed">Missing image</span>` : ""}
      ${renderEnrichmentBadgeHtml(receipt)}
    </div>
    <div class="detail-actions-bar" aria-label="Receipt actions">
      <div class="detail-actions-group">
        <button class="btn btn-secondary btn-sm" type="button" id="detail-retake-camera-btn">
          ${ICONS.camera}
          <span>Retake photo</span>
        </button>
        <button class="btn btn-secondary btn-sm" type="button" id="detail-retake-file-btn">
          ${ICONS.image}
          <span>Replace file</span>
        </button>
        ${
          receipt.missing_image
            ? `<button class="btn btn-primary btn-sm" type="button" id="detail-reattach-btn">Re-attach file</button>`
            : ""
        }
        <button class="btn btn-secondary btn-sm" type="button" id="detail-edit-toggle-btn">${state.editMode ? "Cancel edit" : "Edit fields & items"}</button>
        ${
          state.confirmDelete
            ? `<span class="danger-row"><button class="btn btn-primary btn-sm" type="button" id="detail-delete-confirm-btn">Confirm delete</button><button class="btn btn-ghost btn-sm" type="button" id="detail-delete-cancel-btn">Cancel</button></span>`
            : `<button class="btn btn-ghost btn-sm" type="button" id="detail-delete-btn">Delete receipt</button>`
        }
      </div>
      <div class="detail-actions-group">
        <label class="sr-only" for="reprocess-provider-select">Reprocess provider</label>
        <select id="reprocess-provider-select" class="select-control" aria-label="Reprocess provider">
          ${buildReprocessOptionsHtml(receipt)}
        </select>
        <button class="btn btn-primary btn-sm" type="button" id="detail-reprocess-btn">
          ${ICONS.refresh}
          <span>Reprocess</span>
        </button>
      </div>
    </div>

    <div class="detail-grid">
      <div class="photo-panel">
        <div class="photo-panel-bar">
          <span class="subsection-title">${isPdf ? "Receipt PDF" : "Receipt photo"}</span>
          <div class="photo-panel-actions">
            ${pdfLinkHtml}
            ${!isPdf && !receipt.missing_image ? `<button class="btn btn-secondary btn-sm" type="button" id="detail-rotate-btn">Adjust photo</button>` : ""}
            <button class="btn btn-secondary btn-sm" type="button" id="detail-highlights-btn" aria-pressed="false">
              ${ICONS.scan}
              <span id="detail-highlights-label">Show scan highlights</span>
            </button>
          </div>
        </div>
        <div class="photo-stage">
          <div class="photo-overlay-wrap">
            <img class="detail-image" src="${escapeHtml(imgUrl)}" alt="Receipt #${receipt.id}" onerror="this.hidden=true">
            <div class="hl-layer" id="detail-hl-layer" hidden></div>
          </div>
        </div>
        <div class="hl-legend" id="detail-hl-legend" hidden></div>
        <div class="hl-inspector" id="detail-hl-inspector" hidden></div>
      </div>

      <div class="ledger-panel">
        ${
          state.editMode
            ? `
          <form id="receipt-edit-form" class="edit-panel">
            <div class="edit-grid">
              <div class="edit-field"><label for="edit-merchant">Merchant</label><input id="edit-merchant" value="${escapeHtml(receipt.merchant || "")}"></div>
              <div class="edit-field"><label for="edit-date">Date</label><input id="edit-date" value="${escapeHtml(receipt.receipt_date || "")}"></div>
              <div class="edit-field"><label for="edit-address">Address</label><input id="edit-address" value="${escapeHtml(receipt.address || "")}"></div>
              <div class="edit-field"><label for="edit-subtotal">Subtotal</label><input id="edit-subtotal" type="number" step="0.01" value="${receipt.subtotal ?? ""}"></div>
              <div class="edit-field"><label for="edit-tax">Tax</label><input id="edit-tax" type="number" step="0.01" value="${receipt.tax ?? ""}"></div>
              <div class="edit-field"><label for="edit-total">Total</label><input id="edit-total" type="number" step="0.01" value="${receipt.total ?? ""}"></div>
            </div>
            <div class="edit-items-list">
              ${items
                .map(
                  (it) => `
                <div class="edit-item-row" data-edit-item-id="${it.id ?? ""}" data-edit-item-pos="${it.position ?? 0}">
                  <input class="edit-item-name" value="${escapeHtml(it.name)}" aria-label="Item name">
                  <input class="edit-item-price" type="number" step="0.01" value="${it.price ?? ""}" aria-label="Item price">
                  <button class="btn btn-ghost btn-sm edit-item-remove" type="button">Remove</button>
                </div>
              `
                )
                .join("")}
            </div>
            <button class="btn btn-secondary btn-sm" type="button" id="edit-add-item-btn">Add item</button>
            <button class="btn btn-primary btn-sm" type="submit">Save sticky edits</button>
          </form>
        `
            : ""
        }
        <div class="fields-grid">
          <div class="field-box"><div class="field-label">Merchant</div><div class="field-value">${escapeHtml(receipt.merchant || "—")}</div></div>
          <div class="field-box"><div class="field-label">Date</div><div class="field-value mono">${escapeHtml(receipt.receipt_date || "—")}</div></div>
          <div class="field-box"><div class="field-label">Address</div><div class="field-value">${escapeHtml(receipt.address || "—")}</div>${renderAddressApprovalHtml(receipt)}</div>
          <div class="field-box"><div class="field-label">Card last 4</div><div class="field-value mono">${escapeHtml(receipt.card_last4 ? `•••• ${receipt.card_last4}` : "—")}</div></div>
          <div class="field-box"><div class="field-label">Subtotal</div><div class="field-value mono">${escapeHtml(formatMoney(receipt.subtotal, receipt.currency))}</div></div>
          <div class="field-box"><div class="field-label">Tax</div><div class="field-value mono">${escapeHtml(formatMoney(receipt.tax, receipt.currency))}</div></div>
          <div class="field-box"><div class="field-label">Fees</div><div class="field-value mono">${escapeHtml(formatMoney(receipt.fees, receipt.currency))}</div></div>
          <div class="field-box field-box-total"><div class="field-label">Total</div><div class="field-value mono">${escapeHtml(formatReceiptTotal(receipt))}</div></div>
          <div class="field-box"><div class="field-label">Provider</div><div class="field-value">${escapeHtml(providerLabel)}</div></div>
          <div class="field-box"><div class="field-label">Image</div><div class="field-value mono">${escapeHtml(formatBytes(receipt.image_size_bytes))} · #${escapeHtml((receipt.image_sha256 || "").slice(0, 8))}</div></div>
        </div>
        <div class="perforation" aria-hidden="true"></div>
        ${itemsHtml}
        ${chunksHtml}
        ${rawTextHtml}
      </div>
    </div>
  `;

  els.detailModal.hidden = false;

  const retakeCamBtn = document.getElementById("detail-retake-camera-btn");
  const retakeFileBtn = document.getElementById("detail-retake-file-btn");
  const reprocessSelect = document.getElementById("reprocess-provider-select");
  reprocessSelect?.addEventListener("change", () => {
    state.reprocessChoice[receipt.id] = reprocessSelect.value;
  });

  const reprocessBtn = document.getElementById("detail-reprocess-btn");
  const addressApprovalBtn = document.getElementById("detail-address-approval-btn");
  addressApprovalBtn?.addEventListener("click", () =>
    void toggleAddressApproval(receipt, addressApprovalBtn.dataset.approval)
  );
  const highlightsBtn = document.getElementById("detail-highlights-btn");
  document.getElementById("detail-rotate-btn")?.addEventListener("click", () =>
    void updateReceiptPhoto(null, { previewUrl: imgUrl, originalUrl: baseImgUrl })
  );
  const highlightsLabel = document.getElementById("detail-highlights-label");
  const hlLayer = document.getElementById("detail-hl-layer");
  const hlLegend = document.getElementById("detail-hl-legend");
  const hlInspector = document.getElementById("detail-hl-inspector");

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
  const reattachBtn = document.getElementById("detail-reattach-btn");
  if (reattachBtn && els.reattachFileInput) {
    reattachBtn.addEventListener("click", () => {
      els.reattachFileInput.value = "";
      els.reattachFileInput.click();
    });
  }
  const editToggleBtn = document.getElementById("detail-edit-toggle-btn");
  if (editToggleBtn) {
    editToggleBtn.addEventListener("click", () => {
      state.editMode = !state.editMode;
      renderReceiptDetail(receipt);
    });
  }
  const editForm = document.getElementById("receipt-edit-form");
  if (editForm) {
    editForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const submit = editForm.querySelector('button[type="submit"]');
      submit.disabled = true;
      try {
        await saveReceiptEdits(receipt.id);
      } finally {
        submit.disabled = false;
      }
    });
    const itemList = editForm.querySelector(".edit-items-list");
    document.getElementById("edit-add-item-btn").addEventListener("click", () => {
      itemList.insertAdjacentHTML(
        "beforeend",
        `<div class="edit-item-row" data-edit-item-new>
          <input class="edit-item-name" aria-label="Item name" placeholder="Item name" required>
          <input class="edit-item-price" type="number" step="0.01" aria-label="Item price" placeholder="Price">
          <button class="btn btn-ghost btn-sm edit-item-remove" type="button">Remove</button>
        </div>`
      );
      itemList.lastElementChild.querySelector("input").focus();
    });
    itemList.addEventListener("click", (e) => {
      const button = e.target.closest(".edit-item-remove");
      if (!button) return;
      const row = button.closest(".edit-item-row");
      // Unsaved rows just disappear; saved rows are marked until the form is saved.
      if (row.hasAttribute("data-edit-item-new")) {
        row.remove();
        return;
      }
      const removed = row.toggleAttribute("data-edit-item-removed");
      row.querySelectorAll("input").forEach((input) => (input.disabled = removed));
      button.textContent = removed ? "Undo" : "Remove";
    });
  }
  const dupKeepBtn = document.getElementById("dup-keep-both-btn");
  if (dupKeepBtn) {
    dupKeepBtn.addEventListener("click", () => void resolveDuplicateAction(receipt.id, "keep_both"));
  }
  const dupDeleteBtn = document.getElementById("dup-delete-btn");
  if (dupDeleteBtn) {
    dupDeleteBtn.addEventListener("click", () => {
      if (!window.confirm(`Delete receipt #${receipt.id} and keep #${receipt.duplicate_of_receipt_id}?`)) return;
      void resolveDuplicateAction(receipt.id, "delete_duplicate");
    });
  }
  if (receipt.duplicate_status === "suspected_duplicate") {
    void showDuplicateComparison(receipt);
  }
  const delBtn = document.getElementById("detail-delete-btn");
  if (delBtn) {
    delBtn.addEventListener("click", () => {
      state.confirmDelete = true;
      renderReceiptDetail(receipt);
    });
  }
  const delCancelBtn = document.getElementById("detail-delete-cancel-btn");
  if (delCancelBtn) {
    delCancelBtn.addEventListener("click", () => {
      state.confirmDelete = false;
      renderReceiptDetail(receipt);
    });
  }
  const delConfirmBtn = document.getElementById("detail-delete-confirm-btn");
  if (delConfirmBtn) {
    delConfirmBtn.addEventListener("click", () => void deleteReceiptById(receipt.id));
  }
  if (reprocessBtn) {
    reprocessBtn.addEventListener("click", async () => {
      if (detailActionBusy) return;
      if (!navigator.onLine) {
        showToast("You are offline. Reprocess requires a connection", "err");
        return;
      }
      const sel = document.getElementById("reprocess-provider-select");
      const target = sel ? sel.value : "ocria-nano";
      const receiptId = receipt.id;
      const seq = detailRenderSeq;
      detailActionBusy = true;
      reprocessBtn.disabled = true;
      if (retakeCamBtn) retakeCamBtn.disabled = true;
      if (retakeFileBtn) retakeFileBtn.disabled = true;
      reprocessBtn.querySelector("span").textContent = "Reprocessing...";
      try {
        const res = await fetch(
          `/api/receipts/${receiptId}/reprocess?provider=${encodeURIComponent(target)}`,
          { method: "POST" }
        );
        if (!res.ok) {
          const errBody = await res.json().catch(() => null);
          throw new Error(errBody?.detail || `HTTP ${res.status}`);
        }
        const updated = await res.json();
        clearHighlightsForReceipt(receiptId);
        void refreshReceipts();
        if (state.activeReceiptId !== receiptId || detailRenderSeq !== seq) return;
        if (updated.fallback_from) {
          showToast(
            `Reprocessed #${updated.id} with fallback ${updated.provider} (${updated.enrichment_error || `${updated.fallback_from} failed`})`,
            "warn"
          );
        } else {
          showToast(`Reprocessed receipt #${updated.id} with ${updated.provider}`, "ok");
        }
        detailActionBusy = false;
        renderReceiptDetail(updated);
      } catch (err) {
        showToast(`Reprocess failed: ${err.message}`, "err");
      } finally {
        detailActionBusy = false;
        if (state.activeReceiptId === receiptId && detailRenderSeq === seq) {
          reprocessBtn.disabled = false;
          if (retakeCamBtn) retakeCamBtn.disabled = false;
          if (retakeFileBtn) retakeFileBtn.disabled = false;
          reprocessBtn.querySelector("span").textContent = "Reprocess";
        }
      }
    });
  }
  if (highlightsBtn && hlLayer && hlLegend && hlInspector) {
    highlightsBtn.addEventListener("click", async () => {
      const currentlyOn = highlightsBtn.getAttribute("aria-pressed") === "true";
      if (currentlyOn) {
        highlightsBtn.setAttribute("aria-pressed", "false");
        highlightsLabel.textContent = "Show scan highlights";
        hlLayer.hidden = true;
        hlLegend.hidden = true;
        hlInspector.hidden = true;
        return;
      }

      const cacheKey = `${receipt.id}:${receipt.updated_at || ""}`;
      if (highlightsCache.has(cacheKey)) {
        highlightsBtn.setAttribute("aria-pressed", "true");
        highlightsLabel.textContent = "Hide scan highlights";
        renderHighlightsOverlay(hlLayer, hlLegend, hlInspector, highlightsCache.get(cacheKey));
        return;
      }

      if (!navigator.onLine) {
        showToast("You are offline. Scan highlights require a connection", "err");
        return;
      }

      const seq = detailRenderSeq;
      highlightsBtn.disabled = true;
      highlightsLabel.textContent = "Scanning boxes...";
      try {
        const res = await fetch(`/api/receipts/${receipt.id}/highlights`);
        if (!res.ok) {
          const errBody = await res.json().catch(() => null);
          throw new Error(errBody?.detail || `HTTP ${res.status}`);
        }
        const data = await res.json();
        highlightsCache.set(cacheKey, data);
        if (state.activeReceiptId !== receipt.id || detailRenderSeq !== seq) return;
        highlightsBtn.setAttribute("aria-pressed", "true");
        highlightsLabel.textContent = "Hide scan highlights";
        renderHighlightsOverlay(hlLayer, hlLegend, hlInspector, data);
      } catch (err) {
        if (state.activeReceiptId === receipt.id && detailRenderSeq === seq) {
          showToast(`Could not load scan highlights: ${err.message}`, "err");
          highlightsBtn.setAttribute("aria-pressed", "false");
          highlightsLabel.textContent = "Show scan highlights";
        }
      } finally {
        if (state.activeReceiptId === receipt.id && detailRenderSeq === seq) {
          highlightsBtn.disabled = false;
        }
      }
    });
  }
}

async function openReceiptDetail(id) {
  state.editMode = false;
  state.confirmDelete = false;
  const cached = state.receipts.find((r) => r.id === id);
  if (cached) {
    renderReceiptDetail(cached);
  } else {
    state.activeReceiptId = id;
    detailRenderSeq += 1;
  }
  const seq = detailRenderSeq;
  if (!navigator.onLine) return;

  try {
    const res = await fetch(`/api/receipts/${id}`);
    if (res.ok) {
      const fresh = await res.json();
      if (state.activeReceiptId !== id || detailRenderSeq !== seq) return;
      renderReceiptDetail(fresh);
    }
  } catch {
    // Keep cached view when offline.
  }
}

async function fetchReceiptPhoto(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Could not load receipt photo (HTTP ${response.status})`);
  return response.blob();
}

async function updateReceiptPhoto(file, { previewUrl, originalUrl } = {}) {
  if ((!file && !previewUrl) || !state.activeReceiptId || detailActionBusy) return;
  if (!navigator.onLine) {
    showToast("You are offline. Updating a saved receipt photo requires a connection", "err");
    return;
  }

  const receiptId = state.activeReceiptId;
  const seq = detailRenderSeq;
  detailActionBusy = true;
  const buttons = els.detailBody.querySelectorAll(
    "#detail-retake-camera-btn, #detail-retake-file-btn, #detail-reprocess-btn, #detail-rotate-btn"
  );
  for (const button of buttons) button.disabled = true;
  const isCurrent = () => state.activeReceiptId === receiptId && detailRenderSeq === seq;

  try {
    let croppedBlob = null;
    if (previewUrl) {
      const [original, preview] = await Promise.all([
        fetchReceiptPhoto(originalUrl), fetchReceiptPhoto(previewUrl),
      ]);
      if (!isCurrent()) return;
      croppedBlob = await reviewSavedPhoto(preview, original);
      if (croppedBlob === undefined) return;
      file = original;
    } else if (isAutoCropEnabled() && isLikelySupportedImage(file)) {
      croppedBlob = await autoCropReceipt(file);
    }
    if (!isCurrent()) return;
    const formData = new FormData();
    formData.append("file", file, file.name || "retake.jpg");
    if (croppedBlob) formData.append("cropped_file", croppedBlob, "cropped.jpg");

    const provider = els.providerSelect.value;
    const url = provider
      ? `/api/receipts/${receiptId}/retake?provider=${encodeURIComponent(provider)}`
      : `/api/receipts/${receiptId}/retake`;

    showToast(previewUrl ? "Saving receipt photo..." : "Uploading replacement photo...", "ok");
    const res = await fetch(url, { method: "POST", body: formData });
    if (!res.ok) {
      const errBody = await res.json().catch(() => null);
      throw new Error(errBody?.detail || `Retake failed (HTTP ${res.status})`);
    }
    const updated = await res.json();
    clearHighlightsForReceipt(receiptId);
    void refreshReceipts();
    if (!isCurrent()) return;
    showToast(`Updated receipt #${updated.id} (${statusLabel(updated.status)})`, "ok");
    detailActionBusy = false;
    renderReceiptDetail(updated);
  } catch (err) {
    showToast(err.message, "err");
  } finally {
    detailActionBusy = false;
    if (isCurrent()) {
      for (const button of buttons) button.disabled = false;
    }
  }
}

function closeDetailModal() {
  detailRenderSeq += 1;
  detailActionBusy = false;
  state.editMode = false;
  state.confirmDelete = false;
  state.activeReceipt = null;
  els.detailModal.hidden = true;
  state.activeReceiptId = null;
}

function bindEvents() {
  window.addEventListener("online", () => {
    updateNetworkStatus();
    syncEnrichmentPolling(state.receipts);
  });
  window.addEventListener("offline", () => {
    updateNetworkStatus();
    syncEnrichmentPolling(state.receipts);
  });

  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !els.photoReview?.open && !els.detailModal.hidden) {
      closeDetailModal();
    }
  });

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

  if (els.autocropToggle) {
    els.autocropToggle.addEventListener("change", () => {
      try {
        localStorage.setItem(AUTOCROP_PREF_KEY, String(els.autocropToggle.checked));
      } catch {
        // Ignore storage errors.
      }
    });
  }

  els.snapBtn.addEventListener("click", () => {
    els.cameraInput.value = "";
    els.cameraInput.click();
  });
  els.chooseBtn.addEventListener("click", () => {
    els.fileInput.value = "";
    els.fileInput.click();
  });

  els.batchChooseBtn.addEventListener("click", () => {
    els.batchFilesInput.value = "";
    els.batchFilesInput.click();
  });
  els.batchFilesInput.addEventListener("change", async (e) => {
    const files = Array.from(e.target.files || []);
    if (!files.length) return;
    document.getElementById("queue-section").scrollIntoView({ behavior: "smooth" });
    await handleFiles(files);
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
      showToast("Backend unreachable. Queued items kept offline", "warn");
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

  for (const tab of els.filterTabs) {
    tab.addEventListener("click", () => {
      state.filter = tab.dataset.filter || "all";
      for (const t of els.filterTabs) {
        const active = t === tab;
        t.classList.toggle("active", active);
        t.setAttribute("aria-selected", String(active));
      }
      renderReceipts();
    });
  }

  if (els.navReceiptsTab) {
    els.navReceiptsTab.addEventListener("click", () => showSection("receipts"));
  }
  if (els.navBacklogTab) {
    els.navBacklogTab.addEventListener("click", () => showSection("backlog"));
  }
  if (els.navDashboardTab) {
    els.navDashboardTab.addEventListener("click", () => showSection("dashboard"));
  }
  if (els.navBackupTab) {
    els.navBackupTab.addEventListener("click", () => showSection("backup"));
  }
  if (els.backupDownloadBtn) {
    els.backupDownloadBtn.addEventListener("click", () => {
      window.location.href = "/api/backup/export";
    });
  }
  if (els.backupRestoreForm) {
    els.backupRestoreForm.addEventListener("submit", (e) => {
      e.preventDefault();
      const file = els.backupFileInput?.files?.[0];
      if (!file) return;
      if (
        !window.confirm(
          "Restoring a backup will overwrite the current database and matching images. Continue?"
        )
      ) {
        return;
      }
      void restorePairedBackup(file);
    });
  }
  if (els.dashboardFilterForm) {
    els.dashboardFilterForm.addEventListener("submit", (e) => {
      e.preventDefault();
      void loadDashboard();
    });
  }
  if (els.dashClearBtn) {
    els.dashClearBtn.addEventListener("click", () => {
      if (els.dashQInput) els.dashQInput.value = "";
      if (els.dashFromInput) els.dashFromInput.value = "";
      if (els.dashToInput) els.dashToInput.value = "";
      void loadDashboard();
    });
  }
  for (const tab of els.backlogFilterTabs || []) {
    tab.addEventListener("click", () => {
      state.backlogReason = tab.dataset.backlogReason || "all";
      for (const t of els.backlogFilterTabs) {
        const active = t === tab;
        t.classList.toggle("active", active);
        t.setAttribute("aria-selected", String(active));
      }
      void loadBacklog();
    });
  }
  if (els.checkImagesBtn) {
    els.checkImagesBtn.addEventListener("click", () => void checkMissingImages());
  }
  if (els.reattachFileInput) {
    els.reattachFileInput.addEventListener("change", async (e) => {
      const file = e.target.files?.[0];
      if (file && state.activeReceiptId) {
        await reattachReceiptFile(state.activeReceiptId, file);
      }
    });
  }
  if (els.backlogList) {
    els.backlogList.addEventListener("click", (e) => {
      const approveBtn = e.target.closest("button[data-backlog-approve]");
      if (approveBtn) {
        void approveBacklogReceipt(Number(approveBtn.dataset.backlogApprove));
        return;
      }
      const reprocessBtn = e.target.closest("button[data-backlog-reprocess]");
      if (reprocessBtn) {
        void reprocessBacklogReceipt(reprocessBtn);
        return;
      }
      const rejectBtn = e.target.closest("button[data-backlog-reject]");
      if (rejectBtn) {
        void rejectBacklogReceipt(Number(rejectBtn.dataset.backlogReject));
        return;
      }
      const reopenBtn = e.target.closest("button[data-backlog-reopen]");
      if (reopenBtn) {
        void reopenBacklogReceipt(Number(reopenBtn.dataset.backlogReopen));
        return;
      }
      const inspectBtn = e.target.closest("button[data-backlog-inspect]");
      if (inspectBtn) {
        void openReceiptDetail(Number(inspectBtn.dataset.backlogInspect));
      }
    });
  }
  if (els.aliasSuggestionsBanner) {
    els.aliasSuggestionsBanner.addEventListener("click", (e) => {
      const promoteBtn = e.target.closest("button[data-promote-suggestion]");
      if (promoteBtn) {
        void promoteAliasSuggestion(Number(promoteBtn.dataset.promoteSuggestion));
        return;
      }
      const dismissBtn = e.target.closest("button[data-dismiss-suggestion]");
      if (dismissBtn) {
        void dismissAliasSuggestion(Number(dismissBtn.dataset.dismissSuggestion));
      }
    });
  }

  els.receiptsList.addEventListener("click", (e) => {
    const row = e.target.closest("[data-receipt-id]");
    if (!row) return;
    const id = Number(row.dataset.receiptId);
    if (id) void openReceiptDetail(id);
  });

  els.modalCloseBtn.addEventListener("click", closeDetailModal);
  els.detailModal.addEventListener("click", (e) => {
    if (e.target === els.detailModal) {
      closeDetailModal();
    }
  });

  els.retakeCameraInput.addEventListener("change", (e) => void updateReceiptPhoto(e.target.files?.[0]));
  els.retakeFileInput.addEventListener("change", (e) => void updateReceiptPhoto(e.target.files?.[0]));


  queue.on("change", (e) => renderQueue(e.detail?.items || []));
}

async function refreshActiveReceiptQuietly(id) {
  if (!navigator.onLine || detailActionBusy) return;
  const seq = detailRenderSeq;
  try {
    const res = await fetch(`/api/receipts/${id}`);
    if (!res.ok) return;
    const fresh = await res.json();
    if (
      state.activeReceiptId !== id ||
      detailRenderSeq !== seq ||
      detailActionBusy ||
      state.editMode ||
      state.confirmDelete ||
      els.detailModal?.hidden
    ) {
      return;
    }
    if (state.activeReceipt?.updated_at === fresh.updated_at) {
      state.activeReceipt = fresh;
      const badge = els.detailBody.querySelector('.detail-store-strip [class*="tag-enrich-"]');
      if (badge) {
        const { status, label } = getEnrichmentBadge(fresh);
        badge.className = `tag tag-enrich-${status}`;
        badge.textContent = label;
      }
      return;
    }
    const bodyScrollTop = els.detailBody ? els.detailBody.scrollTop : 0;
    const modalScrollTop = els.detailModal ? els.detailModal.scrollTop : 0;
    renderReceiptDetail(fresh);
    if (els.detailBody) els.detailBody.scrollTop = bodyScrollTop;
    if (els.detailModal) els.detailModal.scrollTop = modalScrollTop;
  } catch {
    // Ignore transient network errors during background poll.
  }
}

function syncEnrichmentPolling(receipts = state.receipts) {
  const online = typeof navigator === "undefined" || navigator.onLine;
  const active = online && (
    hasActiveEnrichment(receipts) ||
    (state.view === "backlog" && hasActiveEnrichment(state.backlog.items))
  );
  if (!active) {
    if (state.enrichmentPollTimer) {
      clearTimeout(state.enrichmentPollTimer);
      state.enrichmentPollTimer = null;
    }
    return;
  }
  if (state.enrichmentPollTimer) return;

  state.enrichmentPollTimer = setTimeout(async () => {
    state.enrichmentPollTimer = null;
    if (enrichmentPollInFlight || (typeof navigator !== "undefined" && !navigator.onLine)) {
      syncEnrichmentPolling(state.receipts);
      return;
    }
    enrichmentPollInFlight = true;
    try {
      await refreshReceipts();
      if (state.view === "backlog") await loadBacklog();
      if (
        state.activeReceiptId != null &&
        !state.editMode &&
        !state.confirmDelete &&
        els.detailModal &&
        !els.detailModal.hidden
      ) {
        await refreshActiveReceiptQuietly(state.activeReceiptId);
      }
    } finally {
      enrichmentPollInFlight = false;
      syncEnrichmentPolling(state.receipts);
    }
  }, 2500);
}

async function init() {
  loadAutoCropPref();
  updateNetworkStatus();
  bindEvents();

  if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("/sw.js").catch(() => {});
  }

  state.receipts = loadCachedReceipts();
  renderReceipts();

  let items = [];
  try {
    items = await queue.listItems();
  } catch {
    items = [];
  }
  renderQueue(items);
  queue.startAutoSync();

  void queue.checkHealthAndFlush();
  await Promise.all([loadProviders(), refreshReceipts(), loadBacklog(), loadAliasSuggestions()]);
}

// A tab tap also scrolls, since the capture area above can fill the whole screen.
function showSection(view) {
  switchView(view);
  const section = document.getElementById(`${view}-section`);
  section.scrollIntoView({ behavior: "smooth", block: "start" });
}

function switchView(view) {
  state.view = view;
  const isReceipts = view === "receipts";
  const isBacklog = view === "backlog";
  const isDashboard = view === "dashboard";
  const isBackup = view === "backup";
  if (els.receiptsSection) els.receiptsSection.hidden = !isReceipts;
  if (els.backlogSection) els.backlogSection.hidden = !isBacklog;
  if (els.dashboardSection) els.dashboardSection.hidden = !isDashboard;
  if (els.backupSection) els.backupSection.hidden = !isBackup;
  if (els.navReceiptsTab) els.navReceiptsTab.classList.toggle("active", isReceipts);
  if (els.navBacklogTab) els.navBacklogTab.classList.toggle("active", isBacklog);
  if (els.navDashboardTab) els.navDashboardTab.classList.toggle("active", isDashboard);
  if (els.navBackupTab) els.navBackupTab.classList.toggle("active", isBackup);
  if (isBacklog) {
    void loadBacklog();
    void loadAliasSuggestions();
  } else if (isDashboard) {
    void loadDashboard();
  }
}

async function restorePairedBackup(file) {
  if (!els.backupStatusBanner) return;
  const submitBtn = els.backupRestoreForm?.querySelector('button[type="submit"]');
  if (submitBtn) submitBtn.disabled = true;
  els.backupStatusBanner.hidden = false;
  els.backupStatusBanner.className = "toast";
  els.backupStatusBanner.textContent = "Restoring backup...";
  try {
    const fd = new FormData();
    fd.append("file", file);
    const res = await fetch("/api/backup/restore", { method: "POST", body: fd });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      els.backupStatusBanner.className = "toast toast-err";
      els.backupStatusBanner.textContent = data.detail || "Restore failed";
      return;
    }
    const warnText = (data.warnings || []).length ? ` Warnings: ${data.warnings.join(" ")}` : "";
    els.backupStatusBanner.className = (data.warnings || []).length
      ? "toast toast-warn"
      : "toast toast-ok";
    els.backupStatusBanner.textContent =
      `Restored ${data.restored_receipts} receipt(s) and ${data.restored_files} image(s).${warnText}`;
    if (els.backupFileInput) els.backupFileInput.value = "";
    await Promise.all([refreshReceipts(), loadBacklog()]);
  } catch (err) {
    els.backupStatusBanner.className = "toast toast-err";
    els.backupStatusBanner.textContent = `Restore error: ${err?.message || "network error"}`;
  } finally {
    if (submitBtn) submitBtn.disabled = false;
  }
}

async function loadDashboard() {
  if (!els.dashboardContent) return;
  const params = new URLSearchParams();
  const q = els.dashQInput?.value?.trim();
  const dateFrom = els.dashFromInput?.value;
  const dateTo = els.dashToInput?.value;
  if (q) params.set("q", q);
  if (dateFrom) params.set("date_from", dateFrom);
  if (dateTo) params.set("date_to", dateTo);
  const qs = params.toString() ? `?${params.toString()}` : "";
  try {
    const [summaryRes, variantsRes, parentsRes, predsRes] = await Promise.all([
      fetch(`/api/dashboard/summary${qs}`),
      fetch(`/api/dashboard/variants${qs}`),
      fetch(`/api/dashboard/parents${qs}`),
      fetch(`/api/dashboard/predictions${qs}`),
    ]);
    if (!summaryRes.ok || !variantsRes.ok || !parentsRes.ok || !predsRes.ok) return;
    const [summary, variants, parents, predictions] = await Promise.all([
      summaryRes.json(),
      variantsRes.json(),
      parentsRes.json(),
      predsRes.json(),
    ]);
    renderDashboardView(els.dashboardContent, { summary, variants, parents, predictions });
  } catch {
    // Ignore offline errors.
  }
}

async function loadBacklog() {
  try {
    const q = state.backlogReason && state.backlogReason !== "all" ? `?reason=${encodeURIComponent(state.backlogReason)}` : "";
    const res = await fetch(`/api/backlog${q}`);
    if (!res.ok) return;
    state.backlog = await res.json();
    renderBacklog();
    syncEnrichmentPolling();
  } catch {
    // Ignore offline errors.
  }
}

const BACKLOG_STATUS_LABELS = {
  pending: "Pending review",
  confirmed: "Approved",
  amended: "Amended",
  rejected: "Rejected",
};

// Review status and date added for a backlog entry, as shown on its card.
export function describeBacklogEntry(r) {
  const status = r?.backlog_status || "pending";
  const added = r?.backlog_added_at ? String(r.backlog_added_at).slice(0, 10) : null;
  return {
    status,
    statusLabel: BACKLOG_STATUS_LABELS[status] || status,
    addedLabel: added ? `Added ${added}` : null,
  };
}

function renderBacklogCard(r) {
  const entry = describeBacklogEntry(r);
  const enriching = isEnrichmentActive(r) && r.enrichment_status !== "deferred_offline";
  return `
      <article class="ledger-card" data-backlog-card="${r.id}">
        <div class="ledger-card-main">
          <div>
            <div class="ledger-merchant">${escapeHtml(r.merchant || `Receipt #${r.id}`)}</div>
            <div class="ledger-meta mono-meta">
              <span>#${r.id}</span>
              <span>${escapeHtml(r.receipt_date || "No date")}</span>
              <span>${escapeHtml(formatReceiptTotal(r))}</span>
              <span class="tag tag-partial">${escapeHtml(r.review_reason || "review")}</span>
              ${renderEnrichmentBadgeHtml(r)}
              ${entry.addedLabel ? `<span data-backlog-added>${escapeHtml(entry.addedLabel)}</span>` : ""}
              <span class="tag ${entry.status === "rejected" ? "tag-unreadable" : "tag-pending"}" data-backlog-status>${escapeHtml(entry.statusLabel)}</span>
            </div>
          </div>
          <div class="queue-actions">
            ${
              r.backlog_status === "rejected"
                ? `<button class="btn btn-secondary btn-sm" type="button" data-backlog-reopen="${r.id}">Re-open</button>`
                : enriching
                  ? ""
                  : `<button class="btn btn-primary btn-sm" type="button" data-backlog-approve="${r.id}">Approve</button>
                   <button class="btn btn-secondary btn-sm" type="button" data-backlog-reprocess="${r.id}">Recheck saved OCR</button>
                   <button class="btn btn-secondary btn-sm" type="button" data-backlog-reprocess="${r.id}" data-cloud${r.missing_image || isEnrichmentActive(r) ? " disabled" : ""}>Reprocess with cloud</button>
                   <button class="btn btn-ghost btn-sm" type="button" data-backlog-reject="${r.id}">Reject</button>`
            }
            <button class="btn btn-ghost btn-sm" type="button" data-backlog-inspect="${r.id}">Inspect/Fix</button>
          </div>
        </div>
      </article>
    `;
}

export function splitBacklogItems(items) {
  const enriching = [];
  const manual = [];
  for (const r of items || []) {
    const inCloud =
      r?.backlog_status !== "rejected" &&
      isEnrichmentActive(r) &&
      r.enrichment_status !== "deferred_offline";
    (inCloud ? enriching : manual).push(r);
  }
  return { enriching, manual };
}

export function backlogEnrichmentSummary(enriching, items) {
  const offline = (items || []).filter((r) => r?.enrichment_status === "deferred_offline").length;
  const running = enriching.filter((r) => r.enrichment_status === "enriching").length;
  const parts = [`Cloud enrichment: ${running} running, ${enriching.length - running} queued`];
  if (offline) parts.push(`${offline} offline (moved to manual review)`);
  return parts.join(" · ");
}

function renderBacklog() {
  const items = state.backlog.items || [];
  const { enriching, manual } = splitBacklogItems(items);
  if (state.backlogReason === "all" || !state.backlogReason) {
    state.backlogEnrichingCount = enriching.length;
  }
  const totalCount = Object.values(state.backlog.counts_by_reason || {}).reduce((a, b) => a + b, 0);
  const manualTotal = Math.max(0, totalCount - (state.backlogEnrichingCount || 0));
  if (els.navBacklogCount) {
    els.navBacklogCount.textContent = String(manualTotal);
    els.navBacklogCount.hidden = manualTotal === 0;
  }
  if (els.backlogCount) {
    els.backlogCount.textContent = `${manual.length} in manual review`;
  }
  if (!els.backlogList || !els.backlogEmpty) return;
  els.backlogEmpty.hidden = items.length > 0;
  const openAttr = state.backlogEnrichOpen ? " open" : "";
  const enrichBlock = enriching.length
    ? `<details class="enrich-group" data-enrich-group${openAttr}>
         <summary>${escapeHtml(backlogEnrichmentSummary(enriching, items))}</summary>
         ${enriching.map(renderBacklogCard).join("")}
       </details>`
    : "";
  els.backlogList.innerHTML = enrichBlock + manual.map(renderBacklogCard).join("");
  const group = els.backlogList.querySelector("[data-enrich-group]");
  if (group) {
    group.addEventListener("toggle", () => {
      state.backlogEnrichOpen = group.open;
    });
  }
}

async function loadAliasSuggestions() {
  try {
    const res = await fetch("/api/aliases/suggestions");
    if (!res.ok) return;
    const data = await res.json();
    state.aliasSuggestions = data.suggestions || [];
    renderAliasSuggestions();
  } catch {
    // Ignore offline errors.
  }
}

function renderAliasSuggestions() {
  if (!els.aliasSuggestionsBanner) return;
  const list = state.aliasSuggestions || [];
  if (!list.length) {
    els.aliasSuggestionsBanner.hidden = true;
    els.aliasSuggestionsBanner.innerHTML = "";
    return;
  }
  els.aliasSuggestionsBanner.hidden = false;
  els.aliasSuggestionsBanner.innerHTML = `
    <strong>Suggested store aliases (mapped 3+ times):</strong>
    ${list
      .map(
        (s) => `
        <div class="alias-suggestion-row">
          <span><code>${escapeHtml(s.shorthand_sample)}</code> at <strong>${escapeHtml(s.store_key)}</strong> → <strong>${escapeHtml(s.canonical_name)}</strong> (${s.receipt_count} receipts)</span>
          <span class="queue-actions">
            <button class="btn btn-primary btn-sm" type="button" data-promote-suggestion="${s.id}">Promote</button>
            <button class="btn btn-ghost btn-sm" type="button" data-dismiss-suggestion="${s.id}">Dismiss</button>
          </span>
        </div>
      `
      )
      .join("")}
  `;
}

async function approveBacklogReceipt(receiptId) {
  const res = await fetch(`/api/backlog/${receiptId}/approve`, { method: "POST" });
  if (res.ok) {
    showToast(`Receipt #${receiptId} approved`, "ok");
    await Promise.all([loadBacklog(), refreshReceipts()]);
  }
}

async function reprocessBacklogReceipt(button) {
  const receiptId = Number(button.dataset.backlogReprocess);
  const cloud = button.hasAttribute("data-cloud");
  const action = cloud ? "reprocess-cloud" : "reprocess";
  button.disabled = true;
  try {
    if (!navigator.onLine) throw new Error("You are offline");
    const res = await fetch(`/api/backlog/${receiptId}/${action}`, { method: "POST" });
    if (!res.ok) {
      const data = await res.json().catch(() => null);
      throw new Error(data?.detail || `HTTP ${res.status}`);
    }
    showToast(cloud ? `Cloud reprocess requested for #${receiptId}` : `Receipt #${receiptId} rechecked`, "ok");
    await Promise.all([loadBacklog(), refreshReceipts()]);
  } catch (err) {
    showToast(`Reprocess failed: ${err.message}`, "err");
  } finally {
    button.disabled = false;
  }
}

async function rejectBacklogReceipt(receiptId) {
  const res = await fetch(`/api/backlog/${receiptId}/reject`, { method: "POST" });
  if (res.ok) {
    showToast(`Receipt #${receiptId} rejected`, "ok");
    await Promise.all([loadBacklog(), refreshReceipts()]);
  }
}

async function reopenBacklogReceipt(receiptId) {
  const res = await fetch(`/api/backlog/${receiptId}/reopen`, { method: "POST" });
  if (res.ok) {
    showToast(`Receipt #${receiptId} re-opened`, "ok");
    await Promise.all([loadBacklog(), refreshReceipts()]);
  }
}

async function checkMissingImages() {
  const res = await fetch("/api/receipts/check-images", { method: "POST" });
  if (res.ok) {
    const data = await res.json();
    showToast(`Checked ${data.checked} receipts: ${data.missing_count} missing`, data.missing_count ? "warn" : "ok");
    await Promise.all([loadBacklog(), refreshReceipts()]);
  }
}

async function promoteAliasSuggestion(id) {
  const res = await fetch(`/api/aliases/suggestions/${id}/promote`, { method: "POST" });
  if (res.ok) {
    showToast("Alias promoted", "ok");
    await loadAliasSuggestions();
  }
}

async function dismissAliasSuggestion(id) {
  const res = await fetch(`/api/aliases/suggestions/${id}/dismiss`, { method: "POST" });
  if (res.ok) {
    await loadAliasSuggestions();
  }
}

async function saveReceiptEdits(receiptId) {
  const parseNum = (v) => (v === "" ? null : Number(v));
  const orig = state.activeReceipt || {};
  const payload = {};
  const checkField = (key, newVal) => {
    const oldVal = orig[key] ?? null;
    if (newVal !== oldVal) payload[key] = newVal;
  };
  checkField("merchant", document.getElementById("edit-merchant")?.value || null);
  checkField("receipt_date", document.getElementById("edit-date")?.value || null);
  checkField("address", document.getElementById("edit-address")?.value || null);
  checkField("subtotal", parseNum(document.getElementById("edit-subtotal")?.value ?? ""));
  checkField("tax", parseNum(document.getElementById("edit-tax")?.value ?? ""));
  checkField("total", parseNum(document.getElementById("edit-total")?.value ?? ""));

  const origItems = Array.isArray(orig.line_items) ? orig.line_items : [];
  const changedItems = [];
  for (const row of document.querySelectorAll("#receipt-edit-form .edit-item-row")) {
    const id = row.dataset.editItemId ? Number(row.dataset.editItemId) : null;
    const position = Number(row.dataset.editItemPos || 0);
    const name = row.querySelector(".edit-item-name")?.value || "";
    const price = parseNum(row.querySelector(".edit-item-price")?.value ?? "");
    if (row.hasAttribute("data-edit-item-new")) {
      changedItems.push({ added: true, name: name.trim(), price });
      continue;
    }
    if (row.hasAttribute("data-edit-item-removed")) {
      changedItems.push({ id, removed: true });
      continue;
    }
    const origItem = origItems.find((it) => (id !== null ? it.id === id : it.position === position));
    const itemPatch = { id, position };
    let itemChanged = false;
    if (!origItem || name !== origItem.name) {
      itemPatch.name = name;
      itemChanged = true;
    }
    if (!origItem || price !== (origItem.price ?? null)) {
      itemPatch.price = price;
      itemChanged = true;
    }
    if (itemChanged) changedItems.push(itemPatch);
  }
  if (changedItems.length) payload.line_items = changedItems;

  const res = await fetch(`/api/receipts/${receiptId}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const error = await res.json().catch(() => null);
    showToast(error?.detail || "Could not save edits", "err");
    return;
  }
  const updated = await res.json();
  state.editMode = false;
  showToast("Saved sticky edits", "ok");
  renderReceiptDetail(updated);
  await Promise.all([refreshReceipts(), loadBacklog(), loadAliasSuggestions()]);
}

async function deleteReceiptById(receiptId) {
  const res = await fetch(`/api/receipts/${receiptId}`, { method: "DELETE" });
  if (res.ok) {
    state.confirmDelete = false;
    els.detailModal.hidden = true;
    state.activeReceiptId = null;
    showToast(`Deleted receipt #${receiptId}`, "ok");
    await Promise.all([refreshReceipts(), loadBacklog()]);
  }
}

function duplicateColumnHtml(receipt, label) {
  const original = receipt.image_url || `/api/receipts/${receipt.id}/image`;
  const preview = `/api/receipts/${receipt.id}/preview`;
  const items = (receipt.line_items || [])
    .map((it) => `<li><span>${escapeHtml(it.name)}</span><span class="mono">${escapeHtml(formatMoney(it.price, receipt.currency))}</span></li>`)
    .join("");
  return `
    <div class="dup-column">
      <strong>${escapeHtml(label)} #${receipt.id}</strong>
      <a href="${escapeHtml(original)}" target="_blank" rel="noopener"><img src="${escapeHtml(preview)}" alt="Receipt #${receipt.id}"></a>
      <div>${escapeHtml(receipt.merchant || "—")}</div>
      <div>${escapeHtml(receipt.address || "—")}</div>
      <div class="mono">${escapeHtml(receipt.receipt_date || "—")} · ${escapeHtml(formatReceiptTotal(receipt))}</div>
      <div>${(receipt.line_items || []).length} item${(receipt.line_items || []).length === 1 ? "" : "s"}</div>
      <ul class="dup-items">${items}</ul>
    </div>`;
}

async function showDuplicateComparison(receipt) {
  const panel = document.getElementById("dup-compare");
  const seq = detailRenderSeq;
  const otherId = receipt.duplicate_of_receipt_id;
  let other = null;
  try {
    const res = await fetch(`/api/receipts/${otherId}`);
    if (res.ok) other = await res.json();
  } catch {
    // Offline: the message below covers it.
  }
  if (seq !== detailRenderSeq || !panel) return;
  if (!other) {
    panel.textContent = `Could not load receipt #${otherId}.`;
    return;
  }
  panel.innerHTML = duplicateColumnHtml(receipt, "This receipt") + duplicateColumnHtml(other, "Matches");
  const deleteOther = document.getElementById("dup-delete-other-btn");
  deleteOther.hidden = false;
  deleteOther.addEventListener("click", async () => {
    if (!window.confirm(`Delete receipt #${other.id} and keep #${receipt.id}?`)) return;
    const res = await fetch(`/api/receipts/${other.id}`, { method: "DELETE" });
    if (!res.ok) {
      showToast(`Could not delete receipt #${other.id}`, "err");
      return;
    }
    await resolveDuplicateAction(receipt.id, "keep_both");
    void refreshReceipts();
  });
}

async function resolveDuplicateAction(receiptId, action) {
  const res = await fetch(`/api/receipts/${receiptId}/duplicate-resolution`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ action }),
  });
  if (res.ok) {
    const data = await res.json();
    if (action === "delete_duplicate") {
      els.detailModal.hidden = true;
      state.activeReceiptId = null;
      showToast(`Deleted duplicate receipt #${receiptId}`, "ok");
    } else {
      showToast("Kept both receipts", "ok");
      renderReceiptDetail(data);
    }
    await Promise.all([refreshReceipts(), loadBacklog()]);
  }
}

async function reattachReceiptFile(receiptId, file) {
  const form = new FormData();
  form.append("file", file, file.name);
  const res = await fetch(`/api/receipts/${receiptId}/reattach`, {
    method: "POST",
    body: form,
  });
  if (res.ok) {
    const updated = await res.json();
    showToast("File re-attached & reprocessed", "ok");
    renderReceiptDetail(updated);
    await Promise.all([refreshReceipts(), loadBacklog()]);
  } else {
    const err = await res.json().catch(() => null);
    showToast(err?.detail || "Re-attach failed", "err");
  }
}

if (typeof document !== "undefined") {
  void init();
}
