function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function fmtMoney(val) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "--";
  return `$${Number(val).toFixed(2)}`;
}

function fmtUnitMoney(val, unit) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "not comparable";
  const num = Number(val);
  const digits = Math.abs(num) < 1 ? 4 : 2;
  return `$${num.toFixed(digits)} / ${escapeHtml(unit || "unit")}`;
}

export function renderDashboardView(container, data) {
  if (!container) return;
  const summary = data.summary || {};
  const variants = data.variants?.variants || [];
  const parents = data.parents?.parents || [];
  const mostBought = data.parents?.most_bought || [];
  const leastBought = data.parents?.least_bought || [];
  const varPreds = data.predictions?.variants || [];
  const parentPreds = data.predictions?.parents || [];

  const storeEntries = Object.entries(summary.store_counts || {});
  const storeText = storeEntries.length
    ? storeEntries.map(([name, cnt]) => `${escapeHtml(name)} (${cnt})`).join(", ")
    : "No stores yet";

  const predByVariant = new Map(
    varPreds.map((p) => [`${p.variant_id ?? ""}:${(p.canonical_name || "").toLowerCase()}`, p])
  );
  const predByParent = new Map(
    parentPreds.map((p) => [(p.parent_category || "").toLowerCase(), p])
  );

  container.innerHTML = `
    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-label">Total Spend</div>
        <div class="kpi-value num">${fmtMoney(summary.total_spend)}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Receipts Included</div>
        <div class="kpi-value num">${summary.receipt_count ?? 0}</div>
        <div class="kpi-sub mono-meta">${summary.partial_count ?? 0} partial · ${summary.excluded_backlog_count ?? 0} excluded</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Average Receipt</div>
        <div class="kpi-value num">${fmtMoney(summary.average_receipt)}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Most Expensive Store</div>
        <div class="kpi-value">${escapeHtml(summary.most_expensive_store || "--")}</div>
        <div class="kpi-sub mono-meta">${storeText}</div>
      </div>
    </div>

    <div class="habits-grid">
      <div class="habit-card">
        <h3 class="sub-title">Most Bought Parents</h3>
        ${
          mostBought.length
            ? `<ul class="habit-list">${mostBought
                .slice(0, 5)
                .map(
                  (m) =>
                    `<li><span>${escapeHtml(m.parent_category)}</span><span class="num mono-meta">${m.purchase_count} buys · ${fmtMoney(m.total_spend)}</span></li>`
                )
                .join("")}</ul>`
            : `<p class="empty-inline">No purchase history yet</p>`
        }
      </div>
      <div class="habit-card">
        <h3 class="sub-title">Least Bought Parents</h3>
        ${
          leastBought.length
            ? `<ul class="habit-list">${leastBought
                .slice(0, 5)
                .map(
                  (m) =>
                    `<li><span>${escapeHtml(m.parent_category)}</span><span class="num mono-meta">${m.purchase_count} buys · ${fmtMoney(m.total_spend)}</span></li>`
                )
                .join("")}</ul>`
            : `<p class="empty-inline">No purchase history yet</p>`
        }
      </div>
    </div>

    <div class="analytics-block">
      <h3 class="sub-title">Parent Spend &amp; Unit Comparison (Excl. Tax/Fees)</h3>
      ${
        parents.length
          ? `<div class="table-wrap"><table class="analytics-table">
              <thead>
                <tr>
                  <th>Parent</th>
                  <th class="num">Buys</th>
                  <th class="num">Avg Per-Unit</th>
                  <th class="num">Total Spend</th>
                  <th class="num">Next Grocery Buy</th>
                </tr>
              </thead>
              <tbody>
                ${parents
                  .map((p) => {
                    const pred = predByParent.get((p.parent_category || "").toLowerCase());
                    const predHtml = !pred
                      ? `<span class="mono-meta">--</span>`
                      : pred.status === "ready"
                        ? `<span class="num">${fmtMoney(pred.predicted_price)}</span> <span class="mono-meta">(${escapeHtml(pred.trend)})</span>`
                        : `<span class="mono-meta">not enough data</span>`;
                    return `
                      <tr>
                        <td><strong>${escapeHtml(p.parent_category)}</strong></td>
                        <td class="num">${p.purchase_count}</td>
                        <td class="num">${p.unit_comparison_status === "comparable" ? fmtUnitMoney(p.unit_price, p.base_unit) : `<span class="mono-meta">not comparable</span>`}</td>
                        <td class="num">${fmtMoney(p.total_spend)}</td>
                        <td class="num">${predHtml}</td>
                      </tr>
                    `;
                  })
                  .join("")}
              </tbody>
            </table></div>`
          : `<p class="empty-inline">No parent analytics match these filters</p>`
      }
    </div>

    <div class="analytics-block">
      <h3 class="sub-title">Variant Price Stats &amp; Grocery Predictions</h3>
      ${
        variants.length
          ? `<div class="table-wrap"><table class="analytics-table">
              <thead>
                <tr>
                  <th>Variant</th>
                  <th class="num">Buys</th>
                  <th class="num">Median</th>
                  <th class="num">Min / Max</th>
                  <th>Stores</th>
                  <th>Most Expensive</th>
                  <th class="num">Next Grocery Buy</th>
                </tr>
              </thead>
              <tbody>
                ${variants
                  .map((v) => {
                    const pred = predByVariant.get(
                      `${v.variant_id ?? ""}:${(v.canonical_name || "").toLowerCase()}`
                    );
                    const predHtml =
                      v.item_type !== "grocery" || !pred
                        ? `<span class="mono-meta">--</span>`
                        : pred.status === "ready"
                          ? `<span class="num">${pred.base_unit ? fmtUnitMoney(pred.predicted_price, pred.base_unit) : fmtMoney(pred.predicted_price)}</span> <span class="mono-meta">(${escapeHtml(pred.trend)})</span>`
                          : `<span class="mono-meta">not enough data</span>`;
                    const hier = [v.parent_category, v.subcategory].filter(Boolean).join(" > ");
                    const medianHtml =
                      v.median_per_unit_price !== null && v.median_per_unit_price !== undefined
                        ? fmtUnitMoney(v.median_per_unit_price, v.base_unit)
                        : fmtMoney(v.median_price);
                    return `
                      <tr>
                        <td>
                          <div><strong>${escapeHtml(v.canonical_name)}</strong></div>
                          <div class="mono-meta">${escapeHtml(v.item_type)}${hier ? ` · ${escapeHtml(hier)}` : ""}</div>
                        </td>
                        <td class="num">${v.purchase_count}</td>
                        <td class="num">${medianHtml}</td>
                        <td class="num">${fmtMoney(v.min_price)} / ${fmtMoney(v.max_price)}</td>
                        <td>${escapeHtml((v.stores || []).join(", ") || "--")}</td>
                        <td>${escapeHtml(v.most_expensive_store || "--")}</td>
                        <td class="num">${predHtml}</td>
                      </tr>
                    `;
                  })
                  .join("")}
              </tbody>
            </table></div>`
          : `<p class="empty-inline">No variant stats match these filters</p>`
      }
    </div>
  `;
}
