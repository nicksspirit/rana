import assert from "node:assert/strict";
import test from "node:test";
import { readFile } from "node:fs/promises";
const source = await readFile(new URL("../rana/static/views.js", import.meta.url), "utf8");
const { renderDashboardView } = await import(`data:text/javascript;base64,${Buffer.from(source).toString("base64")}`);

test("keyed predictions never fall back across variant keys and duplicate labels show size and chain counts", () => {
  const container = { innerHTML: "" };
  renderDashboardView(container, {
    variants: { variants: [
      { variant_key: "milk:half", variant_id: 4, canonical_name: "Milk", size_value: 0.5, size_unit: "gal", item_type: "grocery", purchase_count: 1, stores: ["Safeway"], history: [{ store: "Safeway" }] },
      { variant_key: "milk:whole", variant_id: 4, canonical_name: "Milk", size_value: 1, size_unit: "gal", item_type: "grocery", purchase_count: 1, stores: ["Safeway"], history: [{ store: "Safeway" }] },
    ] },
    predictions: { variants: [{ variant_key: "milk:whole", variant_id: 4, canonical_name: "Milk", status: "ready", predicted_price: 5, trend: "rising" }] },
  });
  assert.match(container.innerHTML, /Milk · 0\.5 gal/);
  assert.match(container.innerHTML, /Milk · 1 gal/);
  assert.match(container.innerHTML, /Safeway \(1\)/);
  assert.equal((container.innerHTML.match(/\$5\.00/g) || []).length, 1);
});

test("dashboard uses variant keys, per-unit medians, store counts, and distinct prediction states", () => {
  const container = { innerHTML: "" };
  renderDashboardView(container, {
    summary: { store_counts: { Safeway: 2, "Whole Foods": 1 } },
    variants: { variants: [{ variant_key: "milk:1gal", variant_id: 4, canonical_name: "Milk", item_type: "grocery", purchase_count: 3, median_price: 9, median_per_unit_price: null, stores: ["Safeway"], most_expensive_store: "Safeway" }] },
    parents: { parents: [] },
    predictions: { variants: [{ variant_key: "milk:1gal", status: "not_comparable" }] },
  });
  assert.match(container.innerHTML, /not comparable/);
  assert.match(container.innerHTML, /<td class="num">not comparable<\/td>/);
  assert.match(container.innerHTML, /<div class="kpi-value">2<\/div>/);
  assert.doesNotMatch(container.innerHTML, /Most Expensive Store/);
  assert.doesNotMatch(container.innerHTML, /<td class="num">\$9\.00<\/td>/);
});
