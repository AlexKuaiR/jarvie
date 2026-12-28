// Usage bars on the voice client page. Plain DOM, no libraries. All text goes in with
// textContent, so nothing from a service can become markup.
(() => {
  const SLOW_MS = 300000; // what the server caches for anyway
  const OPEN_MS = 60000;
  const LIMIT_KIND = { spend: "Limit", remaining: "Starting amount" };
  const STATE_NOTE = { stale: "out of date", not_set_up: "not set up", error: "error" };

  const store = {
    get(key) {
      try { return localStorage.getItem("jarvie-usage:" + key); } catch { return null; }
    },
    set(key, value) {
      try {
        if (value === "") localStorage.removeItem("jarvie-usage:" + key);
        else localStorage.setItem("jarvie-usage:" + key, value);
      } catch { /* private window: the limit just lasts until reload */ }
    },
  };

  const css = document.createElement("link");
  css.rel = "stylesheet";
  css.href = "/usage/static/widget.css";
  document.head.append(css);

  const el = (tag, className, text) => {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  };

  const root = el("div", "jarvie-usage");
  const pill = el("button", "ju-pill", "Usage");
  pill.type = "button";
  pill.setAttribute("aria-expanded", "false");
  const dot = el("span", "ju-dot");
  pill.prepend(dot);
  const panel = el("section", "ju-panel");
  panel.hidden = true;
  panel.setAttribute("aria-label", "Service usage");
  root.append(panel, pill);
  document.body.append(root);

  let data = null;
  let openRows = new Set();
  let openTimer = null;
  let errorText = "";

  const number = (v) =>
    v >= 1000 ? Math.round(v).toLocaleString() : String(Math.round(v * 100) / 100);

  const money = (v, unit) => (unit === "%" ? `${Math.round(v)}%` : `${number(v)} ${unit}`);

  function ago(seconds) {
    const s = Math.max(0, Math.round(Date.now() / 1000 - seconds));
    if (s < 60) return "just now";
    if (s < 3600) return `${Math.round(s / 60)}m ago`;
    if (s < 86400) return `${Math.round(s / 3600)}h ago`;
    return `${Math.round(s / 86400)}d ago`;
  }

  function until(seconds) {
    const s = Math.round(seconds - Date.now() / 1000);
    if (s <= 0) return "now";
    const h = Math.floor(s / 3600);
    if (h >= 24) return `in ${Math.round(h / 24)}d`;
    return h ? `in ${h}h ${Math.floor((s % 3600) / 60)}m` : `in ${Math.max(1, Math.round(s / 60))}m`;
  }

  const rowKey = (r) => r.label;
  const typedLimit = (r) => {
    const v = parseFloat(store.get(rowKey(r)));
    return v > 0 ? v : null;
  };

  // How full to draw the bar, 0-100, and how worrying that is. null when no bar can be drawn.
  function fill(r) {
    if (r.value === null || (r.state !== "ok" && r.state !== "stale")) return null;
    if (r.kind === "percent") return { pct: r.value, used: r.value };
    const limit = typedLimit(r);
    if (!limit || !LIMIT_KIND[r.kind]) return null;
    const pct = (r.value / limit) * 100;
    return r.kind === "remaining" ? { pct, used: 100 - pct } : { pct, used: pct };
  }

  const level = (used) => (used >= 90 ? "high" : used >= 70 ? "mid" : "low");

  function valueText(r) {
    if (r.value === null) return STATE_NOTE[r.state] || "unknown";
    const shown = money(r.value, r.unit);
    return r.kind === "remaining" ? `${shown} left` : shown;
  }

  function buildRow(r) {
    const key = rowKey(r);
    const row = el("div", `ju-row ju-${r.state}`);
    const head = el("button", "ju-head");
    head.type = "button";
    head.setAttribute("aria-expanded", String(openRows.has(key)));
    const note = STATE_NOTE[r.state];
    head.append(
      el("span", "ju-label", r.label),
      el("span", "ju-value", r.value !== null && note ? `${valueText(r)} (${note})` : valueText(r)),
    );
    head.title = r.detail || r.source || "";
    head.addEventListener("click", () => {
      if (openRows.has(key)) openRows.delete(key);
      else openRows.add(key);
      render();
    });
    row.append(head);

    const f = fill(r);
    if (f) {
      const track = el("div", "ju-track");
      track.setAttribute("role", "progressbar");
      track.setAttribute("aria-label", r.label);
      track.setAttribute("aria-valuemin", "0");
      track.setAttribute("aria-valuemax", "100");
      track.setAttribute("aria-valuenow", String(Math.round(Math.min(100, f.pct))));
      const bar = el("div", `ju-bar ju-${level(f.used)}`);
      bar.style.width = `${Math.max(0, Math.min(100, f.pct))}%`;
      track.append(bar);
      row.append(track);
    }

    if (openRows.has(key)) {
      const more = el("div", "ju-more");
      if (r.detail) more.append(el("p", "", r.detail));
      if (r.source) more.append(el("p", "", `Source: ${r.source}`));
      if (r.resets_at) more.append(el("p", "", `Resets ${until(r.resets_at)}`));
      if (r.updated_at) more.append(el("p", "", `Updated ${ago(r.updated_at)}`));
      if (LIMIT_KIND[r.kind] && r.value !== null) {
        const label = el("label", "ju-limit", `${LIMIT_KIND[r.kind]} (${r.unit}) `);
        const input = el("input");
        input.type = "number";
        input.min = "0";
        input.step = "any";
        input.value = store.get(key) || "";
        input.addEventListener("change", () => {
          store.set(key, input.value);
          render();
        });
        label.append(input);
        more.append(label);
      }
      row.append(more);
    }
    return row;
  }

  function sessionLine(s) {
    const parts = [];
    if (s.llm_tokens !== null) parts.push(`${number(s.llm_tokens)} tokens`);
    if (s.stt_seconds !== null) parts.push(`${number(s.stt_seconds / 60)} min heard`);
    if (s.tts_characters !== null) parts.push(`${number(s.tts_characters)} characters spoken`);
    return parts.length ? `This bot run: ${parts.join(", ")}` : "";
  }

  function render() {
    const head = el("div", "ju-title");
    head.append(el("strong", "", "Usage"));
    const refresh = el("button", "ju-refresh", "Refresh");
    refresh.type = "button";
    refresh.addEventListener("click", () => load(true));
    head.append(refresh);
    const body = [head];
    if (errorText) body.push(el("p", "ju-error", errorText));
    if (data) {
      body.push(...data.readings.map(buildRow));
      const line = sessionLine(data.session);
      if (line) body.push(el("p", "ju-session", line));
    } else if (!errorText) {
      body.push(el("p", "ju-session", "Loading..."));
    }
    panel.replaceChildren(...body);

    const useds = data ? data.readings.map(fill).filter(Boolean).map((f) => f.used) : [];
    dot.className = `ju-dot${useds.length ? ` ju-${level(Math.max(...useds))}` : ""}`;
  }

  let loading = false;
  async function load(force) {
    if (loading) return;
    loading = true;
    try {
      const r = await fetch(`/usage/data${force ? "?refresh=true" : ""}`);
      if (!r.ok) throw new Error(String(r.status));
      data = await r.json();
      errorText = "";
    } catch {
      errorText = "Couldn't load usage.";
    } finally {
      loading = false;
      render();
    }
  }

  function setOpen(open) {
    panel.hidden = !open;
    pill.setAttribute("aria-expanded", String(open));
    clearInterval(openTimer);
    if (open) {
      load(false);
      openTimer = setInterval(() => load(false), OPEN_MS);
    }
  }

  pill.addEventListener("click", () => setOpen(panel.hidden));
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !panel.hidden) {
      setOpen(false);
      pill.focus();
    }
  });

  render();
  load(false);
  setInterval(() => { if (panel.hidden) load(false); }, SLOW_MS);
})();

// The wake-word listener opens /client/?wake=1: connect without a click. The page ignores presses
// until it has loaded, so press until the button changes, then never again (hanging up must stick).
if (new URLSearchParams(location.search).has("wake")) {
  let pressed = false;
  const timer = setInterval(() => {
    const connect = [...document.querySelectorAll("button")].find(
      (b) => b.textContent.trim() === "Connect",
    );
    if (connect) {
      connect.click();
      pressed = true;
    } else if (pressed) {
      clearInterval(timer);
    }
  }, 500);
}
