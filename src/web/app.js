// ReguLens web admin. Plain JS, no build step.
// Every value from the server goes into the page through textContent, never as HTML.
"use strict";

(function () {
  const TOKEN_KEY = "regulens_admin_token"; // sessionStorage: cleared when the tab closes
  const CONFIDENCE = {
    verified_primary: "Verified",
    secondary_only: "Secondary source",
    conflicting: "Conflicting",
  };

  const $ = (sel) => document.querySelector(sel);
  const state = { businesses: [], currentId: null, tab: "profile", isNew: false };

  // ---------- small helpers ----------
  function el(tag, props, ...children) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(props || {})) {
      if (value === null || value === undefined || value === false) continue;
      if (key === "class") node.className = value;
      else if (key === "text") node.textContent = value;
      else if (key.startsWith("on")) throw new Error("use addEventListener");
      else node.setAttribute(key, value === true ? "" : String(value));
    }
    for (const child of children) {
      if (child === null || child === undefined || child === false) continue;
      node.append(child instanceof Node ? child : document.createTextNode(String(child)));
    }
    return node;
  }

  function safeUrl(url) {
    return typeof url === "string" && /^https:\/\//i.test(url) ? url : null;
  }

  function getToken() {
    try { return sessionStorage.getItem(TOKEN_KEY) || ""; } catch { return ""; }
  }
  function setToken(token) {
    try {
      if (token) sessionStorage.setItem(TOKEN_KEY, token);
      else sessionStorage.removeItem(TOKEN_KEY);
    } catch { /* storage blocked: token lives only in memory for this page */ }
    memoryToken = token;
  }
  let memoryToken = getToken();

  let toastTimer = null;
  function toast(message, kind) {
    const box = $("#toast");
    box.textContent = message;
    box.className = "toast " + (kind || "");
    box.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { box.hidden = true; }, kind === "error" ? 7000 : 3500);
  }

  function formatINR(n) {
    const num = Number(n);
    if (!Number.isFinite(num) || num < 0) return "";
    let words = "";
    if (num >= 1e7) words = " (" + (num / 1e7).toFixed(2).replace(/\.?0+$/, "") + " crore)";
    else if (num >= 1e5) words = " (" + (num / 1e5).toFixed(2).replace(/\.?0+$/, "") + " lakh)";
    return "₹" + num.toLocaleString("en-IN") + words;
  }

  function formatDate(iso) {
    const d = new Date(iso + "T00:00:00");
    return d.toLocaleDateString("en-IN", { weekday: "short", day: "numeric", month: "short", year: "numeric" });
  }

  function daysFromToday(iso) {
    const today = new Date();
    today.setHours(0, 0, 0, 0);
    return Math.round((new Date(iso + "T00:00:00") - today) / 86400000);
  }

  // ---------- API ----------
  class ApiError extends Error {
    constructor(status, detail) {
      super(typeof detail === "string" ? detail : "Request failed (" + status + ")");
      this.status = status;
      this.detail = detail;
    }
  }

  async function api(method, path, body) {
    const headers = { Authorization: "Bearer " + memoryToken };
    if (body !== undefined) headers["Content-Type"] = "application/json";
    let res;
    try {
      res = await fetch(path, {
        method,
        headers,
        body: body === undefined ? undefined : JSON.stringify(body),
        credentials: "omit",
        cache: "no-store",
      });
    } catch {
      throw new ApiError(0, "Cannot reach the server.");
    }
    let data = null;
    const text = await res.text();
    if (text) { try { data = JSON.parse(text); } catch { data = text; } }
    if (res.status === 401) {
      signOut();
      throw new ApiError(401, "That token was rejected. Sign in again.");
    }
    if (res.status === 403) throw new ApiError(403, "The admin API is off. Set ADMIN_TOKEN on the server.");
    if (!res.ok) throw new ApiError(res.status, data && data.detail !== undefined ? data.detail : "Request failed (" + res.status + ")");
    return data;
  }

  function describeValidation(detail) {
    if (!Array.isArray(detail)) return [String(detail)];
    return detail.map((item) => {
      const field = Array.isArray(item.loc) ? item.loc.filter((p) => p !== "body").join(".") : "";
      const msg = String(item.msg || "Invalid value").replace(/^Value error, /, "");
      return field ? field.replace(/_/g, " ") + ": " + msg : msg;
    });
  }

  function reportError(err) {
    if (err instanceof ApiError && err.status === 422) toast(describeValidation(err.detail).join(" · "), "error");
    else toast(err.message || String(err), "error");
  }

  async function withBusy(button, fn) {
    const label = button.textContent;
    button.disabled = true;
    button.textContent = "Working…";
    try { return await fn(); }
    finally { button.disabled = false; button.textContent = label; }
  }

  // ---------- session ----------
  function showSignedIn(on) {
    $("#signed-out").hidden = on;
    $("#app").hidden = !on;
    $("#token-form").hidden = on;
    $("#signout").hidden = !on;
  }

  function signOut() {
    setToken("");
    state.businesses = [];
    state.currentId = null;
    showSignedIn(false);
  }

  async function signIn(token) {
    setToken(token);
    try {
      await loadBusinesses();
      showSignedIn(true);
    } catch (err) {
      if (!(err instanceof ApiError && err.status === 401)) setToken("");
      showSignedIn(false);
      reportError(err);
    }
  }

  async function checkHealth() {
    const pill = $("#health");
    pill.textContent = "Checking…";
    pill.className = "pill muted";
    try {
      const res = await fetch("/health", { cache: "no-store", credentials: "omit" });
      const h = await res.json();
      const parts = ["DB " + (h.database ? "ok" : "down"), "Embeddings " + (h.embeddings ? "ok" : "down")];
      pill.textContent = parts.join(" · ");
      pill.className = "pill " + (h.status === "ok" ? "ok" : (h.database || h.embeddings) ? "warn" : "bad");
    } catch {
      pill.textContent = "Server unreachable";
      pill.className = "pill bad";
    }
  }

  // ---------- businesses ----------
  async function loadBusinesses(selectId) {
    state.businesses = await api("GET", "/admin/businesses");
    renderBusinessList();
    const target = selectId ?? state.currentId ?? (state.businesses[0] && state.businesses[0].id);
    if (target !== undefined && target !== null) await selectBusiness(target);
    else startNewBusiness();
  }

  function renderBusinessList() {
    const list = $("#business-list");
    list.replaceChildren();
    for (const b of state.businesses) {
      const btn = el("button", { type: "button", "aria-current": b.id === state.currentId && !state.isNew ? "true" : "false", title: b.name, text: b.name });
      btn.addEventListener("click", () => selectBusiness(b.id).catch(reportError));
      list.append(el("li", null, btn));
    }
    if (!state.businesses.length) list.append(el("li", { class: "muted", text: "No businesses yet." }));
  }

  function setTabsEnabled(enabled) {
    for (const tab of document.querySelectorAll(".tabs [data-tab]")) {
      if (tab.dataset.tab !== "profile") tab.disabled = !enabled;
    }
  }

  async function selectBusiness(id) {
    const profile = await api("GET", "/admin/businesses/" + encodeURIComponent(id));
    state.currentId = id;
    state.isNew = false;
    $("#business-title").textContent = profile.name;
    fillProfile(profile);
    renderBusinessList();
    setTabsEnabled(true);
    $("#link-code").hidden = true;
    $("#ask-result").hidden = true;
    await showTab(state.tab);
  }

  function startNewBusiness() {
    state.isNew = true;
    $("#business-title").textContent = "New business";
    fillProfile({
      name: "", gstin: null, legal_form: "proprietorship", state: "TN", gst_registered: true,
      gst_scheme: "monthly", turnover_inr: 0, employee_count: 0, tds_deductor: false, tax_audit_required: false,
    });
    renderBusinessList();
    setTabsEnabled(false);
    showTab("profile");
    $("#profile-form").elements.name.focus();
  }

  // ---------- profile ----------
  function fillProfile(p) {
    const f = $("#profile-form").elements;
    f.name.value = p.name || "";
    f.legal_form.value = p.legal_form;
    f.state.value = p.state || "";
    f.gstin.value = p.gstin || "";
    f.gst_registered.checked = !!p.gst_registered;
    f.gst_scheme.value = p.gst_scheme || "monthly";
    f.turnover_inr.value = p.turnover_inr ?? 0;
    f.employee_count.value = p.employee_count ?? 0;
    f.tds_deductor.checked = !!p.tds_deductor;
    f.tax_audit_required.checked = !!p.tax_audit_required;
    $("#profile-errors").hidden = true;
    syncProfileControls();
  }

  function syncProfileControls() {
    const f = $("#profile-form").elements;
    f.gst_scheme.disabled = !f.gst_registered.checked;
    $("#turnover-hint").textContent = formatINR(f.turnover_inr.value);
    $("#profile-save").textContent = state.isNew ? "Create business" : "Save profile";
  }

  function readProfile() {
    const f = $("#profile-form").elements;
    const registered = f.gst_registered.checked;
    return {
      name: f.name.value.trim(),
      gstin: f.gstin.value.trim().toUpperCase() || null,
      legal_form: f.legal_form.value,
      state: f.state.value.trim().toUpperCase(),
      gst_registered: registered,
      gst_scheme: registered ? f.gst_scheme.value : null,
      turnover_inr: Number(f.turnover_inr.value),
      employee_count: Number(f.employee_count.value),
      tds_deductor: f.tds_deductor.checked,
      tax_audit_required: f.tax_audit_required.checked,
    };
  }

  function showProfileErrors(messages) {
    const box = $("#profile-errors");
    box.replaceChildren(...messages.map((m) => el("li", { text: m })));
    box.hidden = !messages.length;
  }

  async function saveProfile(event) {
    event.preventDefault();
    const profile = readProfile();
    const local = [];
    if (!profile.name) local.push("Business name is required.");
    if (profile.state.length !== 2) local.push("State code must be 2 letters, e.g. TN.");
    if (profile.gstin && !/^\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]$/.test(profile.gstin)) {
      local.push("GSTIN should be 15 characters like 33ABCDE1234F1Z5. Leave it blank if you're unsure.");
    }
    if (!Number.isInteger(profile.turnover_inr) || profile.turnover_inr < 0) local.push("Turnover must be a whole number of rupees.");
    if (!Number.isInteger(profile.employee_count) || profile.employee_count < 0) local.push("Employees must be a whole number.");
    showProfileErrors(local);
    if (local.length) return;

    await withBusy($("#profile-save"), async () => {
      try {
        if (state.isNew) {
          const { id } = await api("POST", "/admin/businesses", profile);
          toast("Business created.", "success");
          await loadBusinesses(id);
        } else {
          await api("PUT", "/admin/businesses/" + encodeURIComponent(state.currentId), profile);
          toast("Profile saved. Due dates updated.", "success");
          await loadBusinesses(state.currentId);
        }
      } catch (err) {
        if (err instanceof ApiError && err.status === 422) showProfileErrors(describeValidation(err.detail));
        else reportError(err);
      }
    });
  }

  // ---------- people ----------
  async function loadPeople() {
    const people = await api("GET", "/admin/businesses/" + encodeURIComponent(state.currentId) + "/users");
    const rows = $("#people-rows");
    rows.replaceChildren();
    for (const p of people) {
      const btn = el("button", { type: "button", class: "link", text: p.linked ? "New link code" : "Get link code" });
      btn.addEventListener("click", () => withBusy(btn, () => issueLinkCode(p)).catch(reportError));
      rows.append(el("tr", null,
        el("td", { text: p.name }),
        el("td", { text: p.role.toUpperCase() === "CA" ? "CA" : p.role[0].toUpperCase() + p.role.slice(1) }),
        el("td", null, el("span", { class: "pill " + (p.linked ? "ok" : "muted"), text: p.linked ? "Linked" : "Not linked" })),
        el("td", null, btn),
      ));
    }
    $("#people-empty").hidden = people.length > 0;
  }

  async function issueLinkCode(person) {
    const res = await api("POST", "/admin/users/" + encodeURIComponent(person.id) + "/link-code");
    $("#link-name").textContent = person.name;
    $("#link-value").textContent = res.code;
    $("#link-cmd").textContent = "/start " + res.code;
    $("#link-exp").textContent = new Date(res.expires_at).toLocaleString("en-IN", { dateStyle: "medium", timeStyle: "short" });
    $("#link-code").hidden = false;
    if (person.linked) toast("Using this code moves their Telegram link to the new chat.", "");
  }

  async function addPerson(event) {
    event.preventDefault();
    const form = event.currentTarget;
    const name = form.elements.name.value.trim();
    if (!name) return;
    await withBusy(form.querySelector("button"), async () => {
      try {
        await api("POST", "/admin/businesses/" + encodeURIComponent(state.currentId) + "/users", { name, role: form.elements.role.value });
        form.reset();
        toast("Person added. Get them a link code next.", "success");
        await loadPeople();
      } catch (err) { reportError(err); }
    });
  }

  // ---------- calendar ----------
  async function loadCalendar() {
    const days = $("#cal-days").value;
    const items = await api("GET", "/admin/businesses/" + encodeURIComponent(state.currentId) + "/calendar?days=" + encodeURIComponent(days));
    const rows = $("#cal-rows");
    rows.replaceChildren();
    for (const it of items) {
      const inDays = daysFromToday(it.due_date);
      const rel = inDays === 0 ? "today" : inDays === 1 ? "tomorrow" : inDays < 0 ? Math.abs(inDays) + " days ago" : "in " + inDays + " days";
      const link = safeUrl(it.source_url);
      rows.append(el("tr", { class: inDays <= 7 ? "soon" : null },
        el("td", { class: "when" }, formatDate(it.due_date), el("small", { text: rel })),
        el("td", null,
          it.name,
          el("span", { class: "badge " + it.confidence, text: CONFIDENCE[it.confidence] || it.confidence }),
          it.note ? el("span", { class: "note", text: it.note }) : null,
        ),
        el("td", { text: it.period_label }),
        el("td", null, link ? el("a", { href: link, target: "_blank", rel: "noopener noreferrer", text: "Rule" }) : "—"),
      ));
    }
    $("#cal-empty").hidden = items.length > 0;
    $("#cal-count").textContent = items.length ? items.length + " filing" + (items.length === 1 ? "" : "s") + " due" : "";
  }

  // ---------- ask ----------
  async function ask(event) {
    event.preventDefault();
    const form = event.currentTarget;
    const question = form.elements.question.value.trim();
    if (!question) return;
    const body = { question };
    if (form.elements.as_of.value) body.as_of = form.elements.as_of.value;
    await withBusy($("#ask-btn"), async () => {
      try {
        const res = await api("POST", "/query", body);
        renderAnswer(res);
      } catch (err) {
        if (err instanceof ApiError && err.status === 503) toast("The answer models are busy right now. Try again in a minute.", "error");
        else reportError(err);
      }
    });
  }

  function renderAnswer(res) {
    $("#ask-answer").textContent = res.answer;
    $("#ask-meta").textContent = "Answered in " + res.latency_seconds.toFixed(1) + " s from " + res.sources.length + " source" + (res.sources.length === 1 ? "" : "s") + ".";
    const list = $("#ask-sources");
    list.replaceChildren();
    for (const s of res.sources) {
      const link = safeUrl(s.source_url);
      list.append(el("li", null,
        link ? el("a", { class: "cite", href: link, target: "_blank", rel: "noopener noreferrer", text: s.citation }) : el("span", { class: "cite", text: s.citation }),
        s.confidence ? el("span", { class: "badge " + s.confidence, text: CONFIDENCE[s.confidence] || s.confidence }) : null,
        s.effective_from ? el("span", { class: "muted", text: " · in force from " + s.effective_from }) : null,
        el("p", { class: "excerpt", text: s.excerpt }),
      ));
    }
    $("#ask-result").hidden = false;
  }

  // ---------- tabs ----------
  async function showTab(name) {
    state.tab = name;
    for (const tab of document.querySelectorAll(".tabs [data-tab]")) {
      tab.setAttribute("aria-selected", tab.dataset.tab === name ? "true" : "false");
    }
    for (const panel of document.querySelectorAll(".panel")) panel.hidden = panel.dataset.panel !== name;
    if (state.isNew || state.currentId === null) return;
    try {
      if (name === "people") await loadPeople();
      else if (name === "calendar") await loadCalendar();
    } catch (err) { reportError(err); }
  }

  // ---------- wire up ----------
  document.addEventListener("DOMContentLoaded", () => {
    $("#token-form").addEventListener("submit", (e) => {
      e.preventDefault();
      const input = $("#token");
      const token = input.value.trim();
      input.value = "";
      if (token) signIn(token);
    });
    $("#signout").addEventListener("click", signOut);
    $("#health-btn").addEventListener("click", checkHealth);
    $("#new-business").addEventListener("click", startNewBusiness);
    for (const tab of document.querySelectorAll(".tabs [data-tab]")) {
      tab.addEventListener("click", () => showTab(tab.dataset.tab));
    }
    const pf = $("#profile-form");
    pf.addEventListener("submit", saveProfile);
    pf.addEventListener("input", syncProfileControls);
    pf.addEventListener("change", syncProfileControls);
    $("#person-form").addEventListener("submit", addPerson);
    $("#cal-days").addEventListener("change", () => loadCalendar().catch(reportError));
    $("#ask-form").addEventListener("submit", ask);

    if (memoryToken) signIn(memoryToken);
    else showSignedIn(false);
  });
})();
