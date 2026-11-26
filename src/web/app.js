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
    clearPack();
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
    clearPack();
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

  // ---------- receivables ----------
  const rcv = { data: null, paidInvoiceId: null };

  function inr(value) {
    const n = Math.round(Number(value));
    return Number.isFinite(n) ? "₹" + n.toLocaleString("en-IN") : "—";
  }

  function statusPill(inv) {
    if (inv.status === "overdue") return el("span", { class: "pill bad", text: inv.days_late + (inv.days_late === 1 ? " day late" : " days late") });
    if (inv.status === "paid_late") return el("span", { class: "pill warn", text: "Paid " + inv.days_late + (inv.days_late === 1 ? " day late" : " days late") });
    if (inv.status === "paid") return el("span", { class: "pill ok", text: "Paid on time" });
    const left = daysFromToday(inv.due_date);
    return el("span", { class: "pill muted", text: left <= 0 ? "Due today" : "Due in " + left + (left === 1 ? " day" : " days") });
  }

  function sortInvoices(list) {
    const rank = { overdue: 0, due: 1, paid_late: 2, paid: 3 };
    return [...list].sort((a, b) =>
      rank[a.status] - rank[b.status] ||
      (a.status === "overdue" ? b.days_late - a.days_late : 0) ||
      a.due_date.localeCompare(b.due_date) ||
      a.invoice_no.localeCompare(b.invoice_no));
  }

  async function loadReceivables() {
    rcv.data = await api("GET", "/admin/businesses/" + encodeURIComponent(state.currentId) + "/invoices");
    renderReceivables();
  }

  function renderReceivables() {
    const d = rcv.data;
    if (!d) return;
    $("#rcv-outstanding").textContent = inr(d.totals.outstanding);
    $("#rcv-overdue").textContent = inr(d.totals.overdue);
    $("#rcv-interest").textContent = inr(d.totals.interest);

    const r = d.bank_rate;
    const pct = Number(r.rate_pct);
    const since = r.effective_from ? ", in force from " + formatDate(r.effective_from) : "";
    const src = r.confidence === "verified_primary" ? "" : " (secondary source, verify)";
    $("#rcv-rate").textContent =
      "MSMED Act s.16 interest: compound with monthly rests at 3 × RBI Bank Rate " + pct.toFixed(2) + "% = " +
      (pct * 3).toFixed(2) + "% a year" + since + src + ". Applies if you are a Udyam-registered micro or small enterprise. Confirm with your CA.";

    const clients = $("#rcv-clients");
    clients.replaceChildren();
    for (const c of d.clients) {
      clients.append(el("tr", null,
        el("td", { class: "lead", text: c.client }),
        el("td", { class: "num", "data-label": "Open bills", text: String(c.open_invoices) }),
        el("td", { class: "num", "data-label": "Outstanding", text: inr(c.outstanding) }),
        el("td", { class: "num", "data-label": "Overdue", text: Number(c.overdue) > 0 ? inr(c.overdue) + " · " + c.max_days_late + "d" : "—" }),
        el("td", { class: "num", "data-label": "Interest", text: Number(c.interest) > 0 ? inr(c.interest) : "—" }),
      ));
    }
    $("#rcv-empty").hidden = d.clients.length > 0;

    const names = $("#client-names");
    names.replaceChildren(...d.clients.map((c) => el("option", { value: c.client })));

    const showPaid = $("#rcv-show-paid").checked;
    const rows = $("#rcv-rows");
    rows.replaceChildren();
    const visible = sortInvoices(d.invoices).filter((inv) => showPaid || !inv.paid_on);
    for (const inv of visible) {
      const actions = el("div", { class: "row-actions" });
      if (!inv.paid_on) {
        const paid = el("button", { type: "button", class: "link", text: "Mark paid" });
        paid.addEventListener("click", () => openPaidDialog(inv));
        const remind = el("button", { type: "button", class: "link", text: "Reminder" });
        remind.addEventListener("click", () => withBusy(remind, () => showReminder(inv)).catch(reportError));
        actions.append(paid, remind);
      } else {
        const undo = el("button", { type: "button", class: "link", text: "Undo paid" });
        undo.addEventListener("click", () => withBusy(undo, () => setPaid(inv, null)).catch(reportError));
        actions.append(undo);
      }
      const del = el("button", { type: "button", class: "link danger", text: "Delete" });
      del.addEventListener("click", () => deleteInvoice(inv).catch(reportError));
      actions.append(del);

      const due = el("td", { class: "when", "data-label": "Due" }, formatDate(inv.due_date),
        el("small", { text: inv.term_capped ? "term capped at 45 days by law" : inv.term_days + "-day term" }));
      rows.append(el("tr", null,
        el("td", { text: inv.invoice_no }),
        el("td", { text: inv.client }),
        el("td", { class: "num", "data-label": "Amount", text: inr(inv.amount) }),
        due,
        el("td", null, statusPill(inv)),
        el("td", { class: "num", "data-label": "Interest", text: Number(inv.interest) > 0 ? inr(inv.interest) : "—" }),
        el("td", null, actions),
      ));
    }
    $("#rcv-rows-empty").hidden = visible.length > 0;
    $("#rcv-rows-empty").textContent = d.invoices.length && !showPaid ? "No unpaid bills. Tick “Show paid bills” to see the rest." : "No invoices yet.";
  }

  function readInvoice() {
    const f = $("#invoice-form").elements;
    const body = {
      invoice_no: f.invoice_no.value.trim(),
      client: f.client.value.trim(),
      invoice_date: f.invoice_date.value,
      amount: f.amount.value.trim(),
    };
    if (f.acceptance_date.value) body.acceptance_date = f.acceptance_date.value;
    if (f.agreed_days.value !== "") body.agreed_days = Number(f.agreed_days.value);
    if (f.paid_on.value) body.paid_on = f.paid_on.value;
    return body;
  }

  function showErrors(selector, messages) {
    const box = $(selector);
    box.replaceChildren(...messages.map((m) => el("li", { text: m })));
    box.hidden = !messages.length;
  }

  async function addInvoice(event) {
    event.preventDefault();
    const body = readInvoice();
    const local = [];
    if (!body.invoice_no) local.push("Invoice number is required.");
    if (!body.client) local.push("Client is required.");
    if (!body.invoice_date) local.push("Invoice date is required.");
    if (!(Number(body.amount) > 0)) local.push("Amount must be more than zero.");
    if ("agreed_days" in body && !(Number.isInteger(body.agreed_days) && body.agreed_days >= 0 && body.agreed_days <= 365)) {
      local.push("Credit days must be a whole number from 0 to 365.");
    }
    showErrors("#invoice-errors", local);
    if (local.length) return;
    await withBusy($("#invoice-save"), async () => {
      try {
        await api("POST", "/admin/businesses/" + encodeURIComponent(state.currentId) + "/invoices", body);
        $("#invoice-form").reset();
        toast("Invoice " + body.invoice_no + " added.", "success");
        await loadReceivables();
      } catch (err) {
        if (err instanceof ApiError && err.status === 422) showErrors("#invoice-errors", describeValidation(err.detail));
        else if (err instanceof ApiError && err.status === 409) showErrors("#invoice-errors", [String(err.detail)]);
        else reportError(err);
      }
    });
  }

  async function importCsv() {
    const file = $("#csv-file").files[0];
    showErrors("#csv-errors", []);
    if (!file) { toast("Choose a CSV file first.", "error"); return; }
    if (file.size > 1000000) { showErrors("#csv-errors", ["The file is larger than 1 MB. Split it and import in parts."]); return; }
    await withBusy($("#csv-import"), async () => {
      try {
        const res = await api("POST", "/admin/businesses/" + encodeURIComponent(state.currentId) + "/invoices/import", { csv: await file.text() });
        $("#csv-file").value = "";
        toast("Imported " + res.created + " invoice" + (res.created === 1 ? "" : "s") + ".", "success");
        await loadReceivables();
      } catch (err) {
        if (err instanceof ApiError && err.status === 422 && err.detail && Array.isArray(err.detail.errors)) {
          showErrors("#csv-errors", ["Nothing was imported. Fix these rows and try again:",
            ...err.detail.errors.map((e) => (e.line ? "Line " + e.line + ": " : "") + e.message)]);
        } else if (err instanceof ApiError && (err.status === 409 || err.status === 422)) {
          showErrors("#csv-errors", [typeof err.detail === "string" ? err.detail : "The file could not be imported."]);
        } else reportError(err);
      }
    });
  }

  function openPaidDialog(inv) {
    rcv.paidInvoiceId = inv.id;
    $("#paid-invoice").textContent = inv.invoice_no;
    const input = $("#paid-form").elements.paid_on;
    input.value = rcv.data.today;
    input.max = rcv.data.today;
    $("#paid-dialog").showModal();
  }

  async function setPaid(inv, paidOn) {
    await api("PUT", "/admin/invoices/" + encodeURIComponent(inv.id) + "/paid", { paid_on: paidOn });
    toast(paidOn ? inv.invoice_no + " marked paid." : inv.invoice_no + " marked unpaid.", "success");
    await loadReceivables();
  }

  async function savePaid(event) {
    event.preventDefault();
    const paidOn = $("#paid-form").elements.paid_on.value;
    if (!paidOn) return;
    const inv = rcv.data.invoices.find((i) => i.id === rcv.paidInvoiceId);
    if (!inv) return;
    try {
      await setPaid(inv, paidOn);
      $("#paid-dialog").close();
    } catch (err) {
      reportError(err);
    }
  }

  async function deleteInvoice(inv) {
    if (!window.confirm("Delete invoice " + inv.invoice_no + " for " + inv.client + "? This cannot be undone.")) return;
    await api("DELETE", "/admin/invoices/" + encodeURIComponent(inv.id));
    toast(inv.invoice_no + " deleted.", "success");
    await loadReceivables();
  }

  async function showReminder(inv) {
    const res = await api("GET", "/admin/invoices/" + encodeURIComponent(inv.id) + "/reminder");
    const box = $("#reminder-text");
    box.value = res.text;
    $("#reminder-dialog").showModal();
    box.setSelectionRange(0, 0);
    box.scrollTop = 0;
  }

  async function copyReminder() {
    const text = $("#reminder-text").value;
    try {
      await navigator.clipboard.writeText(text);
      toast("Copied. Paste it into your email or WhatsApp.", "success");
    } catch {
      $("#reminder-text").select();
      toast("Press Ctrl+C (or ⌘C) to copy the selected text.", "");
    }
  }

  // ---------- GST check (P4) ----------
  const gst = { rates: null };

  async function loadGst() {
    if (!gst.rates) gst.rates = await api("GET", "/admin/gst-rates");
    const select = $("#gst-service");
    if (!select.options.length) {
      select.replaceChildren(...gst.rates.map((r) => el("option", { value: r.key, text: r.label })));
      syncGstGuide();
    }
    const rows = $("#gst-rates");
    rows.replaceChildren();
    for (const r of gst.rates) {
      const history = r.periods.map((p) => Number(p.rate) + "% from " + formatDate(p.start)).join(" → ");
      rows.append(el("tr", null,
        el("td", null, r.label, r.confidence === "conflicting" ? el("span", { class: "badge conflicting", text: "Conflicting" }) : null),
        el("td", { "data-label": "SAC", text: r.sac }),
        el("td", { class: "num", "data-label": "Rate today", text: r.current_rate === null ? "—" : Number(r.current_rate) + "%" }),
        el("td", { class: "muted", "data-label": "History", text: history }),
      ));
    }
  }

  function syncGstGuide() {
    const r = (gst.rates || []).find((x) => x.key === $("#gst-service").value);
    $("#gst-guide").textContent = r ? r.guide + " SAC heading " + r.sac + "." : "";
  }

  async function checkGst(event) {
    event.preventDefault();
    const f = $("#gst-form").elements;
    const body = {
      service: f.service.value,
      supply_date: f.supply_date.value,
      invoice_date: f.invoice_date.value,
      taxable_value: f.taxable_value.value.trim(),
      rate_charged: f.rate_charged.value,
      payment_date: f.payment_date.value || null,
      po_date: f.po_date.value || null,
      gst_amount: f.gst_amount.value.trim() || null,
      sac: f.sac.value.trim() || null,
    };
    const local = [];
    if (!body.supply_date) local.push("Enter the date the work was done.");
    if (!body.invoice_date) local.push("Enter the invoice date.");
    if (!(Number(body.taxable_value) > 0)) local.push("Taxable value must be more than zero.");
    if (body.sac && !/^\d{4,8}$/.test(body.sac)) local.push("SAC must be 4 to 8 digits.");
    showErrors("#gst-errors", local);
    if (local.length) return;
    await withBusy($("#gst-btn"), async () => {
      try {
        renderGst(await api("POST", "/admin/gst-check", body));
      } catch (err) {
        if (err instanceof ApiError && err.status === 422) showErrors("#gst-errors", describeValidation(err.detail));
        else reportError(err);
      }
    });
  }

  function renderGst(r) {
    const labels = { ok: ["Correct rate", "ok"], under_charged: ["Under-charged", "bad"], over_charged: ["Over-charged", "warn"], unknown: ["Can't tell", "muted"] };
    const [text, kind] = labels[r.status] || [r.status, "muted"];
    const pill = $("#gst-status");
    pill.textContent = text;
    pill.className = "pill " + kind;
    $("#gst-expected").textContent = r.expected_rate === null ? "Expected rate: unknown" : "Expected rate: " + Number(r.expected_rate) + "%";
    const diff = Number(r.tax_difference);
    $("#gst-diff").textContent = diff > 0 ? "· short by " + inr(diff) : diff < 0 ? "· over by " + inr(-diff) : "";
    $("#gst-basis").textContent = r.basis;
    const warns = $("#gst-warnings");
    warns.replaceChildren(...r.warnings.map((w) => el("li", { text: w })));
    const conf = r.confidence === "verified_primary" ? "Verified source" : r.confidence === "conflicting" ? "Sources disagree" : "Secondary source, verify";
    $("#gst-source").textContent = conf + ". " + r.note + " Confirm with your CA.";
    $("#gst-result").hidden = false;
  }

  // ---------- compliance pack (P5) ----------
  const pack = { data: null };

  function clearPack() {
    pack.data = null;
    $("#pack-result").hidden = true;
    $("#pack-rows").replaceChildren();
    $("#pack-form").reset();
  }

  function download(filename, text, type) {
    const url = URL.createObjectURL(new Blob([text], { type }));
    const link = el("a", { href: url, download: filename });
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  async function buildPack(event) {
    event.preventDefault();
    const month = $("#pack-form").elements.month.value;
    const wages = $("#pack-wages").files[0];
    const muster = $("#pack-muster").files[0];
    const local = [];
    if (!month) local.push("Choose the wage month.");
    if (!wages) local.push("Choose the wage sheet CSV.");
    for (const f of [wages, muster]) if (f && f.size > 1000000) local.push(f.name + " is larger than 1 MB.");
    showErrors("#pack-errors", local);
    if (local.length) return;
    await withBusy($("#pack-btn"), async () => {
      try {
        const body = { month, wages_csv: await wages.text(), muster_csv: muster ? await muster.text() : null };
        pack.data = await api("POST", "/admin/businesses/" + encodeURIComponent(state.currentId) + "/compliance-pack", body);
        renderPack();
      } catch (err) {
        $("#pack-result").hidden = true;
        if (err instanceof ApiError && err.status === 422 && err.detail && Array.isArray(err.detail.errors)) {
          showErrors("#pack-errors", ["Fix these rows and try again:",
            ...err.detail.errors.map((e) => (e.line ? "Line " + e.line + ": " : "") + e.message)]);
        } else if (err instanceof ApiError && err.status === 422) {
          showErrors("#pack-errors", typeof err.detail === "string" ? [err.detail] : describeValidation(err.detail));
        } else reportError(err);
      }
    });
  }

  function renderPack() {
    const d = pack.data;
    const t = d.totals;
    $("#pack-gross").textContent = inr(t.gross);
    $("#pack-pf").textContent = inr(t.epf_employee + t.eps_employer + t.epf_employer_diff);
    $("#pack-esi").textContent = inr(Number(t.esi_employee) + Number(t.esi_employer));
    $("#pack-dues").textContent =
      d.month_label + ": pay wages by " + formatDate(d.wages_due) + "; deposit PF and ESI by " + formatDate(d.pf_esi_due) +
      ". PF ceiling " + inr(d.epf_ceiling) + (d.min_wage_daily ? "; TN minimum wage ₹" + d.min_wage_daily + "/day" : "") +
      ". PF shown excludes EPFO admin and EDLI charges, which the portal adds. ESI is shown to the paisa; the ESIC portal works out the final figure. Secondary sources; confirm with your CA.";
    $("#pack-warnings").replaceChildren(...d.warnings.map((w) => el("li", { text: w })));
    $("#pack-muster-issues").replaceChildren(...d.muster_issues.map((w) => el("li", { text: "Muster roll: " + w })));
    $("#pack-clean").hidden = d.warnings.length + d.muster_issues.length > 0;
    $("#pack-title").textContent = "Wage sheet · " + d.month_label + " · " + t.workers + " worker" + (t.workers === 1 ? "" : "s");
    const rows = $("#pack-rows");
    rows.replaceChildren();
    for (const r of d.rows) {
      rows.append(el("tr", { class: r.below_min_wage ? "soon" : null },
        el("td", { class: "lead" }, r.name, el("span", { class: "note", text: r.uan ? "UAN " + r.uan : "No UAN" })),
        el("td", { class: "num", "data-label": "Paid days", text: String(r.paid_days) }),
        el("td", { class: "num", "data-label": "Gross", text: inr(r.gross) }),
        el("td", { class: "num", "data-label": "PF (worker)", text: inr(r.epf_employee) }),
        el("td", { class: "num", "data-label": "ESI (worker)", text: Number(r.esi_employee) > 0 ? inr(r.esi_employee) : "—" }),
        el("td", { class: "num", "data-label": "Net pay", text: inr(r.net_pay) }),
        el("td", { class: "num", "data-label": "Your cost", text: inr(r.employer_cost) }),
      ));
    }
    $("#pack-notes").textContent = "EPF: " + d.notes.epf + " ESI: " + d.notes.esi;
    $("#pack-result").hidden = false;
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
      else if (name === "receivables") await loadReceivables();
      else if (name === "gst") await loadGst();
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
    $("#invoice-form").addEventListener("submit", addInvoice);
    $("#csv-import").addEventListener("click", importCsv);
    $("#rcv-show-paid").addEventListener("change", renderReceivables);
    $("#paid-form").addEventListener("submit", savePaid);
    $("#paid-cancel").addEventListener("click", () => $("#paid-dialog").close());
    $("#reminder-close").addEventListener("click", () => $("#reminder-dialog").close());
    $("#reminder-copy").addEventListener("click", copyReminder);
    $("#gst-form").addEventListener("submit", checkGst);
    $("#gst-service").addEventListener("change", syncGstGuide);
    $("#pack-form").addEventListener("submit", buildPack);
    $("#pack-ecr").addEventListener("click", () => pack.data && download("ECR_" + pack.data.month_label.replace(" ", "_") + ".txt", pack.data.ecr_text, "text/plain"));
    $("#pack-register").addEventListener("click", () => pack.data && download("wage_register_" + pack.data.month_label.replace(" ", "_") + ".csv", pack.data.register_csv, "text/csv"));

    if (memoryToken) signIn(memoryToken);
    else showSignedIn(false);
  });
})();
