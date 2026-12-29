/* ResearchLens — Archival Research Notebook Frontend (Zero dependencies, zero emojis) */

const CTX_COLORS = {
  "Stand-alone AI": "#1A56DB",
  "External test set": "#18794E",
  "AI-assisted doctors": "#B4690E",
  "Enriched reader study": "#C83E2B",
};
const ENTITY_COLORS = {
  Patients: "#1A56DB",
  Examinations: "#18794E",
  Mammograms: "#C83E2B",
  Images: "#B4690E",
};
const STARTER_QUESTIONS = [
  "Compare the AUC values reported in Paper 1 and Paper 2.",
  "What were the AUC values, confidence intervals and differences reported in both papers?",
  "In Paper 5, what AUC did the AI system achieve on the US screening data and in the six-reader enriched study?",
  "In Paper 4, how did mean radiologist AUC change when using AI support?",
];

const state = {
  status: null,
  dashboard: null,
  evalData: null,
  selectedFiles: [],
  activeCompareFiles: null,
  isStreaming: false,
  settingsInitialized: false,
};

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function showToast(msg) {
  const el = $("#toast");
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => el.classList.add("hidden"), 2600);
}

/* Hover tooltip */
const tooltip = $("#tooltip");
document.addEventListener("mousemove", (e) => {
  const target = e.target.closest("[data-tip]");
  if (!target) { tooltip.classList.add("hidden"); return; }
  tooltip.innerHTML = target.getAttribute("data-tip");
  tooltip.classList.remove("hidden");
  tooltip.style.left = `${Math.min(window.innerWidth - 310, e.clientX + 14)}px`;
  tooltip.style.top = `${Math.min(window.innerHeight - 130, e.clientY + 14)}px`;
});

function renderMarkdown(md) {
  const lines = esc(md || "").split("\n");
  const out = [];
  let inList = false;
  for (const line of lines) {
    const trimmed = line.trim();
    if (!trimmed) {
      if (inList) { out.push("</ul>"); inList = false; }
      continue;
    }
    const inline = (s) =>
      s
        .replace(/`([^`]+)`/g, "<code>$1</code>")
        .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
        .replace(/\*([^*]+)\*/g, "<em>$1</em>");
    if (/^[-*•]\s+/.test(trimmed)) {
      if (!inList) { out.push("<ul>"); inList = true; }
      out.push(`<li>${inline(trimmed.replace(/^[-*•]\s+/, ""))}</li>`);
    } else if (/^#{1,4}\s+/.test(trimmed)) {
      if (inList) { out.push("</ul>"); inList = false; }
      out.push(`<p><strong>${inline(trimmed.replace(/^#{1,4}\s+/, ""))}</strong></p>`);
    } else {
      if (inList) { out.push("</ul>"); inList = false; }
      out.push(`<p>${inline(trimmed)}</p>`);
    }
  }
  if (inList) out.push("</ul>");
  return out.join("");
}

function tagHtml(key, customText) {
  const map = {
    directly_comparable: ["tag-sage", "directly comparable"],
    partially_comparable: ["tag-ochre", "partially comparable"],
    not_directly_comparable: ["tag-red", "not directly comparable"],
    insufficient_evidence: ["tag-pencil", "insufficient evidence"],
    strong: ["tag-sage", "strong"],
    moderate: ["tag-blue", "moderate"],
    interpretive: ["tag-ochre", "interpretive"],
    unverified: ["tag-red", "unverified"],
    observed_gap: ["tag-red", "observed"],
    potential_gap: ["tag-ochre", "potential"],
    research_hypothesis: ["tag-blue", "hypothesis"],
    supported: ["tag-sage", "supported"],
    weakly_supported: ["tag-ochre", "weakly supported"],
    needs_review: ["tag-red", "needs review"],
  };
  const [cls, label] = map[key] || ["tag-pencil", key];
  return `<span class="tag ${cls}">${esc(customText || label)}</span>`;
}

function compatText(key) {
  return {
    directly_comparable: `<span class="tag tag-sage">Yes</span>`,
    partially_comparable: `<span class="tag tag-ochre">Partly</span>`,
    not_directly_comparable: `<span class="tag tag-red">No</span>`,
    insufficient_evidence: `<span class="tag tag-pencil">Unclear</span>`,
  }[key] || "—";
}

/* Tabs */
$$(".nav-tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    const tab = btn.dataset.tab;
    $$(".nav-tab").forEach((b) => b.classList.toggle("active", b === btn));
    $$(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tab}`));
    if ((tab === "compare" || tab === "gaps") && state.status?.ready && !state.dashboard) loadDashboard();
    if (tab === "eval" && !state.evalData) loadEval();
    if (tab === "explorer" && state.status?.ready) loadChunks();
  });
});

/* Status polling */
async function pollStatus() {
  try {
    const res = await fetch("/api/status");
    const data = await res.json();
    state.status = data;
    if (!data.ready) {
      $("#loadingBanner").classList.remove("hidden");
      if (data.error) {
        $("#loadingBanner").innerHTML = `<span>Failed to initialize: ${esc(data.error)}</span>`;
        return;
      }
      setTimeout(pollStatus, 1100);
      return;
    }
    $("#loadingBanner").classList.add("hidden");
    renderStatus(data);
    loadDashboard();
    loadEval();
    loadChunks();
  } catch {
    setTimeout(pollStatus, 2000);
  }
}

function renderStatus(data) {
  $("#paperCountPill").textContent = String(data.papers.length).padStart(2, "0");
  $("#cacheCountInline").textContent = data.cached_answers;
  const activeModel = $("#modelSelect").value || data.default_model;
  const mrrTxt = data.eval_mrr != null ? ` · MRR ${data.eval_mrr.toFixed(3)}` : "";
  $("#runningMeta").textContent = `${data.papers.length} papers · ${data.total_vectors.toLocaleString()} passages${mrrTxt} · ${activeModel}`;

  if (!state.settingsInitialized) {
    $("#modelSelect").innerHTML = data.model_options
      .map((m) => `<option value="${esc(m)}" ${m === data.default_model ? "selected" : ""}>${esc(m)}</option>`)
      .join("");
    $("#thinkingSelect").value = data.default_thinking || "low";
    $("#maxTokens").value = data.default_max_tokens || 768;
    state.settingsInitialized = true;
  }

  const curScope = $("#queryScope").value;
  const opts = ['<option value="All papers">All papers</option>'].concat(
    data.papers.map((p) => `<option value="${esc(p.source_file)}">${esc(p.alias ? `${p.alias} — ` : "")}${esc(p.source_file)}</option>`)
  );
  $("#queryScope").innerHTML = opts.join("");
  if (curScope) $("#queryScope").value = curScope;

  const curExp = $("#expPaper").value;
  $("#expPaper").innerHTML = opts.join("");
  if (curExp) $("#expPaper").value = curExp;

  updateScopeBanner();

  if (!data.papers.length) {
    $("#paperList").innerHTML = `<div class="rail-empty">No manuscripts indexed.</div>`;
  } else {
    $("#paperList").innerHTML = data.papers
      .map((p, idx) => {
        const num = String(idx + 1).padStart(2, "0");
        return `
          <div class="rail-paper">
            <div class="rail-idx">${num}</div>
            <div class="rail-paper-body">
              <div class="rail-paper-name">${esc(p.source_file)}</div>
              <div class="rail-paper-meta">${p.pages} pp · ${p.text_chunks} prose · ${p.table_chunks} rows</div>
            </div>
            <button class="rail-del" title="Remove manuscript" onclick="deletePaper('${esc(encodeURIComponent(p.source_file))}', '${esc(p.source_file)}')">×</button>
          </div>`;
      })
      .join("");
  }

  if (!data.gemini_ready && data.gemini_error) {
    showToast(`Gemini unavailable: ${data.gemini_error}`);
  }
}

function updateScopeBanner() {
  const scope = $("#queryScope").value;
  const banner = $("#scopeBanner");
  if (!scope || scope === "All papers") {
    banner.classList.add("hidden");
  } else {
    banner.classList.remove("hidden");
    banner.textContent = `Scoped to single manuscript: ${scope}`;
  }
}
$("#queryScope").addEventListener("change", updateScopeBanner);
$("#modelSelect").addEventListener("change", () => {
  if (state.status?.ready) renderStatus(state.status);
});

/* Upload & delete */
const dropzone = $("#dropzone");
const pdfInput = $("#pdfInput");

function updateSelectedFiles(files) {
  state.selectedFiles = Array.from(files).filter((f) => f.name.toLowerCase().endsWith(".pdf"));
  $("#selectedFilesList").innerHTML = state.selectedFiles
    .map((f) => `<div class="rail-file">— ${esc(f.name)}</div>`)
    .join("");
  $("#uploadBtn").disabled = state.selectedFiles.length === 0;
}

pdfInput.addEventListener("change", (e) => updateSelectedFiles(e.target.files));
dropzone.addEventListener("dragover", (e) => { e.preventDefault(); dropzone.classList.add("dragover"); });
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  updateSelectedFiles(e.dataTransfer.files);
});

$("#uploadBtn").addEventListener("click", async () => {
  if (!state.selectedFiles.length) return;
  const statusEl = $("#uploadStatus");
  statusEl.classList.remove("hidden");
  statusEl.textContent = `Indexing ${state.selectedFiles.length} PDF(s)…`;
  $("#uploadBtn").disabled = true;

  const form = new FormData();
  state.selectedFiles.forEach((f) => form.append("files", f));
  form.append("mode", $("#ingestMode").value);
  form.append("extract_tables", "true");

  try {
    const res = await fetch("/api/upload", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Upload failed");
    statusEl.textContent = `Indexed. ${data.total_vectors.toLocaleString()} total passages.`;
    state.selectedFiles = [];
    pdfInput.value = "";
    $("#selectedFilesList").innerHTML = "";
    showToast("Corpus updated.");
    state.dashboard = null;
    await pollStatus();
  } catch (err) {
    statusEl.textContent = `Error: ${err.message}`;
  } finally {
    $("#uploadBtn").disabled = state.selectedFiles.length === 0;
  }
});

window.deletePaper = async function (encoded, name) {
  if (!confirm(`Remove "${name}" from the index?`)) return;
  showToast("Removing manuscript…");
  const res = await fetch(`/api/papers/${encoded}`, { method: "DELETE" });
  if (res.ok) {
    showToast("Removed and re-indexed.");
    state.dashboard = null;
    state.activeCompareFiles = null;
    await pollStatus();
  }
};

$("#clearChatBtn").addEventListener("click", () => { renderChatWelcome(); showToast("Notes cleared."); });
$("#clearCacheBtn").addEventListener("click", async () => {
  await fetch("/api/cache/clear", { method: "POST" });
  $("#cacheCountInline").textContent = "0";
  showToast("Cache reset.");
});

/* ------------------------------------------------------------------
 * Tab 1: Notebook (Q&A)
 * ------------------------------------------------------------------ */
function renderChatWelcome() {
  $("#chatMessages").innerHTML = `
    <div class="nb-welcome" id="welcomeState">
      <div class="nb-welcome-eyebrow">Research Notebook</div>
      <h1 class="nb-welcome-title">Interrogate your reading pile with verbatim evidence.</h1>
      <p class="nb-welcome-sub">Every note cites its exact manuscript, page number, and source passage.</p>
      <div class="prompt-index-label">Suggested inquiries</div>
      ${STARTER_QUESTIONS.map((q, i) => `
        <div class="prompt-row" onclick="sendQuestion('${esc(q.replace(/'/g, "\\'"))}')">
          <span class="prompt-num">0${i + 1}</span>
          <span>${esc(q)}</span>
        </div>`).join("")}
    </div>`;
}
renderChatWelcome();

function renderSourcesHtml(sources) {
  if (!sources || !sources.length) return "";
  return `
    <details class="footnotes">
      <summary>Citations (${sources.length} passages)</summary>
      ${sources.map((s) => `
        <div class="fn-item ${esc(s.content_type)}">
          <div class="fn-head">
            [${s.rank}] <strong>${esc(s.source_file)}</strong> · p. ${esc(s.page)} · ${esc(s.content_type)}${s.reranker_score != null ? ` · score ${s.reranker_score.toFixed(2)}` : ""}${s.retrieval_method === "exact_dataset_metadata" ? " · exact row" : ""}
          </div>
          <div class="fn-excerpt">${esc(s.content)}</div>
        </div>`).join("")}
    </details>`;
}

window.sendQuestion = async function (q) {
  const question = (q || "").trim();
  if (!question || state.isStreaming) return;
  if (!state.status?.ready) { showToast("Models still loading…"); return; }

  const container = $("#chatMessages");
  const welcome = $("#welcomeState");
  if (welcome) welcome.remove();

  container.insertAdjacentHTML(
    "beforeend",
    `<div class="entry-q"><div class="entry-q-mark">Q.</div><div class="entry-q-text">${esc(question)}</div></div>`
  );

  const ansEl = document.createElement("div");
  ansEl.className = "entry-a";
  ansEl.innerHTML = `<em style="color:var(--pencil);">Searching indexed passages…</em>`;
  const metaEl = document.createElement("div");
  metaEl.className = "entry-meta";
  const fnEl = document.createElement("div");
  container.append(ansEl, metaEl, fnEl);
  window.scrollTo({ top: document.body.scrollHeight, behavior: "smooth" });

  state.isStreaming = true;
  $("#sendBtn").disabled = true;
  let answerText = "";
  let gotFirst = false;

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        selected_paper: $("#queryScope").value,
        model: $("#modelSelect").value,
        thinking_level: $("#thinkingSelect").value,
        max_output_tokens: Number($("#maxTokens").value) || 768,
        rerank_candidates: Number($("#rerankCandidates").value) || 12,
        final_top_k: Number($("#finalTopK").value) || 6,
      }),
    });
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split("\n\n");
      buffer = parts.pop() || "";
      for (const chunk of parts) {
        const lines = chunk.split("\n");
        let evt = "message", dataLine = "";
        for (const l of lines) {
          if (l.startsWith("event:")) evt = l.slice(6).trim();
          if (l.startsWith("data:")) dataLine += l.slice(5).trim();
        }
        if (!dataLine) continue;
        const payload = JSON.parse(dataLine);
        if (evt === "token") {
          if (!gotFirst) { gotFirst = true; ansEl.innerHTML = ""; }
          answerText += payload.text;
          ansEl.innerHTML = renderMarkdown(answerText);
        } else if (evt === "sources") {
          fnEl.innerHTML = renderSourcesHtml(payload.sources);
        } else if (evt === "done") {
          metaEl.textContent = (payload.timing || "").replace("⏱ ", "").replace("⚡ ", "");
          fnEl.innerHTML = renderSourcesHtml(payload.sources);
          if (payload.cached_answers != null) $("#cacheCountInline").textContent = payload.cached_answers;
        } else if (evt === "error") {
          ansEl.innerHTML = `<p style="color:var(--red-ink);">Error: ${esc(payload.message)}</p>`;
        }
      }
    }
  } catch (err) {
    ansEl.innerHTML = `<p style="color:var(--red-ink);">Request failed: ${esc(err.message)}</p>`;
  } finally {
    state.isStreaming = false;
    $("#sendBtn").disabled = false;
  }
};

$("#chatForm").addEventListener("submit", (e) => {
  e.preventDefault();
  const q = $("#chatInput").value;
  $("#chatInput").value = "";
  sendQuestion(q);
});

/* ------------------------------------------------------------------
 * Tab 2: Comparison Sheet (Archival Journal Style)
 * ------------------------------------------------------------------ */
async function loadDashboard() {
  try {
    const query =
      state.activeCompareFiles && state.activeCompareFiles.length
        ? `?papers=${encodeURIComponent(state.activeCompareFiles.join("||"))}`
        : "";
    const res = await fetch(`/api/dashboard${query}`);
    const data = await res.json();
    state.dashboard = data;
    if (state.activeCompareFiles === null) {
      state.activeCompareFiles = data.cards.map((c) => c.source_file);
    }
    renderCompareChips(data);
    renderCompareSheet(data);
    renderGapsSheet(data);
  } catch (err) {
    $("#compareContent").innerHTML = `<div class="quiet-empty">Failed to load comparison: ${esc(err.message)}</div>`;
  }
}

function renderCompareChips(data) {
  const bar = $("#compareChips");
  const activeSet = new Set(state.activeCompareFiles || []);
  bar.innerHTML = data.cards
    .map((c) => `<button class="chip-toggle ${activeSet.has(c.source_file) ? "active" : ""}" data-file="${esc(c.source_file)}">${esc(c.label)}</button>`)
    .join("");
  bar.querySelectorAll(".chip-toggle").forEach((chip) => {
    chip.addEventListener("click", () => {
      const f = chip.dataset.file;
      const set = new Set(state.activeCompareFiles || []);
      if (set.has(f)) { if (set.size > 1) set.delete(f); } else { set.add(f); }
      state.activeCompareFiles = Array.from(set);
      loadDashboard();
    });
  });

  const missingCount = data.missing_profiles.length;
  $("#extractMissingBtn").textContent = missingCount ? `Extract missing (${missingCount})` : "All extracted";
  $("#extractMissingBtn").disabled = missingCount === 0 || !state.status?.gemini_ready;
  $("#reextractAllBtn").disabled = !state.status?.gemini_ready;
}

$("#extractMissingBtn").addEventListener("click", () => runExtract(null));
$("#reextractAllBtn").addEventListener("click", () => runExtract("__all__"));

window.runExtract = async function (target) {
  showToast(target === "__all__" ? "Re-extracting profiles…" : "Extracting profiles…");
  const res = await fetch("/api/profiles/extract", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ source_file: target, model: $("#modelSelect").value }),
  });
  const data = await res.json();
  if (data.ok) {
    showToast(`Extracted ${data.results.length} profile(s).`);
    state.dashboard = null;
    await pollStatus();
  } else {
    showToast(data.error || "Extraction failed.");
  }
};

function buildDumbbellSvg(pairs) {
  const rowH = 60;
  const padL = 225;
  const padR = 54;
  const padT = 32;
  const padB = 40;
  const width = 820;
  const plotW = width - padL - padR;
  const height = padT + pairs.length * rowH + padB;

  const minVal = Math.max(0.50, Math.min(...pairs.map((p) => Math.min(p.human_auc, p.ai_auc))) - 0.05);
  const maxVal = Math.min(1.00, Math.max(...pairs.map((p) => Math.max(p.human_auc, p.ai_auc))) + 0.06);
  const xOf = (v) => padL + ((v - minVal) / (maxVal - minVal)) * plotW;

  const ticks = [];
  for (let t = Math.ceil(minVal * 20) / 20; t <= maxVal + 0.001; t += 0.05) {
    const x = xOf(t);
    ticks.push(`
      <line x1="${x.toFixed(1)}" y1="${padT - 8}" x2="${x.toFixed(1)}" y2="${height - padB}" stroke="#E1E6EB" stroke-dasharray="2,3" stroke-width="1" />
      <text x="${x.toFixed(1)}" y="${height - padB + 17}" text-anchor="middle" font-family="ui-monospace,Consolas,monospace" font-size="10.5" fill="#64707D">${t.toFixed(2)}</text>
    `);
  }

  const rows = pairs.map((p, i) => {
    const y = padT + i * rowH + rowH / 2;
    const xH = xOf(p.human_auc);
    const xA = xOf(p.ai_auc);
    const aiColor = p.ai_type === "AI + Radiologists" ? "#18794E" : "#1A56DB";
    const mid = (xH + xA) / 2;
    const sign = p.diff >= 0 ? "+" : "";
    const tip = esc(`<strong>${p.label}</strong><br>Doctors alone: ${p.human_auc.toFixed(3)} (${p.human_ci})<br>${p.ai_type}: ${p.ai_auc.toFixed(3)} (${p.ai_ci})<br>Difference: ${sign}${p.diff.toFixed(3)}`);
    return `
      <g data-tip="${tip}" style="cursor:pointer;">
        <rect x="0" y="${y - rowH / 2}" width="${width}" height="${rowH}" fill="transparent" />
        <text x="${padL - 14}" y="${y + 4}" text-anchor="end" font-family="Georgia,serif" font-size="12.5" fill="#171B20">${esc(p.label)}</text>
        <line x1="${xH.toFixed(1)}" y1="${y}" x2="${xA.toFixed(1)}" y2="${y}" stroke="#171B20" stroke-width="1.6" />
        <circle cx="${xH.toFixed(1)}" cy="${y}" r="6.5" fill="#C83E2B" stroke="#FFFFFF" stroke-width="1.5" />
        <circle cx="${xA.toFixed(1)}" cy="${y}" r="6.5" fill="${aiColor}" stroke="#FFFFFF" stroke-width="1.5" />
        <text x="${(xH - 11).toFixed(1)}" y="${y + 4}" text-anchor="end" font-family="ui-monospace,Consolas,monospace" font-size="11.5" font-weight="700" fill="#C83E2B">${p.human_auc.toFixed(3)}</text>
        <text x="${(xA + 11).toFixed(1)}" y="${y + 4}" text-anchor="start" font-family="ui-monospace,Consolas,monospace" font-size="11.5" font-weight="700" fill="${aiColor}">${p.ai_auc.toFixed(3)}</text>
        <text x="${mid.toFixed(1)}" y="${(y - 11).toFixed(1)}" text-anchor="middle" font-family="ui-monospace,Consolas,monospace" font-size="10.5" font-weight="700" fill="#18794E">${sign}${p.diff.toFixed(3)}</text>
      </g>`;
  });

  return `
    <div class="dumbbell-wrap">
      <svg viewBox="0 0 ${width} ${height}" xmlns="http://www.w3.org/2000/svg">
        <line x1="${padL}" y1="${height - padB}" x2="${width - padR}" y2="${height - padB}" stroke="#171B20" stroke-width="1" />
        ${ticks.join("")}
        ${rows.join("")}
        <text x="${padL + plotW / 2}" y="${height - 6}" text-anchor="middle" font-family="ui-monospace,Consolas,monospace" font-size="10" fill="#64707D">AUC SCORE (IDENTICAL CASES TESTED)</text>
      </svg>
    </div>`;
}

function renderCompareSheet(data) {
  const activeSet = new Set(data.active_ids);
  const activeCards = data.cards.filter((c) => activeSet.has(c.source_file));
  if (!activeCards.length) {
    $("#compareContent").innerHTML = `<div class="quiet-empty">No profiles extracted yet.</div>`;
    return;
  }

  const indexGrid = `
    <div class="sec-head" style="margin-top:4px;"><span class="sec-num">I.</span><span class="sec-title">Indexed Studies</span></div>
    <div class="index-grid">
      ${activeCards.map((c) => `
        <div class="index-cell">
          <div class="ic-top">
            <span class="ic-alias">${esc(c.label)}</span>
            <span class="ic-flag ${c.review_flags.length === 0 ? "ok" : "warn"}">${c.review_flags.length === 0 ? `verified ${Math.round(c.extraction_accuracy * 100)}%` : `${c.review_flags.length} flag`}</span>
          </div>
          <div class="ic-title">${esc(c.short_title)}</div>
          <div class="ic-metric">${esc(c.primary_result)}</div>
          <div class="ic-meta">Size: ${esc(c.sample_size)}<br>${esc(c.short_domain)}</div>
        </div>`).join("")}
    </div>
    ${data.takeaways.length ? `<div class="margin-note"><strong>Summary notes.</strong><ul>${data.takeaways.map((t) => `<li>${t}</li>`).join("")}</ul></div>` : ""}`;

  const h2hSection = data.head_to_head.length ? `
    <div class="sec-head"><span class="sec-num">II.</span><span class="sec-title">Head-to-Head Results (Same Cases)</span></div>
    <p class="sec-note">Within-study comparisons where AI (or AI-assisted reading) and human readers were evaluated on identical cases. Hover any row for confidence intervals.</p>
    <div class="figure-block">
      <div class="fig-legend">
        <span><i class="swatch" style="background:#C83E2B"></i>Radiologists alone</span>
        <span><i class="swatch" style="background:#18794E"></i>AI + Radiologists</span>
        <span><i class="swatch" style="background:#1A56DB"></i>AI alone</span>
        <span style="color:var(--sage);">+0.xxx gain over doctors</span>
      </div>
      ${buildDumbbellSvg(data.head_to_head)}
    </div>
    <div class="margin-note sage"><strong>Reading note:</strong> In every paired study here, AI either outperformed human readers alone or raised reader performance when used as assistance.</div>` : "";

  const aucSection = data.standalone_aucs.length ? `
    <div class="sec-head"><span class="sec-num">III.</span><span class="sec-title">Test Cohort AUC Scores</span></div>
    <p class="sec-note">Horizontal bars begin at 0.00 to preserve visual proportion. Colors distinguish evaluation settings; hover for 95% CI.</p>
    <div class="figure-block">
      <div class="fig-legend">
        ${Object.entries(CTX_COLORS).filter(([k]) => data.standalone_aucs.some((a) => a.context === k))
          .map(([k, col]) => `<span><i class="swatch-sq" style="background:${col}"></i>${esc(k)}</span>`).join("")}
      </div>
      <div class="ink-bars">
        ${data.standalone_aucs.map((a) => {
          const col = CTX_COLORS[a.context] || "#1A56DB";
          const tip = esc(`<strong>${a.label}</strong><br>${a.context}<br>Subject: ${a.subject}<br>AUC: ${a.auc.toFixed(3)}<br>CI: ${a.ci}`);
          return `
            <div class="ink-bar-row" data-tip="${tip}">
              <div class="ink-bar-lbl">${esc(a.label)}</div>
              <div class="ink-bar-track"><div class="ink-bar-fill" style="width:${(a.auc * 100).toFixed(1)}%;background:${col};"></div></div>
              <div class="ink-bar-val">${a.auc.toFixed(3)}</div>
            </div>`;
        }).join("")}
      </div>
    </div>
    <div class="margin-note"><strong>Caution:</strong> Raw AUC depends heavily on cohort difficulty. A lower figure on a biopsy-enriched set does not imply a weaker model than a higher figure on routine screening.</div>` : "";

  const maxSS = data.sample_sizes.length ? Math.max(...data.sample_sizes.map((s) => s.count)) : 1;
  const ssSection = data.sample_sizes.length ? `
    <div class="sec-head"><span class="sec-num">IV.</span><span class="sec-title">Reported Sample Sizes</span></div>
    <p class="sec-note">Bars are shaded by counted unit so incompatible denominators remain visibly separate.</p>
    <div class="ink-bars">
      ${data.sample_sizes.map((s) => {
        const col = ENTITY_COLORS[s.entity] || "#64707D";
        return `
          <div class="ink-bar-row" data-tip="${esc(`${s.label}<br>${s.display} (${s.entity})`)}">
            <div class="ink-bar-lbl">${esc(s.label)}</div>
            <div class="ink-bar-track"><div class="ink-bar-fill" style="width:${Math.max(4, (s.count / maxSS) * 100).toFixed(1)}%;background:${col};"></div></div>
            <div class="ink-bar-val">${esc(s.display)}</div>
          </div>`;
      }).join("")}
    </div>
    <div class="margin-note red"><strong>Unit caution:</strong> One patient can contribute multiple examinations. Counts across different units should not be summed or directly ranked.</div>` : "";

  const rowDefs = [
    ["Scope", "domain", "research_domain"],
    ["Design", "study_type", "study_type"],
    ["Dataset", "dataset", "dataset"],
    ["Sample size", "sample_size", "sample_size"],
    ["Models", "models", "models"],
    ["Main result", "primary_result", "headline"],
    ["Finding", "key_finding", "key_finding"],
    ["Limitations", "limitations", "limitations"],
  ];

  const tableSection = `
    <div class="sec-head"><span class="sec-num">V.</span><span class="sec-title">Side-by-Side Table</span></div>
    <div class="sheet-table-wrap">
      <table class="journal-table">
        <thead>
          <tr>
            <th>Field</th>
            ${activeCards.map((c) => `<th>${esc(c.label)}</th>`).join("")}
            ${data.comparison ? `<th>Comparable?</th>` : ""}
          </tr>
        </thead>
        <tbody>
          ${rowDefs.map(([lbl, prop, cKey]) => `
            <tr>
              <td class="jt-q">${esc(lbl)}</td>
              ${activeCards.map((c) => `<td>${esc(c[prop])}</td>`).join("")}
              ${data.comparison ? `<td>${data.compat_lookup[cKey] ? compatText(data.compat_lookup[cKey]) : "—"}</td>` : ""}
            </tr>`).join("")}
        </tbody>
      </table>
    </div>`;

  const compDecisions = data.comparison
    ? data.comparison.metric_comparisons.map((mc) => `
        <div style="padding:8px 0;border-bottom:1px dotted var(--rule-strong);font-size:0.82rem;">
          <strong>${esc(mc.metric_name)}</strong> <span class="mono-meta">role=${esc(mc.role_scope)}</span> &nbsp; ${tagHtml(mc.comparability)}
          ${mc.delta_note ? `<span class="mono-meta"> — ${esc(mc.delta_note)}</span>` : ""}
          ${(mc.reasons || []).map((r) => `<div style="font-size:0.78rem;color:var(--pencil);margin-top:2px;">${esc(r)}</div>`).join("")}
        </div>`).join("")
    : "";

  const qualityBars = activeCards.map((c) => `
    <div class="ink-bar-row" style="grid-template-columns:110px 1fr 120px;">
      <div class="ink-bar-lbl">${esc(c.alias)}</div>
      <div class="ink-bar-track"><div class="ink-bar-fill" style="width:${Math.round(c.extraction_accuracy * 100)}%;background:#18794E;"></div></div>
      <div class="ink-bar-val">${Math.round(c.extraction_accuracy * 100)}% quote acc</div>
    </div>`).join("");

  const profilesHtml = activeCards.map((c) => {
    const raw = c.raw_profile;
    const fNames = ["title", "year", "research_domain", "study_type", "dataset", "sample_size", "models", "evaluation_metrics", "key_finding", "limitations"];
    return `
      <div style="padding:14px 0;border-bottom:1px solid var(--rule);">
        <div style="display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:8px;">
          <strong style="font-family:var(--serif);font-size:1.02rem;">${esc(c.label)} — ${esc(c.short_title)}</strong>
          <button class="btn-outline" onclick="runExtract('${esc(c.source_file)}')">Re-extract</button>
        </div>
        <div class="mono-meta" style="margin:3px 0 8px;">${esc(c.source_file)} · schema ${esc(c.schema_version)} · ${c.review_flags.length} flag(s)</div>
        ${c.review_flags.length ? `<div class="margin-note red" style="font-size:0.84rem;">${c.review_flags.map(esc).join("<br>")}</div>` : ""}
        ${fNames.map((fn) => {
          const fld = raw[fn] || {};
          const val = fld.value ? esc(fld.value) : `<em>${esc(fld.status || "not_reported")}</em>`;
          const evs = (fld.evidence || []).map((e) => `<div class="mono-meta" style="margin:2px 0 2px 14px;">↳ ${esc(e.chunk_id)} (p. ${e.page}): "${esc(e.quote)}"</div>`).join("");
          return `<div style="margin-bottom:5px;font-size:0.84rem;line-height:1.45;"><strong>${esc(fn.replace("_", " "))}:</strong> ${val} ${tagHtml(fld.evidence_strength || "unverified")}${evs}</div>`;
        }).join("")}
      </div>`;
  }).join("");

  $("#compareContent").innerHTML = `
    ${indexGrid}
    ${h2hSection}
    ${aucSection}
    ${ssSection}
    ${tableSection}
    <div class="sec-head"><span class="sec-num">VI.</span><span class="sec-title">Appendix &amp; Exports</span></div>
    ${data.comparison ? `
      <details class="archive-fold">
        <summary>Comparability rules &amp; downloadable reports</summary>
        ${compDecisions}
        <div class="dl-line">
          <a href="/api/export/comparison.csv">Download summary CSV</a>
          <a href="/api/export/comparison.md">Download markdown report</a>
          <a href="/api/export/comparison.json">Download JSON report</a>
        </div>
      </details>` : ""}
    <details class="archive-fold">
      <summary>Extraction reliability notes</summary>
      <div class="ink-bars">${qualityBars}</div>
    </details>
    <details class="archive-fold">
      <summary>Full evidence-traceable profiles (${activeCards.length})</summary>
      ${profilesHtml}
    </details>`;
}

/* ------------------------------------------------------------------
 * Tab 3: Gaps
 * ------------------------------------------------------------------ */
function renderGapsSheet(data) {
  const gr = data.gap_report;
  if (!gr) {
    $("#gapsContent").innerHTML = `<div class="quiet-empty">Extract at least two paper profiles to generate gap notes.</div>`;
    return;
  }
  $("#gapsContent").innerHTML = `
    <div class="sec-head" style="margin-top:4px;"><span class="sec-num">I.</span><span class="sec-title">Research Gaps &amp; Corpus Notes</span></div>
    <p class="sec-note">${esc(gr.scope_disclaimer)}</p>
    <div class="ledger-row">
      <div class="ledger-item"><span class="ledger-k">Observed</span><span class="ledger-v" style="color:var(--red-ink);">${gr.observed_count}</span><span class="ledger-s">absent in sample</span></div>
      <div class="ledger-item"><span class="ledger-k">Potential</span><span class="ledger-v" style="color:var(--ochre);">${gr.potential_count}</span><span class="ledger-s">worth investigating</span></div>
      <div class="ledger-item"><span class="ledger-k">Hypotheses</span><span class="ledger-v" style="color:var(--blue-ink);">${gr.hypothesis_count}</span><span class="ledger-s">needs literature check</span></div>
      <div class="ledger-item"><span class="ledger-k">Data-quality flags</span><span class="ledger-v" style="color:var(--pencil);">${gr.data_quality_count}</span><span class="ledger-s">not scientific gaps</span></div>
    </div>

    ${gr.findings.map((f) => `
      <details class="archive-fold">
        <summary>[${esc(f.gap_id)}] ${esc(f.title)} &nbsp; ${tagHtml(f.level)} ${tagHtml(f.validation_status)}</summary>
        <div style="font-family:var(--serif);font-size:0.95rem;line-height:1.62;color:var(--ink-soft);">
          <p style="margin:0 0 8px;">${esc(f.description)}</p>
          ${f.suggested_direction ? `<p style="margin:0 0 8px;"><strong>Direction:</strong> ${esc(f.suggested_direction)}</p>` : ""}
          ${(f.evidence || []).map((e) => `<div class="fn-excerpt" style="margin-top:6px;">p.${e.page} · ${esc(e.chunk_id)}\n${esc(e.quote)}</div>`).join("")}
        </div>
      </details>`).join("")}

    ${gr.data_quality_issues?.length ? `
      <div class="sec-head"><span class="sec-num">II.</span><span class="sec-title">Input Data-Quality Notes</span></div>
      ${gr.data_quality_issues.map((dq) => `
        <div class="margin-note red"><strong>[${esc(dq.gap_id)}] ${esc(dq.title)}.</strong> ${esc(dq.description)}</div>`).join("")}` : ""}

    <div class="dl-line">
      <a href="/api/export/gaps.md">Download markdown report</a>
      <a href="/api/export/gaps.json">Download JSON report</a>
    </div>`;
}

/* ------------------------------------------------------------------
 * Tab 4: Evaluation Ledger
 * ------------------------------------------------------------------ */
async function loadEval() {
  const res = await fetch("/api/eval");
  const data = await res.json();
  state.evalData = data;
  if (!data.available) {
    $("#evalContent").innerHTML = `<div class="quiet-empty">No evaluation report found. Run src/eval_framework.py to generate one.</div>`;
    return;
  }
  const rq = data.retrieval_quality || {};
  const eq = data.extraction_quality || {};
  const cq = data.comparison_quality || {};
  const gq = data.gap_quality || {};

  const dimBars = [
    ["Retrieval · MRR", rq.mrr, "#1A56DB"],
    ["Retrieval · Hit@5", rq.hit_at_5, "#1A56DB"],
    ["Retrieval · Recall@5", rq.recall_at_5, "#1A56DB"],
    ["Extraction · Numeric", eq.numeric_extraction_accuracy, "#18794E"],
    ["Extraction · Evidence", eq.evidence_attribution_accuracy, "#18794E"],
    ["Extraction · Unit/Entity", eq.unit_entity_accuracy, "#18794E"],
    ["Comparison · Accuracy", cq.comparability_classification_accuracy, "#B4690E"],
    ["Comparison · Conflicts", cq.conflict_detection_accuracy, "#B4690E"],
    ["Gaps · Traceability", gq.evidence_traceability, "#C83E2B"],
    ["Gaps · Overclaim", gq.overclaim_detection_accuracy, "#C83E2B"],
  ];

  const mini = (v, col) => `
    <div class="mini-bar-wrap">
      <div class="mini-track"><div class="mini-fill" style="width:${Math.round((v || 0) * 100)}%;background:${col};"></div></div>
      <span style="min-width:30px;">${(v || 0).toFixed(2)}</span>
    </div>`;

  $("#evalContent").innerHTML = `
    <div class="sec-head" style="margin-top:4px;"><span class="sec-num">I.</span><span class="sec-title">Evaluation Ledger</span></div>
    <p class="sec-note">Gold benchmark v${esc(data.gold_dataset_version)} (${rq.cases || 0} retrieval cases) · recorded ${esc(data.generated_at)}.</p>
    <div class="ledger-row">
      <div class="ledger-item"><span class="ledger-k">MRR</span><span class="ledger-v">${(rq.mrr || 0).toFixed(3)}</span><span class="ledger-s">hit@5 ${(rq.hit_at_5 || 0).toFixed(3)}</span></div>
      <div class="ledger-item"><span class="ledger-k">Recall@5</span><span class="ledger-v">${(rq.recall_at_5 || 0).toFixed(3)}</span><span class="ledger-s">recall@10 ${(rq.recall_at_10 || 0).toFixed(3)}</span></div>
      <div class="ledger-item"><span class="ledger-k">Norm P@5</span><span class="ledger-v">${(rq.normalized_precision_at_5 || 0).toFixed(3)}</span><span class="ledger-s">raw P@5 ${(rq.precision_at_5 || 0).toFixed(3)}</span></div>
      <div class="ledger-item"><span class="ledger-k">Unit / Entity</span><span class="ledger-v">${(eq.unit_entity_accuracy || 0).toFixed(3)}</span><span class="ledger-s">false comp ${(cq.false_comparability_rate || 0).toFixed(3)}</span></div>
    </div>

    <div class="eval-split">
      <div>
        <div class="prompt-index-label" style="margin-bottom:10px;">Dimension summary</div>
        <div class="ink-bars">
          ${dimBars.map(([lbl, val, col]) => `
            <div class="ink-bar-row" style="grid-template-columns:155px 1fr 44px;gap:10px;">
              <div class="ink-bar-lbl" style="font-size:0.76rem;">${esc(lbl)}</div>
              <div class="ink-bar-track" style="height:12px;"><div class="ink-bar-fill" style="width:${Math.round((val || 0) * 100)}%;background:${col};"></div></div>
              <div class="ink-bar-val" style="font-size:0.74rem;">${(val || 0).toFixed(2)}</div>
            </div>`).join("")}
        </div>
      </div>
      <div>
        <div class="prompt-index-label" style="margin-bottom:4px;">Per-query retrieval</div>
        <div class="eval-q-row head"><div>Case</div><div>R@5</div><div>R@10</div><div>NP@5</div><div>MRR</div></div>
        ${(rq.details || []).map((d) => `
          <div class="eval-q-row">
            <div class="eval-q-name" title="${esc(d.id)}">${esc(d.id.replace("ret_", ""))}</div>
            ${mini(d["recall@5"], "#1A56DB")}
            ${mini(d["recall@10"], "#18794E")}
            ${mini(d.norm_precision_at_5 ?? d["norm_precision@5"], "#B4690E")}
            ${mini(d.mrr, "#C83E2B")}
          </div>`).join("")}
      </div>
    </div>`;
}

/* ------------------------------------------------------------------
 * Tab 5: Corpus
 * ------------------------------------------------------------------ */
let searchDebounce = null;
$("#expPaper").addEventListener("change", loadChunks);
$("#expType").addEventListener("change", loadChunks);
$("#expSearch").addEventListener("input", () => {
  clearTimeout(searchDebounce);
  searchDebounce = setTimeout(loadChunks, 220);
});

async function loadChunks() {
  const params = new URLSearchParams({
    paper: $("#expPaper").value || "All papers",
    type: $("#expType").value || "All",
    q: $("#expSearch").value || "",
    limit: "100",
  });
  const res = await fetch(`/api/chunks?${params}`);
  const data = await res.json();

  const maxC = Math.max(1, ...data.composition.map((c) => c.text_chunks + c.table_chunks));
  const maxH = Math.max(1, ...data.histogram.map((h) => h.count));

  $("#explorerCharts").innerHTML = `
    <div>
      <div class="prompt-index-label" style="margin-bottom:10px;">Composition by paper (blue = prose · red = table rows)</div>
      <div class="ink-bars">
        ${data.composition.map((c) => `
          <div class="ink-bar-row" style="grid-template-columns:68px 1fr 80px;gap:10px;" data-tip="${esc(`${c.source_file}<br>Prose: ${c.text_chunks} · Table rows: ${c.table_chunks}`)}">
            <div class="ink-bar-lbl mono-num" style="font-size:0.75rem;">${esc(c.alias)}</div>
            <div class="stack-track">
              <div class="stack-a" style="width:${((c.text_chunks / maxC) * 100).toFixed(1)}%"></div>
              <div class="stack-b" style="width:${((c.table_chunks / maxC) * 100).toFixed(1)}%"></div>
            </div>
            <div class="ink-bar-val" style="font-size:0.74rem;">${c.text_chunks + c.table_chunks} total</div>
          </div>`).join("")}
      </div>
    </div>
    <div>
      <div class="prompt-index-label" style="margin-bottom:6px;">Passage length (characters)</div>
      <div class="hist-grid">
        ${data.histogram.map((h) => `
          <div class="hist-col" data-tip="${esc(`${h.range} chars: ${h.count} passages`)}">
            <div class="hist-bar" style="height:${Math.max(2, (h.count / maxH) * 100)}%"></div>
            <div class="hist-lbl">${esc(h.range.split("-")[0])}</div>
          </div>`).join("")}
      </div>
    </div>`;

  $("#expCount").textContent = `${data.chunks.length} of ${data.matched} matching (${data.total} indexed)`;
  $("#explorerTable").innerHTML = `
    <div class="sheet-table-wrap">
      <table class="journal-table">
        <thead><tr><th>Paper</th><th>Page</th><th>Kind</th><th>Chars</th><th>Passage</th></tr></thead>
        <tbody>
          ${data.chunks.map((c) => `
            <tr>
              <td class="mono-num">${esc(c.alias)}</td>
              <td class="mono-num">${esc(c.page)}</td>
              <td>${c.type === "table_row" ? tagHtml("red", "table") : tagHtml("pencil", "prose")}</td>
              <td class="mono-num">${c.chars}</td>
              <td>
                <details>
                  <summary style="cursor:pointer;font-family:var(--serif);color:var(--ink);">${esc(c.content.slice(0, 128).replace(/\n/g, " "))}…</summary>
                  <div class="fn-excerpt" style="margin-top:6px;">${esc(c.content)}</div>
                </details>
              </td>
            </tr>`).join("")}
        </tbody>
      </table>
    </div>`;
}

pollStatus();
