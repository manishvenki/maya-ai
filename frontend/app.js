(function () {
  "use strict";

  const API_BASE = String(window.MAYA_API_BASE_URL || "").replace(/\/+$/, "");
  const apiUrl = (path) => `${API_BASE}${path}`;

  const state = {
    documents: [],
    selectedDocIds: new Set(),
    messages: [],
    isSending: false,
    activeSummaryDocId: null,
    activeSummaryText: "",
  };

  const els = {
    providerDot: document.getElementById("provider-dot"),
    providerLabel: document.getElementById("provider-label"),
    mobileDocsToggle: document.getElementById("mobile-docs-toggle"),
    sidebar: document.getElementById("documents-sidebar"),
    settingsBtn: document.getElementById("settings-btn"),

    dropzone: document.getElementById("dropzone"),
    fileInput: document.getElementById("file-input"),
    browseBtn: document.getElementById("browse-btn"),
    uploadProgressWrap: document.getElementById("upload-progress-wrap"),
    uploadStatusText: document.getElementById("upload-status-text"),
    uploadPercent: document.getElementById("upload-percent"),
    uploadProgressBar: document.getElementById("upload-progress-bar"),
    uploadFeedback: document.getElementById("upload-feedback"),

    docCountPill: document.getElementById("doc-count-pill"),
    clearSelectionBtn: document.getElementById("clear-selection-btn"),
    documentList: document.getElementById("document-list"),

    scopePill: document.getElementById("scope-pill"),
    clearChatBtn: document.getElementById("clear-chat-btn"),
    chatMessages: document.getElementById("chat-messages"),
    chatErrorBanner: document.getElementById("chat-error-banner"),
    chatForm: document.getElementById("chat-form"),
    questionInput: document.getElementById("question-input"),
    sendBtn: document.getElementById("send-btn"),

    summaryModal: document.getElementById("summary-modal"),
    summaryModalTitle: document.getElementById("summary-modal-title"),
    summaryModalMeta: document.getElementById("summary-modal-meta"),
    summaryModalBody: document.getElementById("summary-modal-body"),
    closeSummaryBtn: document.getElementById("close-summary-btn"),
    copySummaryBtn: document.getElementById("copy-summary-btn"),
    regenerateSummaryBtn: document.getElementById("regenerate-summary-btn"),
    askAboutDocBtn: document.getElementById("ask-about-doc-btn"),

    settingsModal: document.getElementById("settings-modal"),
    closeSettingsBtn: document.getElementById("close-settings-btn"),
    settingProvider: document.getElementById("setting-provider"),
    settingStatus: document.getElementById("setting-status"),
    settingFiletypes: document.getElementById("setting-filetypes"),
    settingMaxsize: document.getElementById("setting-maxsize"),
    settingProfile: document.getElementById("setting-profile"),
    settingsProfileActions: document.getElementById("settings-profile-actions"),
    syncProfileBtn: document.getElementById("sync-profile-btn"),
    settingsFeedback: document.getElementById("settings-feedback"),
  };

  /* ---------------- Safe Markdown Renderer ---------------- */

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function renderInlineMarkdown(text) {
    let html = escapeHtml(text);
    html = html.replace(/`([^`]+)`/g, "<code>$1</code>");
    html = html.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    html = html.replace(/\*([^*]+)\*/g, "<em>$1</em>");
    return html;
  }

  function renderMarkdown(rawText) {
    if (!rawText) {
      return "";
    }
    const text = String(rawText).replace(/\r\n?/g, "\n");
    const segments = text.split(/```(\w*)\n?([\s\S]*?)```/g);
    const out = [];

    for (let i = 0; i < segments.length; i += 3) {
      const prose = segments[i] || "";
      out.push(renderProseBlocks(prose));
      if (i + 2 < segments.length) {
        const codeContent = segments[i + 2] || "";
        out.push(`<pre><code>${escapeHtml(codeContent.replace(/\n$/, ""))}</code></pre>`);
      }
    }
    return out.join("");
  }

  function renderProseBlocks(prose) {
    const lines = prose.split("\n");
    const html = [];
    let inUl = false;
    let inOl = false;

    const closeLists = () => {
      if (inUl) {
        html.push("</ul>");
        inUl = false;
      }
      if (inOl) {
        html.push("</ol>");
        inOl = false;
      }
    };

    for (const rawLine of lines) {
      const line = rawLine.trim();
      if (!line) {
        closeLists();
        continue;
      }

      const headingMatch = line.match(/^(#{1,4})\s+(.+)$/);
      if (headingMatch) {
        closeLists();
        const level = Math.min(4, Math.max(2, headingMatch[1].length));
        html.push(`<h${level}>${renderInlineMarkdown(headingMatch[2])}</h${level}>`);
        continue;
      }

      const ulMatch = line.match(/^[-*•]\s+(.+)$/);
      if (ulMatch) {
        if (inOl) {
          html.push("</ol>");
          inOl = false;
        }
        if (!inUl) {
          html.push("<ul>");
          inUl = true;
        }
        html.push(`<li>${renderInlineMarkdown(ulMatch[1])}</li>`);
        continue;
      }

      const olMatch = line.match(/^\d+\.\s+(.+)$/);
      if (olMatch) {
        if (inUl) {
          html.push("</ul>");
          inUl = false;
        }
        if (!inOl) {
          html.push("<ol>");
          inOl = true;
        }
        html.push(`<li>${renderInlineMarkdown(olMatch[1])}</li>`);
        continue;
      }

      closeLists();
      html.push(`<p>${renderInlineMarkdown(line)}</p>`);
    }

    closeLists();
    return html.join("");
  }

  /* ---------------- Utilities ---------------- */

  function formatBytes(bytes) {
    if (!bytes || bytes < 1024) return `${bytes || 0} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  }

  function formatDate(iso) {
    if (!iso) return "";
    try {
      return new Date(iso).toLocaleDateString(undefined, {
        month: "short",
        day: "numeric",
        year: "numeric",
      });
    } catch {
      return "";
    }
  }

  async function apiJson(url, options = {}) {
    const res = await fetch(apiUrl(url), options);
    let data = null;
    try {
      data = await res.json();
    } catch {
      data = null;
    }
    if (!res.ok) {
      throw new Error((data && (data.detail || data.message)) || `Request failed (${res.status})`);
    }
    return data;
  }

  function showUploadFeedback(message, type = "") {
    els.uploadFeedback.textContent = message;
    els.uploadFeedback.className = `feedback-msg${type ? ` ${type}` : ""}`;
    els.uploadFeedback.hidden = !message;
  }

  function showChatError(message) {
    els.chatErrorBanner.textContent = message;
    els.chatErrorBanner.hidden = !message;
  }

  async function copyToClipboard(text, buttonEl, defaultLabel) {
    try {
      await navigator.clipboard.writeText(text);
      buttonEl.textContent = "Copied!";
      window.setTimeout(() => {
        buttonEl.textContent = defaultLabel;
      }, 1500);
    } catch {
      buttonEl.textContent = "Copy failed";
      window.setTimeout(() => {
        buttonEl.textContent = defaultLabel;
      }, 1500);
    }
  }

  /* ---------------- Settings & Provider Status ---------------- */

  async function loadSettings() {
    try {
      const data = await apiJson("/api/settings");
      els.providerLabel.textContent = data.provider || "Google Gemini";
      els.providerDot.classList.toggle("ready", Boolean(data.provider_ready));
      els.providerDot.classList.toggle("error", !data.provider_ready);

      els.settingProvider.textContent = data.provider || "Google Gemini";
      els.settingStatus.textContent = data.provider_ready
        ? "Connected & Ready"
        : "API Key Required in .env";
      els.settingFiletypes.textContent = (data.supported_file_types || ["PDF", "DOCX", "TXT"]).join(", ");
      els.settingMaxsize.textContent = `${data.max_upload_size_mb || 15} MB`;

      const pk = data.personal_knowledge || {};
      els.settingProfile.textContent = pk.enabled
        ? pk.loaded
          ? "Active"
          : "Enabled (not synced)"
        : "Disabled";
      els.settingsProfileActions.hidden = !pk.enabled;
    } catch {
      els.providerDot.classList.add("error");
      els.settingStatus.textContent = "Unavailable";
    }
  }

  /* ---------------- Document Library ---------------- */

  function updateScopeDisplay() {
    const count = state.selectedDocIds.size;
    els.clearSelectionBtn.hidden = count === 0;

    if (count === 0) {
      els.scopePill.textContent =
        state.documents.length > 0
          ? `All documents (${state.documents.length})`
          : "General chat & uploaded documents";
      return;
    }

    if (count === 1) {
      const [id] = Array.from(state.selectedDocIds);
      const doc = state.documents.find((d) => d.id === id);
      els.scopePill.textContent = doc ? `Focused: ${doc.file_name}` : "1 selected document";
      return;
    }

    els.scopePill.textContent = `Focused: ${count} selected documents`;
  }

  function renderDocuments() {
    // Drop any selected IDs that no longer exist.
    const validIds = new Set(state.documents.map((d) => d.id));
    for (const id of Array.from(state.selectedDocIds)) {
      if (!validIds.has(id)) {
        state.selectedDocIds.delete(id);
      }
    }

    els.docCountPill.textContent = String(state.documents.length);
    updateScopeDisplay();
    els.documentList.innerHTML = "";

    if (state.documents.length === 0) {
      els.documentList.innerHTML = `
        <div class="empty-library">
          <p>No documents uploaded yet.</p>
          <span>Upload a PDF, DOCX, or TXT file above to ask questions or generate summaries.</span>
        </div>`;
      return;
    }

    for (const doc of state.documents) {
      const isSelected = state.selectedDocIds.has(doc.id);
      const card = document.createElement("article");
      card.className = `doc-card${isSelected ? " selected" : ""}`;

      const top = document.createElement("div");
      top.className = "doc-card-top";

      const checkbox = document.createElement("input");
      checkbox.type = "checkbox";
      checkbox.className = "doc-checkbox";
      checkbox.checked = isSelected;
      checkbox.ariaLabel = `Select ${doc.file_name}`;
      checkbox.addEventListener("change", () => {
        if (checkbox.checked) {
          state.selectedDocIds.add(doc.id);
        } else {
          state.selectedDocIds.delete(doc.id);
        }
        card.classList.toggle("selected", checkbox.checked);
        updateScopeDisplay();
      });

      const info = document.createElement("div");
      info.className = "doc-info";

      const name = document.createElement("p");
      name.className = "doc-name";
      name.textContent = doc.file_name;

      const meta = document.createElement("div");
      meta.className = "doc-meta";

      const typeBadge = document.createElement("span");
      typeBadge.className = "type-badge";
      typeBadge.textContent = doc.file_type || "TXT";
      meta.appendChild(typeBadge);

      const sizeSpan = document.createElement("span");
      sizeSpan.textContent = formatBytes(doc.file_size);
      meta.appendChild(sizeSpan);

      if (doc.uploaded_at) {
        const dateSpan = document.createElement("span");
        dateSpan.textContent = formatDate(doc.uploaded_at);
        meta.appendChild(dateSpan);
      }

      const statusPill = document.createElement("span");
      statusPill.className = "status-pill";
      statusPill.textContent = doc.status === "ready" ? "Ready" : doc.status;
      meta.appendChild(statusPill);

      if (doc.has_summary) {
        const sumPill = document.createElement("span");
        sumPill.className = "summary-pill";
        sumPill.textContent = "Summary ready";
        meta.appendChild(sumPill);
      }

      info.appendChild(name);
      info.appendChild(meta);
      top.appendChild(checkbox);
      top.appendChild(info);

      const actions = document.createElement("div");
      actions.className = "doc-actions";

      const sumBtn = document.createElement("button");
      sumBtn.type = "button";
      sumBtn.className = "doc-btn";
      sumBtn.textContent = doc.has_summary ? "View Summary" : "Summarize";
      sumBtn.addEventListener("click", () => openSummaryForDocument(doc, false));

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "doc-btn danger";
      delBtn.textContent = "Delete";
      delBtn.addEventListener("click", () => deleteDocument(doc, delBtn));

      actions.appendChild(sumBtn);
      actions.appendChild(delBtn);

      card.appendChild(top);
      card.appendChild(actions);
      els.documentList.appendChild(card);
    }
  }

  async function loadDocuments() {
    try {
      const data = await apiJson("/api/documents");
      state.documents = data.documents || [];
      renderDocuments();
    } catch (err) {
      showUploadFeedback(err.message, "error");
    }
  }

  async function deleteDocument(doc, btnEl) {
    btnEl.disabled = true;
    btnEl.textContent = "Deleting...";
    try {
      await apiJson(`/api/documents/${encodeURIComponent(doc.id)}`, {
        method: "DELETE",
      });
      state.selectedDocIds.delete(doc.id);
      showUploadFeedback(`Removed "${doc.file_name}".`, "success");
      await loadDocuments();
    } catch (err) {
      showUploadFeedback(err.message, "error");
      btnEl.disabled = false;
      btnEl.textContent = "Delete";
    }
  }

  /* ---------------- Document Upload with Progress ---------------- */

  function uploadFiles(fileList) {
    const files = Array.from(fileList || []);
    if (files.length === 0) return;

    const formData = new FormData();
    for (const file of files) {
      formData.append("files", file);
    }

    showUploadFeedback("");
    els.uploadProgressWrap.hidden = false;
    els.uploadStatusText.textContent =
      files.length === 1 ? `Uploading ${files[0].name}...` : `Uploading ${files.length} documents...`;
    els.uploadPercent.textContent = "0%";
    els.uploadProgressBar.style.width = "0%";
    els.browseBtn.disabled = true;

    const xhr = new XMLHttpRequest();
    xhr.open("POST", apiUrl("/api/documents/upload"), true);

    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable) {
        const pct = Math.min(90, Math.round((event.loaded / event.total) * 90));
        els.uploadPercent.textContent = `${pct}%`;
        els.uploadProgressBar.style.width = `${pct}%`;
        if (pct >= 85) {
          els.uploadStatusText.textContent = "Extracting text & indexing...";
        }
      }
    };

    xhr.onload = async () => {
      els.browseBtn.disabled = false;
      els.fileInput.value = "";
      let data = null;
      try {
        data = JSON.parse(xhr.responseText);
      } catch {
        data = null;
      }

      if (xhr.status >= 200 && xhr.status < 300 && data) {
        els.uploadPercent.textContent = "100%";
        els.uploadProgressBar.style.width = "100%";
        els.uploadStatusText.textContent = "Ready";

        const uploaded = data.uploaded || [];
        const errors = data.errors || [];
        const newCount = uploaded.filter((u) => !u.duplicate).length;
        const dupCount = uploaded.filter((u) => u.duplicate).length;

        const messages = [];
        if (newCount > 0) {
          messages.push(`Added ${newCount} ${newCount === 1 ? "document" : "documents"}.`);
        }
        if (dupCount > 0) {
          messages.push(`${dupCount} already in library.`);
        }
        if (errors.length > 0) {
          messages.push(errors.map((e) => e.error).join(" "));
        }
        showUploadFeedback(messages.join(" "), errors.length > 0 && newCount === 0 ? "error" : "success");

        state.documents = data.documents || [];
        renderDocuments();
      } else {
        const detail = (data && (data.detail || data.message)) || `Upload failed (${xhr.status})`;
        showUploadFeedback(detail, "error");
      }

      window.setTimeout(() => {
        els.uploadProgressWrap.hidden = true;
      }, 900);
    };

    xhr.onerror = () => {
      els.browseBtn.disabled = false;
      els.fileInput.value = "";
      els.uploadProgressWrap.hidden = true;
      showUploadFeedback("Network error while uploading. Please try again.", "error");
    };

    xhr.send(formData);
  }

  /* ---------------- Document Summary Modal ---------------- */

  async function openSummaryForDocument(doc, regenerate = false) {
    state.activeSummaryDocId = doc.id;
    state.activeSummaryText = "";
    els.summaryModalTitle.textContent = doc.file_name;
    els.summaryModalMeta.textContent = regenerate
      ? "Regenerating structured summary..."
      : doc.has_summary
        ? "Loading saved summary..."
        : "Reading document and generating structured summary...";
    els.summaryModalBody.innerHTML = `<p class="typing-status">Maya is preparing your structured summary...</p>`;
    els.copySummaryBtn.disabled = true;
    els.regenerateSummaryBtn.disabled = true;
    els.summaryModal.hidden = false;

    try {
      const data = await apiJson(`/api/documents/${encodeURIComponent(doc.id)}/summarize`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ regenerate }),
      });

      state.activeSummaryText = data.summary || "";
      els.summaryModalBody.innerHTML = renderMarkdown(state.activeSummaryText);
      const stamp = data.summary_generated_at ? formatDate(data.summary_generated_at) : "";
      const cacheNote = data.cached ? "Saved summary" : "Generated just now";
      els.summaryModalMeta.textContent = stamp ? `${cacheNote} · ${stamp}` : cacheNote;
      els.copySummaryBtn.disabled = false;
      els.regenerateSummaryBtn.disabled = false;
      await loadDocuments();
    } catch (err) {
      els.summaryModalMeta.textContent = "Unable to generate summary";
      els.summaryModalBody.innerHTML = `<p style="color: var(--danger);">${escapeHtml(err.message)}</p>`;
      els.regenerateSummaryBtn.disabled = false;
    }
  }

  /* ---------------- Chat Conversation & Streaming ---------------- */

  function renderWelcomeState() {
    els.chatMessages.innerHTML = `
      <div class="welcome-state">
        <div class="welcome-badge">M</div>
        <h2>Hi, I'm Maya</h2>
        <p>Upload a PDF, DOCX, or TXT document to generate structured summaries or ask questions grounded directly in your files.</p>
        <div class="starter-grid">
          <button type="button" class="starter-chip" data-prompt="Hello Maya!">Say hello to Maya</button>
          <button type="button" class="starter-chip" data-prompt="What are the main points in my documents?">Key points in my documents</button>
          <button type="button" class="starter-chip" data-prompt="Find important dates or deadlines in my files.">Find dates &amp; deadlines</button>
        </div>
      </div>`;

    for (const chip of els.chatMessages.querySelectorAll(".starter-chip")) {
      chip.addEventListener("click", () => {
        els.questionInput.value = chip.dataset.prompt || "";
        autoResizeTextarea();
        sendMessage();
      });
    }
  }

  function appendUserBubble(text) {
    const welcome = els.chatMessages.querySelector(".welcome-state");
    if (welcome) welcome.remove();

    const row = document.createElement("div");
    row.className = "message-row user";

    const bubble = document.createElement("div");
    bubble.className = "message-bubble";
    bubble.textContent = text;

    row.appendChild(bubble);
    els.chatMessages.appendChild(row);
    scrollChatToBottom();
  }

  function createAssistantBubble() {
    const row = document.createElement("div");
    row.className = "message-row assistant";

    const bubble = document.createElement("div");
    bubble.className = "message-bubble";

    const head = document.createElement("div");
    head.className = "assistant-head";

    const identity = document.createElement("div");
    identity.className = "assistant-identity";

    const mark = document.createElement("span");
    mark.className = "maya-mini-mark";
    mark.textContent = "M";

    const name = document.createElement("span");
    name.className = "assistant-name";
    name.textContent = "Maya";

    const modeTag = document.createElement("span");
    modeTag.className = "mode-tag";
    modeTag.textContent = "Thinking...";

    identity.appendChild(mark);
    identity.appendChild(name);
    identity.appendChild(modeTag);

    const copyBtn = document.createElement("button");
    copyBtn.type = "button";
    copyBtn.className = "copy-btn";
    copyBtn.textContent = "Copy";
    copyBtn.hidden = true;

    head.appendChild(identity);
    head.appendChild(copyBtn);

    const body = document.createElement("div");
    body.className = "markdown-body";
    body.innerHTML = `<span class="typing-status">Maya is thinking...</span>`;

    const sourcesWrap = document.createElement("div");
    sourcesWrap.className = "sources-wrap";
    sourcesWrap.hidden = true;

    bubble.appendChild(head);
    bubble.appendChild(body);
    bubble.appendChild(sourcesWrap);
    row.appendChild(bubble);
    els.chatMessages.appendChild(row);
    scrollChatToBottom();

    return { row, modeTag, copyBtn, body, sourcesWrap };
  }

  function renderSources(sourcesWrap, sources) {
    if (!sources || sources.length === 0) {
      sourcesWrap.hidden = true;
      sourcesWrap.innerHTML = "";
      return;
    }

    const seen = new Set();
    const unique = [];
    for (const src of sources) {
      const loc = src.page_number
        ? `Page ${src.page_number}`
        : src.section && src.section !== "Document"
          ? src.section
          : "";
      const label = loc ? `${src.file_name} · ${loc}` : src.file_name;
      if (!seen.has(label)) {
        seen.add(label);
        unique.push(label);
      }
    }

    sourcesWrap.innerHTML = "";
    const lbl = document.createElement("span");
    lbl.className = "sources-label";
    lbl.textContent = "Sources";

    const chips = document.createElement("div");
    chips.className = "sources-chips";
    for (const label of unique) {
      const chip = document.createElement("span");
      chip.className = "source-chip";
      chip.textContent = label;
      chips.appendChild(chip);
    }

    sourcesWrap.appendChild(lbl);
    sourcesWrap.appendChild(chips);
    sourcesWrap.hidden = false;
  }

  function scrollChatToBottom() {
    els.chatMessages.scrollTop = els.chatMessages.scrollHeight;
  }

  function parseSseBlock(block) {
    let eventName = "message";
    const dataLines = [];
    for (const line of block.split(/\r?\n/)) {
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trim());
      }
    }
    if (dataLines.length === 0) return null;
    return { eventName, data: JSON.parse(dataLines.join("\n")) };
  }

  async function sendMessage() {
    if (state.isSending) return;
    const question = els.questionInput.value.trim();
    showChatError("");
    if (!question) return;

    state.isSending = true;
    els.sendBtn.disabled = true;
    els.questionInput.value = "";
    autoResizeTextarea();

    const historySnapshot = state.messages.slice(-6).map((m) => ({
      role: m.role,
      content: m.content,
    }));

    appendUserBubble(question);
    state.messages.push({ role: "user", content: question });
    const ui = createAssistantBubble();

    try {
      const response = await fetch(apiUrl("/api/chat/stream"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question,
          document_ids: Array.from(state.selectedDocIds),
          history: historySnapshot,
        }),
      });

      if (!response.ok || !response.body) {
        let detail = `Unable to reach Maya (${response.status})`;
        try {
          const errData = await response.json();
          detail = errData.detail || detail;
        } catch {
          // ignore
        }
        throw new Error(detail);
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";
      let accumulated = "";
      let finalSources = [];
      let streamError = null;

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const blocks = buffer.split("\n\n");
        buffer = blocks.pop() || "";

        for (const block of blocks) {
          if (!block.trim()) continue;
          const parsed = parseSseBlock(block);
          if (!parsed) continue;
          const { eventName, data } = parsed;

          if (eventName === "meta") {
            const isRag = data.route === "document_rag";
            ui.modeTag.textContent = isRag ? "Document Q&A" : "Chat";
            ui.modeTag.classList.toggle("rag", isRag);
            if (isRag && data.sources) {
              finalSources = data.sources;
              renderSources(ui.sourcesWrap, finalSources);
            }
          } else if (eventName === "delta") {
            accumulated += data.text || "";
            ui.body.innerHTML = renderMarkdown(accumulated);
            scrollChatToBottom();
          } else if (eventName === "done") {
            const finalAnswer = data.answer || accumulated || "I didn't receive a reply. Please try again.";
            accumulated = finalAnswer;
            ui.body.innerHTML = renderMarkdown(finalAnswer);
            const isRag = data.route === "document_rag";
            ui.modeTag.textContent = isRag ? "Document Q&A" : "Chat";
            ui.modeTag.classList.toggle("rag", isRag);
            if (isRag && data.sources) {
              finalSources = data.sources;
              renderSources(ui.sourcesWrap, finalSources);
            }
          } else if (eventName === "error") {
            streamError = new Error(data.detail || "Maya encountered an error.");
            break;
          }
        }
        if (streamError) throw streamError;
      }

      state.messages.push({ role: "assistant", content: accumulated });
      ui.copyBtn.hidden = false;
      ui.copyBtn.addEventListener("click", () => copyToClipboard(accumulated, ui.copyBtn, "Copy"));
      scrollChatToBottom();
    } catch (err) {
      ui.modeTag.textContent = "Error";
      ui.body.innerHTML = `<p style="color: var(--danger);">${escapeHtml(err.message)}</p>`;
      showChatError(err.message);
    } finally {
      state.isSending = false;
      els.sendBtn.disabled = false;
      els.questionInput.focus();
    }
  }

  function clearConversation() {
    state.messages = [];
    showChatError("");
    renderWelcomeState();
  }

  function autoResizeTextarea() {
    els.questionInput.style.height = "auto";
    els.questionInput.style.height = `${Math.min(els.questionInput.scrollHeight, 160)}px`;
  }

  /* ---------------- Event Listeners ---------------- */

  els.browseBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    els.fileInput.click();
  });

  els.dropzone.addEventListener("click", () => els.fileInput.click());
  els.dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      els.fileInput.click();
    }
  });

  els.fileInput.addEventListener("change", () => {
    if (els.fileInput.files && els.fileInput.files.length > 0) {
      uploadFiles(els.fileInput.files);
    }
  });

  els.dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    els.dropzone.classList.add("drag-over");
  });

  els.dropzone.addEventListener("dragleave", () => {
    els.dropzone.classList.remove("drag-over");
  });

  els.dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    els.dropzone.classList.remove("drag-over");
    if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      uploadFiles(e.dataTransfer.files);
    }
  });

  els.clearSelectionBtn.addEventListener("click", () => {
    state.selectedDocIds.clear();
    renderDocuments();
  });

  els.clearChatBtn.addEventListener("click", clearConversation);

  els.chatForm.addEventListener("submit", (e) => {
    e.preventDefault();
    sendMessage();
  });

  els.questionInput.addEventListener("input", autoResizeTextarea);
  els.questionInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  });

  els.mobileDocsToggle.addEventListener("click", () => {
    els.sidebar.classList.toggle("collapsed");
  });

  // Summary Modal
  els.closeSummaryBtn.addEventListener("click", () => {
    els.summaryModal.hidden = true;
  });
  els.summaryModal.addEventListener("click", (e) => {
    if (e.target === els.summaryModal) els.summaryModal.hidden = true;
  });
  els.copySummaryBtn.addEventListener("click", () => {
    if (state.activeSummaryText) {
      copyToClipboard(state.activeSummaryText, els.copySummaryBtn, "Copy Summary");
    }
  });
  els.regenerateSummaryBtn.addEventListener("click", () => {
    const doc = state.documents.find((d) => d.id === state.activeSummaryDocId);
    if (doc) openSummaryForDocument(doc, true);
  });
  els.askAboutDocBtn.addEventListener("click", () => {
    if (state.activeSummaryDocId) {
      state.selectedDocIds.clear();
      state.selectedDocIds.add(state.activeSummaryDocId);
      renderDocuments();
    }
    els.summaryModal.hidden = true;
    els.questionInput.focus();
  });

  // Settings Modal
  els.settingsBtn.addEventListener("click", () => {
    els.settingsFeedback.textContent = "";
    els.settingsModal.hidden = false;
    loadSettings();
  });
  els.closeSettingsBtn.addEventListener("click", () => {
    els.settingsModal.hidden = true;
  });
  els.settingsModal.addEventListener("click", (e) => {
    if (e.target === els.settingsModal) els.settingsModal.hidden = true;
  });
  els.syncProfileBtn.addEventListener("click", async () => {
    els.syncProfileBtn.disabled = true;
    els.settingsFeedback.textContent = "Refreshing...";
    try {
      await apiJson("/api/documents/sync-profile", { method: "POST" });
      els.settingsFeedback.textContent = "Personal knowledge updated.";
      await Promise.all([loadDocuments(), loadSettings()]);
    } catch (err) {
      els.settingsFeedback.textContent = err.message;
    } finally {
      els.syncProfileBtn.disabled = false;
    }
  });

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      els.summaryModal.hidden = true;
      els.settingsModal.hidden = true;
    }
  });

  /* ---------------- Init ---------------- */

  async function init() {
    renderWelcomeState();
    await Promise.all([loadSettings(), loadDocuments()]);
  }

  init();
})();
