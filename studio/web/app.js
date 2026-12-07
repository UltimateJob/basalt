(() => {
  "use strict";

  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));
  const SESSIONS_KEY = "basalt.sessions.v1";
  const SETTINGS_KEY = "basalt.settings.v1";
  const MODEL_KEY = "basalt.model.v1";

  const DEFAULTS = {
    agent: false,
    thinking: false,
    temperature: 0.7,
    maxTokens: 1200,
    system: "",
  };

  const state = {
    models: [],
    defaultModel: null,
    activeModel: localStorage.getItem(MODEL_KEY) || null,
    runtime: null,
    sessions: [],
    activeId: null,
    settings: { ...DEFAULTS },
    streaming: false,
    controller: null,
    firstTokenAt: null,
    startedAt: 0,
    renderQueued: false,
  };

  const uid = () => (crypto.randomUUID ? crypto.randomUUID() : Math.random().toString(36).slice(2) + Date.now().toString(36));
  const escapeHtml = (value) => String(value ?? "")
    .replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;").replaceAll("'", "&#39;");
  const nowTime = () => new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });

  function loadStored() {
    try {
      const saved = JSON.parse(localStorage.getItem(SETTINGS_KEY) || "{}");
      state.settings = { ...DEFAULTS, ...saved };
    } catch { state.settings = { ...DEFAULTS }; }
    try {
      const sessions = JSON.parse(localStorage.getItem(SESSIONS_KEY) || "[]");
      if (Array.isArray(sessions)) state.sessions = sessions;
    } catch { state.sessions = []; }
    if (!state.sessions.length) createSession(false);
    state.activeId = state.sessions[0]?.id || null;
  }

  function saveSettings() {
    localStorage.setItem(SETTINGS_KEY, JSON.stringify(state.settings));
  }

  function saveSessions() {
    state.sessions = state.sessions.slice(0, 40);
    try { localStorage.setItem(SESSIONS_KEY, JSON.stringify(state.sessions)); } catch {}
  }

  function activeSession() {
    return state.sessions.find((session) => session.id === state.activeId) || null;
  }

  function createSession(render = true) {
    const session = {
      id: uid(),
      title: "New session",
      model: state.activeModel,
      createdAt: Date.now(),
      updatedAt: Date.now(),
      messages: [],
    };
    state.sessions.unshift(session);
    state.activeId = session.id;
    saveSessions();
    if (render) {
      renderSessions();
      renderMessages();
      renderHeader();
    }
    return session;
  }

  function deleteSession(id) {
    state.sessions = state.sessions.filter((session) => session.id !== id);
    if (state.activeId === id) state.activeId = state.sessions[0]?.id || null;
    if (!state.sessions.length) createSession(false);
    saveSessions();
    renderSessions();
    renderMessages();
    renderHeader();
  }

  function selectSession(id) {
    if (state.streaming) return;
    state.activeId = id;
    renderSessions();
    renderMessages();
    renderHeader();
  }

  function touchSession(session, titleFrom = "") {
    session.updatedAt = Date.now();
    if (titleFrom && (!session.title || session.title === "New session")) {
      session.title = titleFrom.replace(/\s+/g, " ").trim().slice(0, 42) || "New session";
    }
    state.sessions = [session, ...state.sessions.filter((item) => item.id !== session.id)];
    saveSessions();
    renderSessions();
    renderHeader();
  }

  function renderHeader() {
    const session = activeSession();
    $("#chat-title").textContent = session?.title || "New session";
    $("#session-count").textContent = String(state.sessions.length);
  }

  function renderSessions() {
    const list = $("#session-list");
    list.innerHTML = state.sessions.map((session) => `
      <button class="session-item ${session.id === state.activeId ? "active" : ""}" data-session="${escapeHtml(session.id)}" type="button">
        <span class="session-title">${escapeHtml(session.title || "New session")}</span>
        <span class="session-x" data-delete="${escapeHtml(session.id)}" title="Delete">×</span>
      </button>`).join("");
    $$("[data-session]", list).forEach((button) => {
      button.addEventListener("click", (event) => {
        if (event.target.matches("[data-delete]")) return;
        selectSession(button.dataset.session);
      });
    });
    $$("[data-delete]", list).forEach((button) => {
      button.addEventListener("click", (event) => {
        event.stopPropagation();
        deleteSession(button.dataset.delete);
      });
    });
  }

  function renderModels() {
    const box = $("#model-list");
    box.innerHTML = state.models.map((model) => `
      <button class="model-card ${model.id === state.activeModel ? "active" : ""}" data-model="${escapeHtml(model.id)}" type="button">
        <div class="model-top">
          <span class="model-name">${escapeHtml(model.short || model.label)}</span>
          <span class="model-size">${Number(model.size_gb || 0).toFixed(1)} GB</span>
        </div>
        <div class="model-note">${escapeHtml(model.note || "")}</div>
        <div class="model-badge">${escapeHtml((model.backend || "").toUpperCase())}${model.exists === false ? " · MISSING" : ""}</div>
      </button>`).join("");
    $$("[data-model]", box).forEach((button) => {
      button.addEventListener("click", () => selectModel(button.dataset.model));
    });
  }

  async function selectModel(id) {
    const model = state.models.find((item) => item.id === id);
    if (!model) return;
    if (model.exists === false) {
      toast(`Model files are missing: ${model.path}`);
      return;
    }
    state.activeModel = id;
    localStorage.setItem(MODEL_KEY, id);
    renderModels();
    renderPill();
    toast(`Loading ${model.short}…`);
    try {
      await fetch(`/api/models/${encodeURIComponent(id)}/load`, { method: "POST" });
      await pollStatus();
    } catch {
      toast("Could not ask the runtime to load the model.");
    }
  }

  function currentModel() {
    return state.models.find((item) => item.id === state.activeModel) || state.models[0] || null;
  }

  function renderPill() {
    const model = currentModel();
    const pill = $("#model-pill");
    pill.textContent = model ? (model.short || model.label) : "no model";
  }

  function runtimePhase() {
    return state.runtime?.phase || "idle";
  }

  function renderRuntime() {
    const phase = runtimePhase();
    const dot = $("#engine-dot");
    dot.className = `dot ${phase}`;
    $("#engine-phase").textContent = phase;
    const statusPill = $("#status-pill");
    statusPill.className = `pill ${phase === "ready" ? "" : phase}`;
    $("#status-text").textContent = phase === "ready" ? "ready" : phase;
    if (state.runtime?.workspace) $("#workspace-path").textContent = state.runtime.workspace;
    renderPill();
  }

  async function pollStatus() {
    try {
      const response = await fetch("/api/status");
      if (!response.ok) throw new Error("status failed");
      const data = await response.json();
      state.runtime = data.runtime;
    } catch {
      state.runtime = null;
    }
    renderRuntime();
    if (state.runtime?.phase === "error" && state.runtime.error) {
      $("#status-text").textContent = "error";
    }
  }

  async function stopEngine() {
    try {
      await fetch("/api/runtime/stop", { method: "POST" });
      await pollStatus();
      toast("Runtime stopped.");
    } catch {
      toast("Could not stop the runtime.");
    }
  }

  // ---------- Markdown ----------
  function inline(text) {
    let html = text
      .replace(/`([^`\n]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/(^|[\s(])(https?:\/\/[^\s<)]+)/g, '$1<a href="$2" target="_blank" rel="noopener">$2</a>');
    return html;
  }

  function renderTextBlock(block) {
    const lines = block.split("\n");
    if (!block.trim()) return "";
    if (/^\s*[-*]\s+/.test(lines[0]) && lines.every((line) => /^\s*[-*]\s+/.test(line) || !line.trim())) {
      return `<ul>${lines.filter((line) => line.trim()).map((line) => `<li>${inline(line.replace(/^\s*[-*]\s+/, ""))}</li>`).join("")}</ul>`;
    }
    if (/^\s*\d+[.)]\s+/.test(lines[0]) && lines.every((line) => /^\s*\d+[.)]\s+/.test(line) || !line.trim())) {
      return `<ol>${lines.filter((line) => line.trim()).map((line) => `<li>${inline(line.replace(/^\s*\d+[.)]\s+/, ""))}</li>`).join("")}</ol>`;
    }
    if (block.startsWith("### ")) return `<h3>${inline(block.slice(4))}</h3>`;
    if (block.startsWith("## ")) return `<h2>${inline(block.slice(3))}</h2>`;
    if (block.startsWith("# ")) return `<h1>${inline(block.slice(2))}</h1>`;
    if (block.startsWith("> ")) return `<blockquote>${inline(block.slice(2))}</blockquote>`;
    return `<p>${inline(lines.join("<br>"))}</p>`;
  }

  function renderMarkdown(text) {
    const source = String(text || "");
    const parts = source.split("```");
    let html = "";
    parts.forEach((part, index) => {
      if (index % 2 === 1) {
        const newline = part.indexOf("\n");
        const lang = newline >= 0 ? part.slice(0, newline).trim() : "";
        const code = newline >= 0 ? part.slice(newline + 1) : part;
        html += `<pre data-lang="${escapeHtml(lang)}"><code>${escapeHtml(code.replace(/\n$/, ""))}</code></pre>`;
      } else {
        const escaped = part
          .replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
        html += escaped.split(/\n{2,}/).map(renderTextBlock).join("");
      }
    });
    return html;
  }

  // ---------- Messages ----------
  function messageMetrics(message) {
    if (!message.metrics) return "";
    const parts = [];
    if (message.metrics.ttft != null) parts.push(`TTFT ${message.metrics.ttft.toFixed(2)}s`);
    if (message.metrics.tps != null) parts.push(`${message.metrics.tps.toFixed(1)} tok/s`);
    if (message.metrics.tokens != null) parts.push(`${message.metrics.tokens} tok`);
    if (message.metrics.elapsed != null) parts.push(`${message.metrics.elapsed.toFixed(1)}s`);
    return parts.join(" · ");
  }

  function renderTool(tool) {
    const pending = tool.status === "approval";
    const denied = tool.status === "denied";
    const cls = pending ? "pending" : denied ? "denied" : "";
    const args = JSON.stringify(tool.arguments || {}, null, 2);
    return `
      <div class="tool-card ${cls}">
        <div class="tool-head">
          <span class="tool-name">${escapeHtml(tool.name || "tool")}</span>
          <span class="tool-step">${tool.step ? `step ${tool.step}` : ""}</span>
          <span class="tool-step">${escapeHtml(tool.status || "running")}</span>
        </div>
        <div class="tool-body"><pre>${escapeHtml(args)}${tool.output ? `\n\n${escapeHtml(tool.output)}` : ""}</pre></div>
        ${pending ? `<div class="tool-actions">
          <button type="button" class="ok" data-approve="${escapeHtml(tool.approvalId)}">Approve</button>
          <button type="button" class="no" data-deny="${escapeHtml(tool.approvalId)}">Deny</button>
        </div>` : ""}
      </div>`;
  }

  function renderMessage(message) {
    const isUser = message.role === "user";
    const tools = (message.tools || []).map(renderTool).join("");
    const reasoning = message.reasoning ? `
      <details class="reasoning" ${message.streaming ? "open" : ""}>
        <summary>REASONING${message.reasoningTokens ? ` · ${message.reasoningTokens} tok` : ""}</summary>
        <pre>${escapeHtml(message.reasoning)}</pre>
      </details>` : "";
    let body = "";
    if (isUser) {
      body = `<div class="content">${renderMarkdown(message.content)}</div>`;
    } else {
      const content = message.content
        ? renderMarkdown(message.content)
        : (message.error ? "" : `<span class="cursor"></span>`);
      body = `${reasoning}${tools}
        ${message.content ? `<div class="content">${content}</div>` : ""}
        ${!message.content && !message.error && message.status ? `<div class="content muted">${escapeHtml(message.status)}<span class="cursor"></span></div>` : ""}
        ${message.error ? `<div class="error-box">${escapeHtml(message.error)}</div>` : ""}
        ${message.content && message.streaming ? `<div class="content"><span class="cursor"></span></div>` : ""}
        ${messageMetrics(message) ? `<div class="msg-foot">${escapeHtml(messageMetrics(message))}</div>` : ""}`;
    }
    return `
      <article class="msg ${isUser ? "msg-user" : "msg-assistant"}" data-message="${escapeHtml(message.id || "")}">
        <div class="avatar">${isUser ? "YOU" : "B"}</div>
        <div class="msg-body">
          <div class="msg-head">
            <span class="role">${isUser ? "YOU" : "BASALT"}</span>
            ${!isUser && message.model ? `<span class="model-tag">${escapeHtml(message.model)}</span>` : ""}
            <span class="msg-time">${escapeHtml(message.time || "")}</span>
          </div>
          ${body}
        </div>
      </article>`;
  }

  function emptyStateHtml() {
    return `
      <div class="empty" id="empty-state">
        <div class="empty-mark">
          <svg viewBox="0 0 80 80"><path d="M40 6 70 23v34L40 74 10 57V23L40 6Z" fill="none" stroke="currentColor" stroke-width="2"/><path d="M40 21l15 9v20l-15 9-15-9V30l15-9Z" fill="currentColor" opacity=".12"/></svg>
        </div>
        <h2>Local intelligence,<br>on your own metal.</h2>
        <p>Talk to a local model, or switch on Agent and let it inspect this workspace with read-only tools.</p>
        <div class="suggestions">
          <button type="button" data-suggestion="用三句话解释这个仓库是做什么的。" data-agent="1">Explain this repo</button>
          <button type="button" data-suggestion="列出当前 workspace 根目录下的文件和目录，并总结结构。" data-agent="1">Map the workspace</button>
          <button type="button" data-suggestion="写一个 C++20 的 Metal 矩阵乘法骨架，并解释内存布局。" data-agent="0">Draft a Metal kernel</button>
        </div>
      </div>`;
  }

  function renderMessages() {
    state.renderQueued = false;
    const session = activeSession();
    const box = $("#messages");
    if (!session || !session.messages.length) {
      box.innerHTML = emptyStateHtml();
      bindSuggestions();
      return;
    }
    const nearBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 180;
    box.innerHTML = session.messages.map(renderMessage).join("");
    bindApprovals();
    if (nearBottom || state.streaming) box.scrollTop = box.scrollHeight;
  }

  function scheduleRender() {
    if (state.renderQueued) return;
    state.renderQueued = true;
    requestAnimationFrame(renderMessages);
  }

  function bindSuggestions() {
    $$("[data-suggestion]").forEach((button) => {
      button.addEventListener("click", () => {
        const input = $("#input");
        state.settings.agent = button.dataset.agent === "1";
        updateChips();
        input.value = button.dataset.suggestion || "";
        input.focus();
        sendMessage();
      });
    });
  }

  function bindApprovals() {
    $$("[data-approve]").forEach((button) => {
      button.addEventListener("click", () => resolveApproval(button.dataset.approve, true));
    });
    $$("[data-deny]").forEach((button) => {
      button.addEventListener("click", () => resolveApproval(button.dataset.deny, false));
    });
  }

  async function resolveApproval(id, approved) {
    try {
      const response = await fetch(`/api/approvals/${encodeURIComponent(id)}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ approved }),
      });
      if (!response.ok) throw new Error("approval expired");
      const session = activeSession();
      const assistant = [...(session?.messages || [])].reverse().find((item) => item.role === "assistant");
      const tool = assistant?.tools?.find((item) => item.approvalId === id);
      if (tool) tool.status = approved ? "approved" : "denied";
      scheduleRender();
    } catch {
      toast("This approval is no longer pending.");
      scheduleRender();
    }
  }

  function updateMetricsBar(message) {
    const bar = $("#metrics");
    if (!message) { bar.textContent = ""; return; }
    if (message.error) { bar.textContent = "failed"; return; }
    if (message.metrics) bar.textContent = messageMetrics(message);
    else if (message.status) bar.textContent = message.status;
    else if (state.streaming) bar.textContent = "streaming…";
    else bar.textContent = "";
  }

  async function sendMessage() {
    if (state.streaming) return;
    const input = $("#input");
    const text = input.value.trim();
    if (!text) return;
    let session = activeSession() || createSession(false);
    const prior = session.messages
      .filter((message) => message.role === "user" || message.role === "assistant")
      .map((message) => ({ role: message.role, content: message.content || "" }))
      .filter((message) => message.content)
      .slice(-24);
    prior.push({ role: "user", content: text });

    input.value = "";
    input.style.height = "auto";
    const userMessage = { id: uid(), role: "user", content: text, time: nowTime() };
    const assistant = {
      id: uid(),
      role: "assistant",
      content: "",
      reasoning: "",
      tools: [],
      usage: null,
      metrics: null,
      error: null,
      status: "starting engine…",
      streaming: true,
      agent: !!state.settings.agent,
      model: currentModel()?.short || state.activeModel || "",
      time: nowTime(),
    };
    session.messages.push(userMessage, assistant);
    touchSession(session, text);
    state.streaming = true;
    state.firstTokenAt = null;
    state.startedAt = performance.now();
    setStreamingUi(true);
    renderMessages();
    updateMetricsBar(assistant);

    const modelId = state.activeModel || state.runtime?.model_id || state.defaultModel;
    const payload = {
      messages: prior,
      model: modelId,
      agent: !!state.settings.agent,
      thinking: !!state.settings.thinking,
      temperature: Number(state.settings.temperature),
      max_tokens: Number(state.settings.maxTokens),
      system: state.settings.system || "",
    };
    state.controller = new AbortController();
    try {
      const response = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: state.controller.signal,
      });
      if (!response.ok || !response.body) {
        const detail = await response.text();
        throw new Error(detail || `HTTP ${response.status}`);
      }
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        let split;
        while ((split = buffer.indexOf("\n\n")) >= 0) {
          const block = buffer.slice(0, split);
          buffer = buffer.slice(split + 2);
          handleSseBlock(block, assistant);
        }
      }
      if (buffer.trim()) handleSseBlock(buffer, assistant);
      finalizeAssistant(assistant);
    } catch (error) {
      if (error.name === "AbortError") {
        assistant.error = "Stopped.";
      } else {
        assistant.error = error.message || "Request failed.";
      }
      finalizeAssistant(assistant);
    }
  }

  function handleSseBlock(block, assistant) {
    let event = "message";
    const dataLines = [];
    for (const line of block.split("\n")) {
      if (line.startsWith("event:")) event = line.slice(6).trim();
      else if (line.startsWith("data:")) dataLines.push(line.slice(5).trimStart());
    }
    if (!dataLines.length) return;
    let data;
    try { data = JSON.parse(dataLines.join("\n")); } catch { return; }

    if (event === "meta") {
      assistant.model = data.model || assistant.model;
      assistant.status = "";
      state.startedAt = performance.now();
      state.firstTokenAt = null;
    } else if (event === "status") {
      assistant.status = data.phase === "loading" ? `loading ${data.model || "model"}…` : (data.phase || "");
    } else if (event === "reasoning") {
      markFirstToken(assistant);
      assistant.status = "";
      assistant.reasoning += data.text || "";
    } else if (event === "content") {
      markFirstToken(assistant);
      assistant.status = "";
      assistant.content += data.text || "";
    } else if (event === "tool_call") {
      assistant.tools = assistant.tools || [];
      assistant.tools.push({
        id: data.id,
        name: data.name,
        arguments: data.arguments,
        status: "running",
        output: "",
      });
      assistant.status = "";
    } else if (event === "tool_result") {
      const tool = [...(assistant.tools || [])].reverse().find((item) => item.name === data.name);
      if (tool) {
        tool.output = data.output || "";
        tool.status = "done";
        tool.step = data.step;
      }
    } else if (event === "approval") {
      assistant.tools = assistant.tools || [];
      const tool = [...assistant.tools].reverse().find(
        (item) => item.name === data.tool && item.status === "running",
      );
      if (tool) {
        tool.approvalId = data.id;
        tool.status = "approval";
        tool.output = data.description || "";
      } else {
        assistant.tools.push({
          name: data.tool,
          arguments: data.arguments,
          approvalId: data.id,
          status: "approval",
          output: data.description || "",
        });
      }
    } else if (event === "usage") {
      assistant.usage = data;
      assistant.metrics = metricsFromUsage(assistant, data);
    } else if (event === "error") {
      assistant.error = data.message || "Unknown error.";
    } else if (event === "done") {
      finalizeAssistant(assistant);
      return;
    }
    updateMetricsBar(assistant);
    scheduleRender();
  }

  function markFirstToken(assistant) {
    if (state.firstTokenAt == null) {
      state.firstTokenAt = performance.now();
      assistant.metrics = metricsFromUsage(assistant, null);
    }
  }

  function metricsFromUsage(assistant, usage) {
    const end = performance.now();
    const tokens = usage?.completion_tokens;
    const elapsed = (end - state.startedAt) / 1000;
    const ttft = !assistant.agent && state.firstTokenAt != null
      ? (state.firstTokenAt - state.startedAt) / 1000
      : null;
    let tps = null;
    if (tokens && elapsed > 0) {
      if (assistant.agent) {
        tps = tokens / elapsed;
      } else if (state.firstTokenAt != null && tokens >= 8) {
        const decodeSeconds = (end - state.firstTokenAt) / 1000;
        if (decodeSeconds >= 0.05) tps = tokens / decodeSeconds;
      }
    }
    return { ttft, tps, tokens, elapsed };
  }

  function finalizeAssistant(assistant) {
    if (!assistant.streaming && assistant.metrics) return;
    assistant.streaming = false;
    assistant.status = "";
    assistant.metrics = metricsFromUsage(assistant, assistant.usage);
    assistant.metrics.elapsed = (performance.now() - state.startedAt) / 1000;
    if (assistant.reasoning) {
      assistant.reasoningTokens = assistant.usage?.completion_tokens_details?.reasoning_tokens || null;
    }
    state.streaming = false;
    state.controller = null;
    setStreamingUi(false);
    updateMetricsBar(assistant);
    renderMessages();
    saveSessions();
  }

  function setStreamingUi(streaming) {
    $("#send").classList.toggle("hidden", streaming);
    $("#stop").classList.toggle("hidden", !streaming);
    $("#send").disabled = streaming;
    $("#agent-toggle").disabled = streaming;
    $("#think-toggle").disabled = streaming;
  }

  function updateChips() {
    $("#agent-toggle").classList.toggle("on", !!state.settings.agent);
    $("#think-toggle").classList.toggle("on", !!state.settings.thinking);
    $("#agent-toggle").classList.add("chip");
    $("#think-toggle").classList.add("chip");
    $("#agent-toggle").dataset.kind = "agent";
  }

  function openSettings() {
    $("#sys-prompt").value = state.settings.system || "";
    $("#temperature").value = state.settings.temperature;
    $("#max-tokens").value = state.settings.maxTokens;
    $("#settings").classList.remove("hidden");
  }

  function closeSettings() {
    $("#settings").classList.add("hidden");
  }

  function saveSettingsFromModal() {
    state.settings.system = $("#sys-prompt").value.trim();
    state.settings.temperature = Math.min(2, Math.max(0, Number($("#temperature").value) || 0.7));
    state.settings.maxTokens = Math.min(8192, Math.max(32, Number($("#max-tokens").value) || 1200));
    saveSettings();
    closeSettings();
    toast("Settings saved.");
  }

  function toast(text, timeout = 3600) {
    const node = $("#toast");
    node.textContent = text;
    node.classList.remove("hidden");
    clearTimeout(toast.timer);
    toast.timer = setTimeout(() => node.classList.add("hidden"), timeout);
  }

  async function boot() {
    loadStored();
    updateChips();
    renderSessions();
    renderHeader();
    renderMessages();
    const savedModel = localStorage.getItem(MODEL_KEY);
    try {
      const response = await fetch("/api/models");
      const data = await response.json();
      state.models = data.models || [];
      state.defaultModel = data.default;
      if (!state.models.some((model) => model.id === state.activeModel)) {
        state.activeModel = savedModel && state.models.some((model) => model.id === savedModel)
          ? savedModel : data.default;
      }
      state.models.forEach((model) => {
        if (model.id === state.activeModel) state.activeModel = model.id;
      });
      renderModels();
      renderPill();
    } catch {
      toast("Studio API is not reachable.");
    }
    await pollStatus();
    setInterval(pollStatus, 2500);
    setInterval(() => { if (!state.streaming) renderRuntime(); }, 2500);
  }

  // Events
  $("#new-chat").addEventListener("click", () => {
    if (state.streaming) return;
    createSession();
    $("#input").focus();
  });
  $("#settings-btn").addEventListener("click", openSettings);
  $("#settings-close").addEventListener("click", closeSettings);
  $("#settings-save").addEventListener("click", saveSettingsFromModal);
  $("#settings-reset").addEventListener("click", () => {
    state.settings = { ...DEFAULTS };
    saveSettings();
    updateChips();
    openSettings();
    toast("Defaults restored.");
  });
  $("#settings").addEventListener("click", (event) => {
    if (event.target.id === "settings") closeSettings();
  });
  $("#stop-engine").addEventListener("click", stopEngine);
  $("#agent-toggle").addEventListener("click", () => {
    state.settings.agent = !state.settings.agent;
    saveSettings();
    updateChips();
  });
  $("#think-toggle").addEventListener("click", () => {
    state.settings.thinking = !state.settings.thinking;
    saveSettings();
    updateChips();
  });
  $("#composer").addEventListener("submit", (event) => {
    event.preventDefault();
    sendMessage();
  });
  $("#stop").addEventListener("click", () => {
    if (state.controller) state.controller.abort();
  });
  $("#input").addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      sendMessage();
    }
  });
  $("#input").addEventListener("input", () => {
    const input = $("#input");
    input.style.height = "auto";
    input.style.height = `${Math.min(input.scrollHeight, 190)}px`;
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") closeSettings();
    if ((event.metaKey || event.ctrlKey) && event.key === "k") {
      event.preventDefault();
      $("#input").focus();
    }
  });

  boot();
})();