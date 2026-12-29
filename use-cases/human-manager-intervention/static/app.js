(() => {
  const SAMPLE_RATE = 24000;
  const tokenKey = "agentduet-manager-token";
  let accessToken = sessionStorage.getItem(tokenKey) || window.prompt("Manager access token")?.trim() || "";
  if (accessToken) sessionStorage.setItem(tokenKey, accessToken);
  const state = {
    calls: new Map(),
    selectedCallId: null,
    speakerFilter: "all",
    searchQuery: "",
    track: "mix",
    audioCallId: null,
    micActive: false,
    busy: false,
  };
  const els = {
    wsStatus: document.getElementById("ws-status"),
    liveCount: document.getElementById("live-count"),
    recentCount: document.getElementById("recent-count"),
    liveList: document.getElementById("live-call-list"),
    recentList: document.getElementById("recent-call-list"),
    emptyState: document.getElementById("empty-state"),
    callStage: document.getElementById("call-stage"),
    callTitle: document.getElementById("call-title"),
    callStatusPill: document.getElementById("call-status-pill"),
    callIdLabel: document.getElementById("call-id-label"),
    callTimer: document.getElementById("call-timer"),
    escalationBanner: document.getElementById("escalation-banner"),
    escalationText: document.getElementById("escalation-text"),
    bargeToggleBtn: document.getElementById("barge-toggle-btn"),
    listenToggleBtn: document.getElementById("listen-toggle-btn"),
    audioLevelFill: document.getElementById("audio-level-fill"),
    audioStateLabel: document.getElementById("audio-state-label"),
    actionError: document.getElementById("action-error"),
    transcriptSearch: document.getElementById("transcript-search"),
    transcriptEmpty: document.getElementById("transcript-empty"),
    transcriptList: document.getElementById("transcript-list"),
  };
  function resampleLinear(input, srcRate, dstRate) {
    if (srcRate === dstRate) return input;
    const ratio = srcRate / dstRate;
    const outLen = Math.max(1, Math.floor(input.length / ratio));
    const output = new Float32Array(outLen);
    for (let i = 0; i < outLen; i++) {
      const pos = i * ratio;
      const idx = Math.floor(pos);
      const frac = pos - idx;
      const a = input[idx] || 0;
      const b = input[Math.min(idx + 1, input.length - 1)] || 0;
      output[i] = a + (b - a) * frac;
    }
    return output;
  }
  function floatToPcm16(samples) {
    const buffer = new ArrayBuffer(samples.length * 2);
    const view = new DataView(buffer);
    for (let i = 0; i < samples.length; i++) {
      const clamped = Math.max(-1, Math.min(1, samples[i]));
      const int16 = clamped < 0 ? clamped * 32768 : clamped * 32767;
      view.setInt16(i * 2, int16, true);
    }
    return buffer;
  }
  class FullDuplexPcmClient {
    constructor(onLevel, onStateChange) {
      this.onLevel = onLevel;
      this.onStateChange = onStateChange;
      this.ws = null;
      this.ctx = null;
      this.nextTime = 0;
      this.mediaStream = null;
      this.micSource = null;
      this.micProcessor = null;
      this.micSink = null;
      this.active = false;
    }
    async connect(callId, track, { enableMic = false } = {}) {
      this.stop();
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      this.ctx = new AudioCtx({ sampleRate: SAMPLE_RATE });
      if (this.ctx.state === "suspended") {
        await this.ctx.resume();
      }
      this.nextTime = this.ctx.currentTime + 0.06;
      this.active = true;
      const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
      const url = `${proto}//${window.location.host}/ws/audio/${encodeURIComponent(callId)}?track=${encodeURIComponent(track)}`;
      const ws = new WebSocket(url, [`manager-auth.${accessToken}`]);
      ws.binaryType = "arraybuffer";
      this.ws = ws;
      await new Promise((resolve, reject) => {
        ws.onopen = () => resolve();
        ws.onerror = () => reject(new Error("Audio stream failed to connect"));
      });
      ws.onmessage = (event) => {
        if (!this.active || !this.ctx || !(event.data instanceof ArrayBuffer)) return;
        this._playDownlink(event.data);
      };
      ws.onclose = () => {
        if (this.ws !== ws) return;
        this.stop();
      };
      if (enableMic) {
        await this.startMic();
      }
      this.onStateChange(true, Boolean(this.mediaStream));
    }
    async startMic() {
      if (!this.ctx || !this.ws || this.mediaStream) return;
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });
      this.mediaStream = stream;
      this.micSource = this.ctx.createMediaStreamSource(stream);
      const srcRate = this.ctx.sampleRate;
      // Capture mono frames and transmit 24 kHz s16le PCM over the active WebSocket.
      const processor = this.ctx.createScriptProcessor(2048, 1, 1);
      processor.onaudioprocess = (event) => {
        if (!this.active || !this.ws || this.ws.readyState !== WebSocket.OPEN) return;
        const input = event.inputBuffer.getChannelData(0);
        const resampled = resampleLinear(input, srcRate, SAMPLE_RATE);
        this.ws.send(floatToPcm16(resampled));
      };
      const silentGain = this.ctx.createGain();
      silentGain.gain.value = 0;
      this.micSource.connect(processor);
      processor.connect(silentGain);
      silentGain.connect(this.ctx.destination);
      this.micProcessor = processor;
      this.micSink = silentGain;
      this.onStateChange(true, true);
    }
    stopMic() {
      if (this.micProcessor) {
        this.micProcessor.disconnect();
        this.micProcessor.onaudioprocess = null;
        this.micProcessor = null;
      }
      if (this.micSource) {
        this.micSource.disconnect();
        this.micSource = null;
      }
      if (this.micSink) {
        this.micSink.disconnect();
        this.micSink = null;
      }
      if (this.mediaStream) {
        for (const t of this.mediaStream.getTracks()) t.stop();
        this.mediaStream = null;
      }
      if (this.active) {
        this.onStateChange(true, false);
      }
    }
    _playDownlink(buffer) {
      const byteLength = buffer.byteLength - (buffer.byteLength % 2);
      if (byteLength <= 0 || !this.ctx) return;
      const frames = byteLength / 2;
      const view = new DataView(buffer, 0, byteLength);
      const audioBuffer = this.ctx.createBuffer(1, frames, SAMPLE_RATE);
      const channel = audioBuffer.getChannelData(0);
      let sumSquares = 0;
      for (let i = 0; i < frames; i++) {
        const sample = view.getInt16(i * 2, true) / 32768;
        channel[i] = sample;
        sumSquares += sample * sample;
      }
      this.onLevel(Math.min(1, Math.sqrt(sumSquares / frames) * 3.5));
      const now = this.ctx.currentTime;
      if (this.nextTime < now + 0.02 || this.nextTime > now + 0.45) {
        this.nextTime = now + 0.06;
      }
      const source = this.ctx.createBufferSource();
      source.buffer = audioBuffer;
      source.connect(this.ctx.destination);
      source.start(this.nextTime);
      this.nextTime += audioBuffer.duration;
    }
    stop() {
      const wasActive = this.active || this.ws !== null;
      this.active = false;
      this.stopMic();
      if (this.ws) {
        const ws = this.ws;
        this.ws = null;
        if (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING) {
          ws.close();
        }
      }
      if (this.ctx) {
        const ctx = this.ctx;
        this.ctx = null;
        ctx.close().catch(() => {});
      }
      this.nextTime = 0;
      this.onLevel(0);
      if (wasActive) {
        this.onStateChange(false, false);
      }
    }
  }
  const audioClient = new FullDuplexPcmClient(
    (level) => {
      els.audioLevelFill.style.width = `${Math.round(level * 100)}%`;
    },
    (connected, micActive) => {
      if (!connected) {
        state.audioCallId = null;
      }
      state.micActive = micActive;
      renderControls();
    }
  );
  function showError(msg) {
    if (!msg) {
      els.actionError.classList.add("hidden");
      els.actionError.textContent = "";
      return;
    }
    els.actionError.textContent = msg;
    els.actionError.classList.remove("hidden");
  }
  function formatClock(iso) {
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return "--:--:--";
    return d.toLocaleTimeString([], {
      hour12: false,
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });
  }
  function formatDuration(startedIso, endedIso) {
    const start = Date.parse(startedIso);
    const end = endedIso ? Date.parse(endedIso) : Date.now();
    if (Number.isNaN(start) || Number.isNaN(end)) return "00:00";
    const total = Math.max(0, Math.floor((end - start) / 1000));
    const mins = String(Math.floor(total / 60)).padStart(2, "0");
    const secs = String(total % 60).padStart(2, "0");
    return `${mins}:${secs}`;
  }
  function normalizeCall(raw) {
    const existing = state.calls.get(raw.call_id);
    const transcripts = Array.isArray(raw.transcripts)
      ? raw.transcripts
      : existing
      ? existing.transcripts
      : [];
    const pending = new Map(existing ? existing.pending : []);
    if (Array.isArray(raw.pending)) {
      pending.clear();
      for (const item of raw.pending) pending.set(item.turn_id, item);
    }
    return {
      call_id: raw.call_id,
      caller: raw.caller || "unknown",
      callee: raw.callee || "unknown",
      started_at: raw.started_at,
      ended_at: raw.ended_at || null,
      status: raw.status || "live",
      mode: raw.mode || "spy",
      active_manager: raw.active_manager || null,
      escalation: raw.escalation !== undefined ? raw.escalation : existing ? existing.escalation : null,
      transcripts,
      pending,
    };
  }
  function selectCall(callId) {
    if (state.selectedCallId === callId) return;
    if (state.audioCallId && state.audioCallId !== callId) {
      audioClient.stop();
    }
    showError("");
    state.selectedCallId = callId;
    renderAll();
  }
  function renderSidebar() {
    const live = [];
    const recent = [];
    for (const call of state.calls.values()) {
      if (call.status === "live") live.push(call);
      else recent.push(call);
    }
    els.liveCount.textContent = String(live.length);
    els.recentCount.textContent = String(recent.length);
    renderCallGroup(els.liveList, live, "No active calls");
    renderCallGroup(els.recentList, recent, "No recent calls");
  }
  function renderCallGroup(container, calls, emptyLabel) {
    container.innerHTML = "";
    if (!calls.length) {
      const note = document.createElement("div");
      note.className = "call-empty-note";
      note.textContent = emptyLabel;
      container.appendChild(note);
      return;
    }
    for (const call of calls) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `sidebar-item${call.call_id === state.selectedCallId ? " active" : ""}`;
      btn.addEventListener("click", () => selectCall(call.call_id));
      const top = document.createElement("div");
      top.className = "sidebar-item-top";
      const parties = document.createElement("span");
      parties.className = "sidebar-parties";
      const dot = document.createElement("span");
      let dotClass = "dot-ended";
      if (call.status === "live") {
        dotClass = call.mode === "barge" ? "dot-barge" : call.escalation ? "dot-escalated" : "dot-live";
      }
      dot.className = `dot ${dotClass}`;
      const label = document.createElement("span");
      label.textContent = `${call.caller} → ${call.callee}`;
      parties.appendChild(dot);
      parties.appendChild(label);
      top.appendChild(parties);
      if (call.status === "live" && call.mode === "barge") {
        const tag = document.createElement("span");
        tag.className = "mini-tag mini-tag-blue";
        tag.textContent = "In call";
        top.appendChild(tag);
      } else if (call.status === "live" && call.escalation) {
        const tag = document.createElement("span");
        tag.className = "mini-tag mini-tag-amber";
        tag.textContent = "Escalated";
        top.appendChild(tag);
      }
      const sub = document.createElement("div");
      sub.className = "sidebar-item-sub";
      const dur = document.createElement("span");
      dur.textContent = formatDuration(call.started_at, call.ended_at);
      const turns = document.createElement("span");
      turns.textContent = `${call.transcripts.length} turns`;
      sub.appendChild(dur);
      sub.appendChild(turns);
      btn.appendChild(top);
      btn.appendChild(sub);
      container.appendChild(btn);
    }
  }
  function renderControls() {
    const call = state.calls.get(state.selectedCallId);
    const isLive = Boolean(call && call.status === "live");
    const isBarged = Boolean(isLive && call.mode === "barge");
    const isListening = Boolean(state.audioCallId && state.audioCallId === state.selectedCallId);
    els.bargeToggleBtn.disabled = !isLive || state.busy;
    els.bargeToggleBtn.textContent = isBarged ? "Leave conversation" : "Join conversation";
    els.bargeToggleBtn.className = `btn ${isBarged ? "btn-danger" : "btn-dark"}`;
    els.listenToggleBtn.classList.toggle("hidden", isBarged);
    els.listenToggleBtn.disabled = !isLive || state.busy;
    els.listenToggleBtn.textContent = isListening ? "Mute audio" : "Listen silently";
    if (!isLive) {
      els.audioStateLabel.textContent = "Call ended";
    } else if (isBarged) {
      els.audioStateLabel.textContent = state.micActive
        ? "24 kHz PCM · Mic live to both"
        : "24 kHz PCM · Barge active";
    } else if (isListening) {
      const label = state.track === "mix" ? "Both tracks" : state.track === "caller" ? "Caller" : "Agent";
      els.audioStateLabel.textContent = `24 kHz PCM · ${label}`;
    } else {
      els.audioStateLabel.textContent = "24 kHz PCM · Muted";
    }
  }
  function renderStage() {
    const call = state.calls.get(state.selectedCallId);
    if (!call) {
      els.emptyState.classList.remove("hidden");
      els.callStage.classList.add("hidden");
      return;
    }
    els.emptyState.classList.add("hidden");
    els.callStage.classList.remove("hidden");
    els.callTitle.textContent = `${call.caller} → ${call.callee}`;
    els.callIdLabel.textContent = call.call_id;
    els.callTimer.textContent = formatDuration(call.started_at, call.ended_at);
    if (call.status !== "live") {
      els.callStatusPill.textContent = "Ended";
      els.callStatusPill.className = "status-pill status-ended";
    } else if (call.mode === "barge") {
      els.callStatusPill.textContent = "Live · Barge (Both Parties)";
      els.callStatusPill.className = "status-pill status-barge";
    } else {
      els.callStatusPill.textContent = "Silent · Spy";
      els.callStatusPill.className = "status-pill status-live";
    }
    if (call.escalation) {
      els.escalationText.textContent = call.escalation.reason;
      els.escalationBanner.classList.remove("hidden");
    } else {
      els.escalationBanner.classList.add("hidden");
    }
    renderControls();
    renderTranscripts(call);
  }
  function renderTranscripts(call) {
    const combined = [...call.transcripts, ...call.pending.values()];
    const query = state.searchQuery.trim().toLowerCase();
    const filtered = combined.filter((entry) => {
      if (state.speakerFilter !== "all" && entry.speaker !== state.speakerFilter) return false;
      if (query && !entry.text.toLowerCase().includes(query)) return false;
      return true;
    });
    els.transcriptList.innerHTML = "";
    els.transcriptEmpty.classList.toggle("hidden", filtered.length > 0);
    if (!filtered.length) {
      els.transcriptEmpty.textContent =
        combined.length > 0
          ? "No transcript lines match the current filter."
          : "Listening for speech on caller and agent tracks.";
      return;
    }
    for (const entry of filtered) {
      const row = document.createElement("div");
      row.className = `turn${entry.final ? "" : " interim"}`;
      const ts = document.createElement("span");
      ts.className = "turn-ts";
      ts.textContent = formatClock(entry.timestamp);
      const role = document.createElement("span");
      role.className = `turn-role ${entry.speaker}`;
      role.textContent = entry.speaker === "caller" ? "Caller" : "Agent";
      const text = document.createElement("div");
      text.className = "turn-text";
      text.textContent = entry.text;
      row.appendChild(ts);
      row.appendChild(role);
      row.appendChild(text);
      els.transcriptList.appendChild(row);
    }
  }
  function renderAll() {
    renderSidebar();
    renderStage();
  }
  function applyEvent(message) {
    if (message.type === "snapshot") {
      state.calls.clear();
      for (const raw of message.calls || []) {
        const normalized = normalizeCall(raw);
        state.calls.set(normalized.call_id, normalized);
      }
      if (!state.selectedCallId || !state.calls.has(state.selectedCallId)) {
        const firstLive = [...state.calls.values()].find((c) => c.status === "live");
        const firstAny = state.calls.values().next().value;
        state.selectedCallId = firstLive ? firstLive.call_id : firstAny ? firstAny.call_id : null;
      }
      renderAll();
      return;
    }
    if (message.type === "call_started" && message.call) {
      const normalized = normalizeCall(message.call);
      state.calls.set(normalized.call_id, normalized);
      if (!state.selectedCallId) state.selectedCallId = normalized.call_id;
      renderAll();
      return;
    }
    if ((message.type === "mode_changed" || message.type === "escalation") && message.call) {
      const normalized = normalizeCall(message.call);
      state.calls.set(normalized.call_id, normalized);
      renderAll();
      return;
    }
    if (message.type === "call_ended" && message.call) {
      const normalized = normalizeCall(message.call);
      normalized.pending.clear();
      state.calls.set(normalized.call_id, normalized);
      if (state.audioCallId === normalized.call_id) audioClient.stop();
      renderAll();
      return;
    }
    if (message.type === "transcript" && message.entry) {
      const entry = message.entry;
      const call = state.calls.get(entry.call_id);
      if (!call) return;
      if (entry.final) {
        call.pending.delete(entry.turn_id);
        const idx = call.transcripts.findIndex((t) => t.turn_id === entry.turn_id);
        if (idx >= 0) call.transcripts[idx] = entry;
        else call.transcripts.push(entry);
      } else {
        call.pending.set(entry.turn_id, entry);
      }
      renderSidebar();
      if (state.selectedCallId === call.call_id) renderTranscripts(call);
    }
  }
  function connectEvents() {
    if (!accessToken) {
      els.wsStatus.textContent = "Access token required; reload to enter it";
      return;
    }
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const ws = new WebSocket(`${proto}//${window.location.host}/ws/manager`, [`manager-auth.${accessToken}`]);
    ws.onopen = () => {
      els.wsStatus.textContent = "Connected";
      els.wsStatus.className = "status-pill status-live";
    };
    ws.onmessage = (event) => {
      try {
        applyEvent(JSON.parse(event.data));
      } catch {
        // Ignore malformed frames
      }
    };
    ws.onclose = (event) => {
      if (event.code === 1008) {
        sessionStorage.removeItem(tokenKey);
        accessToken = "";
        els.wsStatus.textContent = "Access denied; reload to enter the token";
        return;
      }
      els.wsStatus.textContent = "Reconnecting";
      els.wsStatus.className = "status-pill status-connecting";
      window.setTimeout(connectEvents, 1500);
    };
    ws.onerror = () => ws.close();
  }
  els.bargeToggleBtn.addEventListener("click", async () => {
    const call = state.calls.get(state.selectedCallId);
    if (!call || call.status !== "live" || state.busy) return;
    showError("");
    state.busy = true;
    renderControls();
    try {
      if (call.mode === "barge") {
        audioClient.stopMic();
        const resp = await fetch(`/api/calls/${encodeURIComponent(call.call_id)}/spy`, {
          method: "POST",
          headers: { "Content-Type": "application/json", Authorization: `Bearer ${accessToken}` },
          body: JSON.stringify({ manager_name: "Manager" }),
        });
        if (!resp.ok) throw new Error("Could not return to silent spy mode.");
        const data = await resp.json();
        if (data.call) state.calls.set(call.call_id, normalizeCall(data.call));
      } else {
        const resp = await fetch(`/api/calls/${encodeURIComponent(call.call_id)}/barge`, {
          method: "POST",
          headers: { "Content-Type": "application/json", Authorization: `Bearer ${accessToken}` },
          body: JSON.stringify({ manager_name: "Manager" }),
        });
        if (!resp.ok) throw new Error("Could not join the live call in barge mode.");
        const data = await resp.json();
        if (data.call) state.calls.set(call.call_id, normalizeCall(data.call));
        state.audioCallId = call.call_id;
        await audioClient.connect(call.call_id, state.track, { enableMic: true });
      }
    } catch (err) {
      showError(err instanceof Error ? err.message : "Intervention request failed.");
    } finally {
      state.busy = false;
      renderAll();
    }
  });
  els.listenToggleBtn.addEventListener("click", async () => {
    const call = state.calls.get(state.selectedCallId);
    if (!call || call.status !== "live") return;
    showError("");
    if (state.audioCallId === call.call_id) {
      audioClient.stop();
      return;
    }
    try {
      state.audioCallId = call.call_id;
      await audioClient.connect(call.call_id, state.track, { enableMic: false });
    } catch (err) {
      state.audioCallId = null;
      showError(err instanceof Error ? err.message : "Could not open silent audio stream.");
    }
  });
  document.querySelectorAll("[data-track]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const track = btn.getAttribute("data-track");
      if (!track || track === state.track) return;
      state.track = track;
      document.querySelectorAll("[data-track]").forEach((b) => b.classList.toggle("active", b === btn));
      if (state.audioCallId) {
        const call = state.calls.get(state.audioCallId);
        const keepMic = Boolean(call && call.mode === "barge");
        await audioClient.connect(state.audioCallId, state.track, { enableMic: keepMic });
      } else {
        renderControls();
      }
    });
  });
  document.querySelectorAll("[data-speaker]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.speakerFilter = btn.getAttribute("data-speaker") || "all";
      document.querySelectorAll("[data-speaker]").forEach((b) => b.classList.toggle("active", b === btn));
      const call = state.calls.get(state.selectedCallId);
      if (call) renderTranscripts(call);
    });
  });
  els.transcriptSearch.addEventListener("input", () => {
    state.searchQuery = els.transcriptSearch.value;
    const call = state.calls.get(state.selectedCallId);
    if (call) renderTranscripts(call);
  });
  window.setInterval(() => {
    if (state.calls.size > 0) {
      renderSidebar();
      const call = state.calls.get(state.selectedCallId);
      if (call && call.status === "live") {
        els.callTimer.textContent = formatDuration(call.started_at, call.ended_at);
      }
    }
  }, 1000);
  connectEvents();
})();
