(() => {
  const SAMPLE_RATE = 24000;

  const state = {
    calls: new Map(),
    selectedCallId: null,
    speakerFilter: "all",
    searchQuery: "",
    track: "mix",
    listeningCallId: null,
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
    audioToggleBtn: document.getElementById("audio-toggle-btn"),
    audioLevelFill: document.getElementById("audio-level-fill"),
    audioStateLabel: document.getElementById("audio-state-label"),
    transcriptSearch: document.getElementById("transcript-search"),
    transcriptEmpty: document.getElementById("transcript-empty"),
    transcriptList: document.getElementById("transcript-list"),
  };

  class Pcm24kPlayer {
    constructor(onLevel, onStateChange) {
      this.onLevel = onLevel;
      this.onStateChange = onStateChange;
      this.ws = null;
      this.ctx = null;
      this.nextTime = 0;
      this.active = false;
    }

    async start(callId, track) {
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
      const ws = new WebSocket(url);
      ws.binaryType = "arraybuffer";
      this.ws = ws;

      ws.onopen = () => {
        if (this.ws !== ws) return;
        this.onStateChange(true, track);
      };

      ws.onmessage = (event) => {
        if (!this.active || !this.ctx || !(event.data instanceof ArrayBuffer)) {
          return;
        }
        this._playChunk(event.data);
      };

      ws.onclose = () => {
        if (this.ws !== ws) return;
        this.stop();
      };

      ws.onerror = () => {
        if (this.ws !== ws) return;
        this.stop();
      };
    }

    _playChunk(buffer) {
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

      const rms = Math.sqrt(sumSquares / frames);
      this.onLevel(Math.min(1, rms * 3.5));

      const now = this.ctx.currentTime;
      if (this.nextTime < now + 0.02) {
        this.nextTime = now + 0.06;
      } else if (this.nextTime > now + 0.45) {
        return; // Already scheduled audio must finish before more chunks arrive.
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
        this.onStateChange(false, state.track);
      }
    }
  }

  const player = new Pcm24kPlayer(
    (level) => {
      els.audioLevelFill.style.width = `${Math.round(level * 100)}%`;
    },
    (playing, track) => {
      if (!playing) {
        state.listeningCallId = null;
      }
      renderAudioControls(playing, track);
    }
  );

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
      for (const item of raw.pending) {
        pending.set(item.turn_id, item);
      }
    }
    return {
      call_id: raw.call_id,
      caller: raw.caller || "unknown",
      callee: raw.callee || "unknown",
      started_at: raw.started_at,
      ended_at: raw.ended_at || null,
      status: raw.status || "live",
      transcripts,
      pending,
    };
  }

  function selectCall(callId) {
    if (state.selectedCallId === callId) return;
    if (state.listeningCallId && state.listeningCallId !== callId) {
      player.stop();
    }
    state.selectedCallId = callId;
    renderAll();
  }

  function renderSidebar() {
    const live = [];
    const recent = [];
    for (const call of state.calls.values()) {
      if (call.status === "live") {
        live.push(call);
      } else {
        recent.push(call);
      }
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
      dot.className = `dot ${call.status === "live" ? "dot-live" : "dot-ended"}`;

      const label = document.createElement("span");
      label.textContent = `${call.caller} → ${call.callee}`;

      parties.appendChild(dot);
      parties.appendChild(label);
      top.appendChild(parties);

      const sub = document.createElement("div");
      sub.className = "sidebar-item-sub";

      const duration = document.createElement("span");
      duration.textContent = formatDuration(call.started_at, call.ended_at);

      const turns = document.createElement("span");
      turns.textContent = `${call.transcripts.length} turns`;

      sub.appendChild(duration);
      sub.appendChild(turns);

      btn.appendChild(top);
      btn.appendChild(sub);
      container.appendChild(btn);
    }
  }

  function renderAudioControls(playing, track) {
    const call = state.calls.get(state.selectedCallId);
    const isLive = Boolean(call && call.status === "live");
    const isPlayingThis = Boolean(playing && state.listeningCallId === state.selectedCallId);

    els.audioToggleBtn.disabled = !isLive && !isPlayingThis;
    els.audioToggleBtn.textContent = isPlayingThis ? "Stop audio" : "Listen live";
    els.audioToggleBtn.className = `btn ${isPlayingThis ? "btn-danger" : "btn-dark"}`;

    const trackLabel = track === "mix" ? "Both tracks" : track === "caller" ? "Caller track" : "Callee track";
    els.audioStateLabel.textContent = isPlayingThis
      ? `24 kHz PCM · ${trackLabel}`
      : isLive
      ? "24 kHz PCM · Muted"
      : "Call ended";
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

    if (call.status === "live") {
      els.callStatusPill.textContent = "Live · Spy";
      els.callStatusPill.className = "status-pill status-live";
    } else {
      els.callStatusPill.textContent = "Ended";
      els.callStatusPill.className = "status-pill status-ended";
    }

    renderAudioControls(state.listeningCallId === call.call_id, state.track);
    renderTranscripts(call);
  }

  function renderTranscripts(call) {
    const combined = [...call.transcripts, ...call.pending.values()];
    const query = state.searchQuery.trim().toLowerCase();
    const filtered = combined.filter((entry) => {
      if (state.speakerFilter !== "all" && entry.speaker !== state.speakerFilter) {
        return false;
      }
      if (query && !entry.text.toLowerCase().includes(query)) {
        return false;
      }
      return true;
    });

    els.transcriptList.innerHTML = "";
    els.transcriptEmpty.classList.toggle("hidden", filtered.length > 0);
    if (!filtered.length) {
      els.transcriptEmpty.textContent =
        combined.length > 0
          ? "No transcript lines match the current filter."
          : "Listening for speech on caller and callee tracks.";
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
      role.textContent = entry.speaker === "caller" ? "Caller" : "Callee";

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
      if (!state.selectedCallId) {
        state.selectedCallId = normalized.call_id;
      }
      renderAll();
      return;
    }

    if (message.type === "call_ended" && message.call) {
      const normalized = normalizeCall(message.call);
      normalized.pending.clear();
      state.calls.set(normalized.call_id, normalized);
      if (state.listeningCallId === normalized.call_id) {
        player.stop();
      }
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
        if (idx >= 0) {
          call.transcripts[idx] = entry;
        } else {
          call.transcripts.push(entry);
        }
      } else {
        call.pending.set(entry.turn_id, entry);
      }
      renderSidebar();
      if (state.selectedCallId === call.call_id) {
        renderTranscripts(call);
      }
    }
  }

  function connectEvents() {
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const ws = new WebSocket(`${proto}//${window.location.host}/ws/supervisor`);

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

    ws.onclose = () => {
      els.wsStatus.textContent = "Reconnecting";
      els.wsStatus.className = "status-pill status-connecting";
      window.setTimeout(connectEvents, 1500);
    };

    ws.onerror = () => {
      ws.close();
    };
  }

  els.audioToggleBtn.addEventListener("click", async () => {
    const callId = state.selectedCallId;
    if (!callId) return;
    if (state.listeningCallId === callId) {
      player.stop();
      return;
    }
    state.listeningCallId = callId;
    await player.start(callId, state.track);
  });

  document.querySelectorAll("[data-track]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const track = btn.getAttribute("data-track");
      if (!track || track === state.track) return;
      state.track = track;
      document.querySelectorAll("[data-track]").forEach((b) => {
        b.classList.toggle("active", b === btn);
      });
      if (state.listeningCallId) {
        await player.start(state.listeningCallId, state.track);
      } else {
        renderAudioControls(false, state.track);
      }
    });
  });

  document.querySelectorAll("[data-speaker]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const speaker = btn.getAttribute("data-speaker") || "all";
      state.speakerFilter = speaker;
      document.querySelectorAll("[data-speaker]").forEach((b) => {
        b.classList.toggle("active", b === btn);
      });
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
