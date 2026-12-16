/*
 * Kisan Saathi voice client.
 *
 * Tap the button → speak → it stops by itself when you go quiet (or tap again)
 * → POST /api/converse → play the WAV reply.
 * Alerts are polled every ALERT_POLL_MS and spoken when the assistant is idle.
 * The farmer never has to read: every state is shown by colour and animation
 * and every answer is spoken.
 *
 * The farmer picks Hindi or English on the start screen (remembered on the
 * device) and can switch any time with the button in the top bar. Every API
 * call carries the language, so speech recognition, answers, alerts and the
 * voice all follow it.
 */
(() => {
  "use strict";

  const ALERT_POLL_MS = 20000;
  const MIN_RECORD_MS = 400;
  const MAX_RECORD_MS = 30000;
  // Tap-to-talk: listening ends by itself after this much quiet following speech…
  const SILENCE_MS = 1000;
  // …or, if the farmer says nothing at all, after this long (nothing is sent).
  const NO_SPEECH_MS = 7000;
  // Speech must last this long in total before silence can end the recording.
  const MIN_SPEECH_MS = 250;

  const $ = (id) => document.getElementById(id);
  const app = $("app");
  const mic = $("mic");
  const stateLabel = $("stateLabel");
  const hint = $("hint");
  const foot = $("foot");
  const conn = $("conn");
  const logList = $("log");
  const transcriptBox = $("transcript");
  const transcriptToggle = $("transcriptToggle");
  const alertsBox = $("alerts");
  const alertsTitle = $("alertsTitle");
  const alertList = $("alertList");
  const alertsEmpty = $("alertsEmpty");
  const langToggle = $("langToggle");

  const TEXT = {
    hi: {
      idle: "बटन दबाइए और बोलिए",
      listening: "सुन रही हूँ… बोलिए",
      thinking: "सोच रही हूँ…",
      speaking: "बोल रही हूँ…",
      offline: "सर्वर से संपर्क नहीं हो पा रहा",
      hint: "एक बार बटन दबाइए और बोलिए। आपके चुप होते ही जवाब मिलेगा।",
      holdLonger: "बटन दबाकर फिर से बोलिए",
      noSpeech: "कुछ सुनाई नहीं दिया। बटन दबाकर फिर से बोलिए",
      tapToHear: "🔊 जवाब सुनने के लिए बटन दबाइए",
      searching: "🌐 इंटरनेट पर खोज जारी है…",
      hello: "हैलो!",
      micTalk: "बोलने के लिए दबाएँ",
      micDone: "बोलना खत्म करने के लिए दबाएँ",
      micStop: "रोकने के लिए दबाएँ",
      you: "👨‍🌾 आप",
      saathi: "🌾 किसान साथी",
      alertsTitle: "खेत की सूचनाएँ",
      allClear: "अभी कोई सूचना नहीं है। आपके सभी खेत ठीक हैं।",
      critical: "बहुत ज़रूरी",
      warning: "ध्यान दें",
      info: "जानकारी",
      introHint: "पहले सूचनाएँ सुनिए। उसके बाद आप अपना सवाल पूछ सकते हैं।",
      chain: "⛓️ ब्लॉकचेन डेटा",
      demo: "🧪 डेमो डेटा",
      loading: "डेटा लोड हो रहा है",
      dataError: "डेटा अपडेट में दिक्कत",
      transcript: "बातचीत लिखित में देखें (डेमो के लिए)",
      connected: "सर्वर से जुड़ा है",
      switchTo: "हिंदी में बदलें",
      noMic: "इस ब्राउज़र में माइक नहीं चल सकता। Chrome या Edge इस्तेमाल करें (localhost या HTTPS पर)।",
      micDenied: "माइक की अनुमति नहीं मिली। ब्राउज़र में अनुमति दें और फिर से दबाएँ।",
      notInstalled: "English voice is not installed; using Hindi.",
    },
    en: {
      idle: "Tap the button and speak",
      listening: "Listening… speak now",
      thinking: "Thinking…",
      speaking: "Speaking…",
      offline: "Cannot reach the server",
      hint: "Tap once and speak. When you stop talking, you will hear the answer.",
      holdLonger: "Tap the button and speak again",
      noSpeech: "I did not hear anything. Tap the button and speak again",
      tapToHear: "🔊 Tap the button to hear the answer",
      searching: "🌐 Checking the internet…",
      hello: "Hi!",
      micTalk: "Tap to speak",
      micDone: "Tap to finish speaking",
      micStop: "Press to stop",
      you: "👨‍🌾 You",
      saathi: "🌾 Kisan Saathi",
      alertsTitle: "Field alerts",
      allClear: "No alerts right now. All your fields are fine.",
      critical: "Urgent",
      warning: "Attention",
      info: "Info",
      introHint: "Listen to the alerts first. Then you can ask your question.",
      chain: "⛓️ Blockchain data",
      demo: "🧪 Demo data",
      loading: "Loading data",
      dataError: "problem updating data",
      transcript: "Show the conversation as text (for demos)",
      connected: "Connected to the server",
      switchTo: "Switch to English",
      noMic: "The microphone does not work in this browser. Use Chrome or Edge (on localhost or HTTPS).",
      micDenied: "Microphone permission was denied. Allow it in the browser and press again.",
      notInstalled: "The English voice is not installed on the server; using Hindi.",
    },
  };
  const OTHER = { hi: "en", en: "hi" };
  const TOGGLE_LABEL = { hi: "EN", en: "हि" };

  // ------------------------------------------------------------ settings

  const store = {
    get(key) { try { return localStorage.getItem(key); } catch { return null; } },
    set(key, value) { try { localStorage.setItem(key, value); } catch { /* private mode */ } },
  };

  // An API token can be passed once as ?token=... and is then remembered.
  const params = new URLSearchParams(location.search);
  if (params.get("token")) {
    store.set("ks_token", params.get("token"));
    history.replaceState(null, "", location.pathname);
  }
  const token = store.get("ks_token") || "";

  let sessionId = store.get("ks_session");
  if (!sessionId) {
    sessionId = (crypto.randomUUID ? crypto.randomUUID() : String(Date.now()) + Math.random()).slice(0, 36);
    store.set("ks_session", sessionId);
  }

  let lastAlertSeq = 0;
  let activeAlerts = null; // what the alert list shows (null until first loaded)
  let introRunning = false; // greeting + first read-out of alerts: cannot be interrupted
  let available = ["hi", "en"];
  let lang = store.get("ks_lang") === "en" ? "en" : "hi";
  const t = (key) => TEXT[lang][key];

  /** Show every label in the current language. */
  function applyLanguage() {
    document.documentElement.lang = lang;
    document.title = lang === "en" ? "Kisan Saathi" : "किसान साथी";
    hint.textContent = introRunning ? t("introHint") : t("hint");
    if (activeAlerts) renderAlerts(activeAlerts);
    transcriptToggle.title = t("transcript");
    transcriptBox.setAttribute("aria-label", lang === "en" ? "Conversation" : "बातचीत");
    conn.title = t("connected");
    const other = OTHER[lang];
    langToggle.textContent = TOGGLE_LABEL[lang];
    langToggle.lang = other;
    langToggle.title = TEXT[other].switchTo;
    langToggle.hidden = !available.includes(other);
    setState(state);
  }

  // ---------------------------------------------------------------- state

  let state = "idle";
  function setState(next, label) {
    state = next;
    app.dataset.state = next;
    stateLabel.textContent = label || TEXT[lang][next] || "";
    const action = next === "speaking" ? "micStop" : next === "listening" ? "micDone" : "micTalk";
    mic.setAttribute("aria-label", introRunning ? t("introHint") : t(action));
  }

  // ------------------------------------------------------------------ API

  async function api(path, options = {}) {
    const headers = Object.assign({}, options.headers || {});
    if (token) headers["X-API-Token"] = token;
    const response = await fetch(path, Object.assign({}, options, { headers }));
    if (!response.ok) {
      const detail = await response.text().catch(() => "");
      throw new Error(`${response.status} ${detail.slice(0, 120)}`);
    }
    conn.className = "conn ok";
    return response;
  }

  // ------------------------------------------------------------- playback

  let audioCtx = null;
  let current = null; // { el, url }
  const queue = []; // pending { kind, src, text }
  // One audio element for every answer. Phones only allow sound that starts
  // from a tap, so it is "unlocked" once during the first tap (unlockAudio)
  // and reused afterwards; a fresh element per answer could be blocked.
  const player = new Audio();
  player.preload = "auto";
  let blockedBlob = null; // an answer the phone refused to play: played on the next tap

  /** A tiny silent WAV, played during the first tap to unlock audio on phones. */
  function silentWavUrl() {
    const n = 800;
    const v = new DataView(new ArrayBuffer(44 + n));
    const text = (offset, s) => { for (let i = 0; i < s.length; i++) v.setUint8(offset + i, s.charCodeAt(i)); };
    text(0, "RIFF"); v.setUint32(4, 36 + n, true); text(8, "WAVE");
    text(12, "fmt "); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
    v.setUint32(24, 8000, true); v.setUint32(28, 16000, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
    text(36, "data"); v.setUint32(40, n, true);
    return URL.createObjectURL(new Blob([v.buffer], { type: "audio/wav" }));
  }

  /** Must run synchronously inside a tap handler (before any await). */
  function unlockAudio() {
    if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    if (audioCtx.state === "suspended") audioCtx.resume().catch(() => {});
    player.src = silentWavUrl();
    player.play().catch(() => {});
  }

  function base64ToBlob(b64, type) {
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return new Blob([bytes], { type });
  }

  // A streamed answer in progress: its sentences arrive and play one by one.
  let streaming = false;
  let streamAbort = null;

  function stopSpeaking() {
    queue.length = 0;
    blockedBlob = null;
    if (streamAbort) {
      streamAbort.abort(); // the server stops generating the rest of the answer
      streamAbort = null;
    }
    if (current) {
      player.pause();
      URL.revokeObjectURL(current.url);
      current = null;
    }
    if (state === "speaking") setState("idle");
  }

  function playBlob(blob) {
    return new Promise((resolve) => {
      const url = URL.createObjectURL(blob);
      const el = player;
      const mine = { el, url };
      current = mine;
      const done = () => {
        el.onended = el.onerror = el.onpause = null;
        if (current === mine) {
          URL.revokeObjectURL(url);
          current = null;
        }
        resolve();
      };
      el.onended = done;
      el.onerror = done;
      el.onpause = done;
      el.src = url;
      setState("speaking");
      el.play().catch((err) => {
        if (err && err.name === "NotAllowedError") {
          // The phone blocked sound that did not start from a tap: ask for one.
          blockedBlob = blob;
          done();
          setState("idle", t("tapToHear"));
          return;
        }
        done();
      });
    });
  }

  /** Two soft tones announcing an alert. */
  function chime() {
    if (!audioCtx) return Promise.resolve();
    const t = audioCtx.currentTime;
    [660, 880].forEach((freq, i) => {
      const osc = audioCtx.createOscillator();
      const gain = audioCtx.createGain();
      osc.frequency.value = freq;
      gain.gain.setValueAtTime(0.0001, t + i * 0.22);
      gain.gain.exponentialRampToValueAtTime(0.25, t + i * 0.22 + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.0001, t + i * 0.22 + 0.2);
      osc.connect(gain).connect(audioCtx.destination);
      osc.start(t + i * 0.22);
      osc.stop(t + i * 0.22 + 0.22);
    });
    return new Promise((r) => setTimeout(r, 500));
  }

  let draining = false;
  async function drainQueue() {
    if (draining) return;
    draining = true;
    try {
      // While an answer streams in, "thinking" only means "waiting for the next sentence".
      while (queue.length && state !== "listening" && (state !== "thinking" || streaming)) {
        const item = queue.shift();
        let blob = item.blob;
        if (item.kind === "alert") {
          markReading(item.id);
          await chime();
          try {
            blob = await (await api(item.src)).blob();
          } catch {
            markReading(null);
            continue;
          }
        }
        await playBlob(blob);
        if (item.kind === "alert") markReading(null);
      }
    } finally {
      draining = false;
      if (state === "speaking" && !current) setState(streaming ? "thinking" : "idle");
    }
  }

  function say(b64) {
    queue.unshift({ kind: "reply", blob: base64ToBlob(b64, "audio/wav") });
    drainQueue();
  }

  /** Queue one streamed sentence: after earlier sentences, before any waiting alerts. */
  function queueReply(b64) {
    const item = { kind: "reply", blob: base64ToBlob(b64, "audio/wav") };
    const firstOther = queue.findIndex((q) => q.kind !== "reply");
    queue.splice(firstOther < 0 ? queue.length : firstOther, 0, item);
    drainQueue();
  }

  /** Resolves once nothing is playing or waiting to be played (at most 3 minutes). */
  function waitUntilQuiet() {
    const deadline = performance.now() + 180000;
    return new Promise((resolve) => {
      const check = () => {
        if ((!draining && !queue.length && !current) || performance.now() > deadline) resolve();
        else setTimeout(check, 200);
      };
      setTimeout(check, 200);
    });
  }

  // ------------------------------------------------------------ transcript

  function addLog(who, text, meta) {
    const li = document.createElement("li");
    const whoEl = document.createElement("span");
    whoEl.className = "who";
    whoEl.textContent = who;
    li.append(whoEl, document.createTextNode(text));
    if (meta) {
      const m = document.createElement("span");
      m.className = "meta";
      m.textContent = meta;
      li.append(m);
    }
    logList.append(li);
    while (logList.children.length > 40) logList.firstChild.remove();
    transcriptBox.scrollTop = transcriptBox.scrollHeight;
  }

  transcriptToggle.addEventListener("click", () => {
    const show = transcriptBox.hidden;
    transcriptBox.hidden = !show;
    transcriptToggle.setAttribute("aria-pressed", String(show));
  });

  // ---------------------------------------------------------- alert list

  const SEVERITY_ORDER = { critical: 0, warning: 1, info: 2 };

  /** Show every active alert as its own card (separate from the conversation). */
  function renderAlerts(alerts) {
    activeAlerts = alerts;
    alertsBox.hidden = false;
    alertsTitle.textContent = t("alertsTitle");
    if (alerts.length) {
      const count = document.createElement("span");
      count.className = "alerts-count";
      count.textContent = String(alerts.length);
      alertsTitle.append(count);
    }
    const reading = alertList.querySelector(".reading")?.dataset.id;
    alertList.replaceChildren(...[...alerts]
      .sort((a, b) => SEVERITY_ORDER[a.severity] - SEVERITY_ORDER[b.severity] || a.seq - b.seq)
      .map((alert) => {
        const li = document.createElement("li");
        li.className = `alert-card sev-${alert.severity}`;
        li.dataset.id = alert.id;
        li.classList.toggle("reading", alert.id === reading);
        const badge = document.createElement("span");
        badge.className = "alert-badge";
        badge.textContent = t(alert.severity) || alert.severity;
        const text = document.createElement("p");
        text.textContent = alert.text;
        li.append(badge, text);
        return li;
      }));
    alertsEmpty.hidden = alerts.length > 0;
    alertsEmpty.textContent = t("allClear");
  }

  /** Highlight the card whose alert is being read out (null: none). */
  function markReading(id) {
    alertList.querySelectorAll(".alert-card").forEach((card) => {
      card.classList.toggle("reading", card.dataset.id === id);
      if (card.dataset.id === id) card.scrollIntoView({ block: "nearest", behavior: "smooth" });
    });
  }

  // ------------------------------------------------------------- recording

  let stream = null;
  let recorder = null;
  let chunks = [];
  let recordStart = 0;
  let recordTimer = null;
  let levelRaf = null;
  let analyser = null;
  let heardSpeech = false; // did the farmer actually say something?
  let cancelled = false; // recording ended with no speech: do not send it

  function pickMimeType() {
    const types = ["audio/webm;codecs=opus", "audio/ogg;codecs=opus", "audio/webm", "audio/mp4"];
    return types.find((t) => window.MediaRecorder && MediaRecorder.isTypeSupported(t)) || "";
  }

  /**
   * Animate the button with the microphone level and end the recording on silence.
   *
   * The background noise level is learned from the quiet moments, so speech
   * is "clearly louder than the room". After the farmer has spoken and then
   * been quiet for SILENCE_MS, listening stops by itself.
   */
  function trackLevel() {
    const data = new Uint8Array(analyser.fftSize);
    let noise = 0.01;
    let speechMs = 0;
    let lastLoud = performance.now();
    let last = performance.now();
    const tick = () => {
      const now = performance.now();
      const dt = now - last;
      last = now;
      analyser.getByteTimeDomainData(data);
      let sum = 0;
      for (const v of data) sum += (v - 128) * (v - 128);
      const rms = Math.sqrt(sum / data.length) / 128;
      mic.style.setProperty("--level", Math.min(1, rms * 4).toFixed(3));

      const loud = rms > Math.max(0.03, noise * 3);
      if (loud) {
        speechMs += dt;
        lastLoud = now;
        if (speechMs >= MIN_SPEECH_MS) heardSpeech = true;
      } else {
        noise = noise * 0.95 + rms * 0.05; // follow the room's background level
      }
      if (heardSpeech && now - lastLoud > SILENCE_MS) { stopRecording(); return; }
      if (!heardSpeech && now - recordStart > NO_SPEECH_MS) {
        cancelled = true;
        stopRecording();
        return;
      }
      levelRaf = requestAnimationFrame(tick);
    };
    tick();
  }

  /** A short rising tone: "I am listening now". */
  function listenTone() {
    if (!audioCtx) return Promise.resolve();
    const t0 = audioCtx.currentTime;
    const osc = audioCtx.createOscillator();
    const gain = audioCtx.createGain();
    osc.frequency.setValueAtTime(520, t0);
    osc.frequency.exponentialRampToValueAtTime(880, t0 + 0.12);
    gain.gain.setValueAtTime(0.0001, t0);
    gain.gain.exponentialRampToValueAtTime(0.2, t0 + 0.02);
    gain.gain.exponentialRampToValueAtTime(0.0001, t0 + 0.15);
    osc.connect(gain).connect(audioCtx.destination);
    osc.start(t0);
    osc.stop(t0 + 0.16);
    return new Promise((r) => setTimeout(r, 180));
  }

  let micSource = null;

  /**
   * Switch the microphone on only while the farmer speaks. On Android, an
   * open microphone puts Chrome in "call" mode and answers play quietly
   * through the earpiece; closing it sends them to the loudspeaker again.
   */
  async function openMic() {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
    if (analyser) {
      micSource = audioCtx.createMediaStreamSource(stream);
      micSource.connect(analyser);
    }
  }

  function closeMic() {
    if (micSource) { micSource.disconnect(); micSource = null; }
    if (stream) { stream.getTracks().forEach((track) => track.stop()); stream = null; }
  }

  let starting = false;
  async function startRecording() {
    if (recorder || starting) return;
    stopSpeaking();
    starting = true;
    setState("listening");
    // Ask for the microphone right away, inside the tap: iPhones refuse a
    // microphone request that comes later (for example after the tone).
    const micReady = openMic();
    await listenTone(); // recording starts after the tone, so it is not recorded
    try {
      await micReady;
    } catch (err) {
      starting = false;
      setState("idle", err.name === "NotAllowedError" ? t("micDenied") : String(err.message || err));
      return;
    }
    starting = false;
    chunks = [];
    heardSpeech = false;
    cancelled = false;
    const mimeType = pickMimeType();
    recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
    recorder.ondataavailable = (e) => { if (e.data.size) chunks.push(e.data); };
    recorder.onstop = onRecordingStopped;
    recorder.start();
    recordStart = performance.now();
    recordTimer = setTimeout(stopRecording, MAX_RECORD_MS);
    setState("listening");
    if (analyser) trackLevel();
  }

  function stopRecording() {
    if (!recorder || recorder.state === "inactive") return;
    clearTimeout(recordTimer);
    cancelAnimationFrame(levelRaf);
    mic.style.setProperty("--level", "0");
    recorder.stop();
  }

  async function onRecordingStopped() {
    const type = recorder.mimeType || "audio/webm";
    recorder = null;
    closeMic();
    const duration = performance.now() - recordStart;
    if (cancelled) {
      setState("idle", t("noSpeech"));
      return;
    }
    if (duration < MIN_RECORD_MS) {
      setState("idle", t("holdLonger"));
      return;
    }
    const blob = new Blob(chunks, { type });
    const ext = type.includes("ogg") ? "ogg" : type.includes("mp4") ? "m4a" : "webm";
    const form = new FormData();
    form.append("audio", blob, `speech.${ext}`);
    form.append("session_id", sessionId);
    form.append("lang", lang);
    setState("thinking");
    const controller = new AbortController();
    streamAbort = controller;
    streaming = true;
    try {
      // The answer streams in as one JSON event per line; each sentence plays as soon as it arrives.
      const response = await api("/api/converse/stream", { method: "POST", body: form, signal: controller.signal });
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let pending = "";
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        pending += decoder.decode(value, { stream: true });
        let newline;
        while ((newline = pending.indexOf("\n")) >= 0) {
          const line = pending.slice(0, newline).trim();
          pending = pending.slice(newline + 1);
          if (line) handleTurnEvent(JSON.parse(line));
        }
      }
    } catch (err) {
      if (err.name !== "AbortError") { // AbortError: the farmer tapped to interrupt
        conn.className = "conn bad";
        setState("idle", t("offline"));
        foot.textContent = String(err.message || err);
      }
    } finally {
      streaming = false;
      if (streamAbort === controller) streamAbort = null;
      if (state === "thinking" && !current && !queue.length) setState("idle");
    }
  }

  function handleTurnEvent(event) {
    if (event.type === "transcript") {
      if (event.text) addLog(t("you"), event.text);
    } else if (event.type === "status" && event.status === "searching") {
      if (state === "thinking") stateLabel.textContent = t("searching");
    } else if (event.type === "audio") {
      queueReply(event.audio_wav_b64);
    } else if (event.type === "done") {
      const tm = event.timings || {};
      // ⚡ time to the first spoken word; the web search time and websites when the internet was used.
      const first = tm.first_audio_s !== undefined ? `⚡ ${tm.first_audio_s}s · ` : "";
      const searched = tm.search_s !== undefined ? ` · 🌐 Web ${tm.search_s}s` : "";
      const sources = (event.sources || []).length ? ` · ${event.sources.slice(0, 3).join(", ")}` : "";
      // 🛡 marks a guardrail: offensive, explicit, self_harm (helplines given), reply_blocked or dose.
      const guard = event.moderation ? ` · 🛡 ${event.moderation}` : "";
      addLog(t("saathi"), event.reply,
        `${first}STT ${tm.stt_s ?? "-"}s · LLM ${tm.llm_s ?? "-"}s${searched} · TTS ${tm.tts_s ?? "-"}s${sources}${guard}` +
        (event.error ? ` · ${event.error}` : ""));
    } else if (event.type === "error") {
      throw new Error(event.error);
    }
  }

  /**
   * Tap-to-talk. One tap starts listening; listening ends by itself when the
   * farmer stops talking. A second tap ends it early, and a tap while the
   * assistant is speaking stops the answer.
   */
  function onMicTap() {
    if (mic.disabled || introRunning) return;
    if (blockedBlob) {
      // This tap lets the phone play the answer it blocked before.
      const blob = blockedBlob;
      blockedBlob = null;
      unlockAudio();
      queue.unshift({ kind: "reply", blob });
      drainQueue();
      return;
    }
    if (state === "idle") unlockAudio(); // keep audio allowed on every tap
    if (streaming) {
      // Tap while an answer is still coming: stop it (speech and generation).
      stopSpeaking();
      setState("idle");
      return;
    }
    if (state === "speaking") stopSpeaking();
    else if (state === "listening") stopRecording();
    else if (state === "idle") startRecording();
    // While "thinking", taps are ignored until the answer arrives.
  }
  mic.addEventListener("click", onMicTap); // also fires for Enter and Space on the button
  mic.addEventListener("contextmenu", (e) => e.preventDefault());

  // The space bar works like the button on a laptop, wherever the focus is.
  document.addEventListener("keydown", (e) => {
    if (e.code !== "Space" || e.repeat || mic.disabled) return;
    if (e.target === mic || e.target.closest?.("button")) return; // the button's own click handles it
    e.preventDefault();
    onMicTap();
  });

  // ---------------------------------------------------------------- alerts

  /**
   * Refresh the alert list and queue alerts to be spoken.
   *
   * readAll (the intro): every warning and urgent alert is read out; info
   * items are only listed. Otherwise only alerts that are new since the last
   * check are read out.
   */
  async function loadAlerts({ readAll = false } = {}) {
    try {
      const data = await (await api(`/api/alerts?after=0&lang=${lang}`)).json();
      renderAlerts(data.alerts);
      const toRead = readAll
        ? data.alerts.filter((a) => a.severity !== "info")
        : data.alerts.filter((a) => a.seq > lastAlertSeq);
      lastAlertSeq = Math.max(lastAlertSeq, data.latest_seq || 0);
      [...toRead]
        .sort((a, b) => SEVERITY_ORDER[a.severity] - SEVERITY_ORDER[b.severity] || a.seq - b.seq)
        .forEach((alert) => queue.push({
          kind: "alert",
          id: alert.id,
          src: `/api/alerts/${encodeURIComponent(alert.id)}/audio?lang=${lang}`,
        }));
      drainQueue();
    } catch {
      conn.className = "conn bad";
    }
  }

  /**
   * Greeting, then every alert read out. The farmer cannot stop or talk over
   * it; the button unlocks when the last alert has been spoken.
   */
  async function intro() {
    introRunning = true;
    app.classList.add("intro");
    mic.disabled = true;
    langToggle.disabled = true;
    hint.textContent = t("introHint");
    try {
      await greet();
      await loadAlerts({ readAll: true });
      await waitUntilQuiet();
    } finally {
      introRunning = false;
      app.classList.remove("intro");
      mic.disabled = false;
      langToggle.disabled = false;
      hint.textContent = t("hint");
      setState("idle");
    }
  }

  async function refreshHealth() {
    try {
      const h = await (await api("/api/health")).json();
      if (Array.isArray(h.languages) && h.languages.length) available = h.languages;
      const source = h.data_source === "chain" ? t("chain") : h.data_source === "demo" ? t("demo") : t("loading");
      foot.textContent = `${source}${h.last_error ? " · " + t("dataError") : ""}`;
    } catch (err) {
      conn.className = "conn bad";
      foot.textContent = String(err.message || err);
    }
  }

  async function greet() {
    setState("thinking", t("hello"));
    try {
      const url = `/api/greeting?session_id=${encodeURIComponent(sessionId)}&lang=${lang}`;
      const greeting = await (await api(url)).json();
      addLog(t("saathi"), greeting.reply);
      setState("idle");
      say(greeting.audio_wav_b64);
    } catch (err) {
      setState("idle", t("offline"));
      foot.textContent = String(err.message || err);
    }
  }

  function setLanguage(next) {
    lang = next;
    store.set("ks_lang", next);
    applyLanguage();
  }

  // Switching language: greet again and read the alerts out in the new language.
  langToggle.addEventListener("click", async () => {
    if (introRunning || state === "listening" || state === "thinking") return;
    stopSpeaking();
    setLanguage(OTHER[lang]);
    await refreshHealth();
    await intro();
  });

  // ----------------------------------------------------------------- start

  const startButtons = document.querySelectorAll(".start-btn[data-lang]");
  startButtons.forEach((b) => b.classList.toggle("remembered", !!store.get("ks_lang") && b.dataset.lang === lang));
  startButtons.forEach((btn) => btn.addEventListener("click", () => start(btn.dataset.lang)));

  async function start(chosen) {
    const note = $("startNote");
    setLanguage(chosen);
    startButtons.forEach((b) => { b.disabled = true; });
    // Phones only allow sound that starts from a tap: unlock it now, before any await.
    unlockAudio();
    try {
      if (!navigator.mediaDevices || !window.MediaRecorder) {
        throw new Error(t("noMic"));
      }
      analyser = audioCtx.createAnalyser();
      analyser.fftSize = 512;
      // Ask for microphone permission now, then switch the mic off until the farmer speaks.
      await openMic();
      closeMic();
    } catch (err) {
      startButtons.forEach((b) => { b.disabled = false; });
      note.textContent = err.name === "NotAllowedError" ? t("micDenied") : String(err.message || err);
      return;
    }
    $("start").hidden = true;
    setState("thinking", t("hello"));
    await refreshHealth();
    let fallbackNote = "";
    if (!available.includes(lang)) {
      fallbackNote = t("notInstalled");
      setLanguage(available[0]);
    }
    if (fallbackNote) foot.textContent = fallbackNote;
    await intro();
    // Later, new alerts are added to the list and read out (these can be stopped).
    setInterval(() => { if (!introRunning) loadAlerts(); }, ALERT_POLL_MS);
    setInterval(refreshHealth, 60000);
  }

  applyLanguage();
  langToggle.hidden = true; // shown once the app has started
})();
