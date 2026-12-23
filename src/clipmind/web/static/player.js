// Video page: hls.js player with custom controls (chapters on the timeline, sprite preview,
// quality, captions, speed), transcript synced with playback, chapters, quiz, in-video
// semantic search, streamed chat (SSE over fetch) and live pipeline progress (EventSource).
(function () {
  "use strict";
  const { api, toast, formatTs, hydrate, csrf } = window.ClipMind;
  const dataEl = document.getElementById("video-data");
  if (!dataEl) return;
  const data = JSON.parse(dataEl.textContent);
  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
  const escapeHtml = (s) => s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

  // ---------------------------------------------------------------- live pipeline progress
  const ICONS = {
    pending: ["·", "bg-slate-100 text-slate-400 dark:bg-slate-800"],
    queued: ["…", "bg-slate-100 text-slate-500 dark:bg-slate-800 dark:text-slate-300"],
    running: ["▶", "bg-brand-100 text-brand-700 animate-pulse dark:bg-brand-950 dark:text-brand-300"],
    retrying: ["↻", "bg-amber-100 text-amber-700 dark:bg-amber-950 dark:text-amber-300"],
    succeeded: ["✓", "bg-emerald-100 text-emerald-700 dark:bg-emerald-950 dark:text-emerald-300"],
    failed: ["✕", "bg-rose-100 text-rose-700 dark:bg-rose-950 dark:text-rose-300"],
    skipped: ["–", "bg-slate-100 text-slate-400 dark:bg-slate-800"],
  };
  const STATUS_TEXT = { pending: "Oczekuje", queued: "W kolejce", running: "W toku", retrying: "Ponawianie", succeeded: "Gotowe", failed: "Błąd", skipped: "Pominięto" };

  function renderStep(row, payload) {
    const status = payload.status || row.dataset.status;
    row.dataset.status = status;
    const [icon, cls] = ICONS[status] || ICONS.pending;
    const iconEl = $(".step-icon", row);
    iconEl.textContent = icon;
    iconEl.className = `step-icon flex h-7 w-7 shrink-0 items-center justify-center rounded-full text-xs font-bold ${cls}`;
    if (payload.status) {
      let text = STATUS_TEXT[status];
      if (payload.attempts > 1) text += ` · próba ${payload.attempts}/${payload.max_attempts}`;
      if (status === "running" && payload.progress > 0) text += ` · ${Math.round(payload.progress * 100)}%`;
      $(".step-status", row).textContent = text;
      const progress = status === "succeeded" || status === "skipped" ? 1 : payload.progress || 0;
      $(".step-bar", row).style.width = `${Math.round(progress * 100)}%`;
      $(".step-bar", row).classList.toggle("bg-rose-500", status === "failed");
      $(".step-message", row).textContent = payload.error && status !== "succeeded" ? payload.error : payload.message || "";
      const retry = $(".step-retry", row);
      if (retry) retry.hidden = status !== "failed";
    }
  }

  $$("[data-step]").forEach((row) => renderStep(row, {}));
  if (data.events && !data.ready) {
    const source = new EventSource(data.events);
    source.addEventListener("step", (e) => {
      const payload = JSON.parse(e.data);
      const row = $(`[data-step="${payload.step}"]`);
      if (row) renderStep(row, payload);
      if (payload.step === "transcode" && payload.status === "succeeded") window.location.reload();
    });
    source.addEventListener("video", (e) => {
      const payload = JSON.parse(e.data);
      if (payload.status === "ready" || payload.status === "failed") {
        source.close();
        window.location.reload();
      }
    });
    source.onerror = () => { const dot = $("[data-live-dot]"); if (dot) dot.textContent = "łączenie…"; };
  }
  $$("[data-retry]").forEach((button) =>
    button.addEventListener("click", async () => {
      button.disabled = true;
      try {
        await api(`/api/videos/${data.id}/steps/${button.dataset.retry}/retry`, { method: "POST" });
        window.location.reload();
      } catch (e) { toast(e.message, "error"); button.disabled = false; }
    })
  );

  // ---------------------------------------------------------------- owner actions
  const shareBtn = $("[data-share]");
  if (shareBtn) {
    shareBtn.addEventListener("click", async () => {
      try {
        let url = shareBtn.dataset.shareUrl;
        if (!url) {
          url = (await api(`/api/videos/${data.id}/share`, { method: "POST" })).url;
          shareBtn.dataset.shareUrl = url;
          shareBtn.textContent = "Link udostępniania";
        }
        await navigator.clipboard.writeText(url).then(() => toast("Skopiowano link do schowka."), () => window.prompt("Link do filmu:", url));
      } catch (e) { toast(e.message, "error"); }
    });
  }
  const deleteBtn = $("[data-delete]");
  if (deleteBtn) {
    deleteBtn.addEventListener("click", async () => {
      if (!window.confirm("Usunąć film razem z transkrypcją? Tej operacji nie można cofnąć.")) return;
      try { await api(`/api/videos/${data.id}`, { method: "DELETE" }); window.location.href = "/library"; }
      catch (e) { toast(e.message, "error"); }
    });
  }

  if (!data.ready) return;

  // ---------------------------------------------------------------- player
  const player = $("#player");
  const video = $("#video");
  const chapters = data.chapters.length ? data.chapters : [{ start: 0, title: "" }];
  const duration = () => (isFinite(video.duration) && video.duration > 0 ? video.duration : data.duration);
  let hls = null;

  function seek(t, play = true) {
    video.currentTime = Math.max(0, Math.min(t, duration() - 0.1));
    if (play) video.play().catch(() => {});
    player.focus({ preventScroll: true });
    if (window.innerWidth < 1024) player.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  if (window.Hls && window.Hls.isSupported()) {
    hls = new window.Hls({ capLevelToPlayerSize: true, maxBufferLength: 30 });
    hls.loadSource(data.hls);
    hls.attachMedia(video);
    hls.on(window.Hls.Events.MANIFEST_PARSED, buildQualityMenu);
    hls.on(window.Hls.Events.LEVEL_SWITCHED, updateQualityLabel);
    hls.on(window.Hls.Events.ERROR, (_e, info) => {
      if (!info.fatal) return;
      if (info.type === window.Hls.ErrorTypes.NETWORK_ERROR) hls.startLoad();
      else if (info.type === window.Hls.ErrorTypes.MEDIA_ERROR) hls.recoverMediaError();
      else toast("Nie udało się odtworzyć filmu.", "error");
    });
  } else if (video.canPlayType("application/vnd.apple.mpegurl")) {
    video.src = data.hls; // Safari: native HLS (quality chosen by the browser)
    $("[data-quality-btn]").hidden = true;
  }
  if (data.start) video.addEventListener("loadedmetadata", () => { video.currentTime = data.start; }, { once: true });

  // Timeline with one segment per chapter.
  const track = $("[data-track]");
  const timeline = $("[data-timeline]");
  const chapterEls = chapters.map((c, i) => {
    const end = i + 1 < chapters.length ? chapters[i + 1].start : data.duration;
    const el = document.createElement("div");
    el.className = "chapter";
    el.style.flex = `${Math.max(0.5, end - c.start)} 1 0`;
    el.innerHTML = '<div class="buf"></div><div class="fill"></div>';
    track.appendChild(el);
    return { el, start: c.start, end, title: c.title };
  });

  function paintTimeline() {
    const t = video.currentTime;
    let buffered = 0;
    for (let i = 0; i < video.buffered.length; i++) if (video.buffered.start(i) <= t + 0.5) buffered = Math.max(buffered, video.buffered.end(i));
    chapterEls.forEach((c) => {
      const span = c.end - c.start || 1;
      c.el.querySelector(".fill").style.width = `${Math.max(0, Math.min(1, (t - c.start) / span)) * 100}%`;
      c.el.querySelector(".buf").style.width = `${Math.max(0, Math.min(1, (buffered - c.start) / span)) * 100}%`;
    });
    $("[data-thumb]").style.left = `${(t / duration()) * 100}%`;
    timeline.setAttribute("aria-valuenow", Math.floor(t));
    timeline.setAttribute("aria-valuetext", formatTs(t));
    $("[data-time]").textContent = `${formatTs(t)} / ${formatTs(duration())}`;
    const current = chapterAt(t);
    $("[data-current-chapter]").textContent = current && current.title ? `· ${current.title}` : "";
  }
  const chapterAt = (t) => chapterEls.slice().reverse().find((c) => t >= c.start);

  function timeFromEvent(e) {
    const rect = track.getBoundingClientRect();
    const x = Math.max(0, Math.min(rect.width, (e.touches ? e.touches[0].clientX : e.clientX) - rect.left));
    return { t: (x / rect.width) * duration(), x };
  }

  const preview = $("[data-preview]");
  const frame = $("[data-preview-frame]");
  if (data.sprite) frame.style.backgroundImage = `url("${data.sprite.url}")`;
  else frame.hidden = true;

  function spritePos(t) {
    const s = data.sprite;
    const index = Math.min(Math.floor(t / s.interval), s.count - 1);
    return [(index % s.cols) * s.tile_w, Math.floor(index / s.cols) * s.tile_h];
  }

  function showPreview(e) {
    const { t, x } = timeFromEvent(e);
    preview.hidden = false;
    const width = track.getBoundingClientRect().width;
    preview.style.left = `${Math.max(85, Math.min(width - 85, x))}px`;
    if (data.sprite) { const [px, py] = spritePos(t); frame.style.backgroundPosition = `-${px}px -${py}px`; }
    const c = chapterAt(t);
    $("[data-preview-chapter]").textContent = c && c.title ? c.title : "";
    $("[data-preview-time]").textContent = formatTs(t);
  }

  let dragging = false;
  timeline.addEventListener("pointerdown", (e) => { dragging = true; timeline.classList.add("dragging"); timeline.setPointerCapture(e.pointerId); seek(timeFromEvent(e).t, !video.paused); });
  timeline.addEventListener("pointermove", (e) => { showPreview(e); if (dragging) video.currentTime = timeFromEvent(e).t; });
  timeline.addEventListener("pointerup", () => { dragging = false; timeline.classList.remove("dragging"); });
  timeline.addEventListener("pointerleave", () => { if (!dragging) preview.hidden = true; });
  timeline.addEventListener("keydown", (e) => {
    if (e.key === "ArrowRight") { video.currentTime += 5; e.preventDefault(); }
    if (e.key === "ArrowLeft") { video.currentTime -= 5; e.preventDefault(); }
  });

  // Buttons
  const togglePlay = () => (video.paused ? video.play().catch(() => {}) : video.pause());
  $("[data-play]").addEventListener("click", togglePlay);
  $("[data-big-play]").addEventListener("click", togglePlay);
  video.addEventListener("click", togglePlay);
  video.addEventListener("play", () => { $("[data-icon-play]").hidden = true; $("[data-icon-pause]").hidden = false; $("[data-big-play]").hidden = true; });
  video.addEventListener("pause", () => { $("[data-icon-play]").hidden = false; $("[data-icon-pause]").hidden = true; });
  video.addEventListener("timeupdate", () => { paintTimeline(); syncTranscript(); });
  video.addEventListener("progress", paintTimeline);
  video.addEventListener("loadedmetadata", paintTimeline);
  $("[data-back]").addEventListener("click", () => { video.currentTime -= 10; });
  $("[data-forward]").addEventListener("click", () => { video.currentTime += 10; });
  const volume = $("[data-volume]");
  $("[data-mute]").addEventListener("click", () => { video.muted = !video.muted; });
  volume.addEventListener("input", () => { video.volume = parseFloat(volume.value); video.muted = video.volume === 0; });
  video.addEventListener("volumechange", () => { $("[data-waves]").style.opacity = video.muted ? "0.2" : "1"; volume.value = video.muted ? 0 : video.volume; });
  $("[data-fullscreen]").addEventListener("click", () => (document.fullscreenElement ? document.exitFullscreen() : player.requestFullscreen?.()));

  // Captions (WebVTT generated from the transcript)
  const ccBtn = $("[data-cc]");
  const setCaptions = (on) => {
    if (video.textTracks[0]) video.textTracks[0].mode = on ? "showing" : "hidden";
    ccBtn.setAttribute("aria-pressed", String(on));
    ccBtn.classList.toggle("text-brand-300", on);
  };
  setCaptions(false);
  ccBtn.addEventListener("click", () => setCaptions(ccBtn.getAttribute("aria-pressed") !== "true"));

  // Menus: speed and quality
  function menu(button, panel) {
    button.addEventListener("click", (e) => { e.stopPropagation(); const open = panel.hidden; $$(".ctrl-menu").forEach((m) => (m.hidden = true)); panel.hidden = !open; });
  }
  document.addEventListener("click", () => $$(".ctrl-menu").forEach((m) => (m.hidden = true)));
  menu($("[data-speed-btn]"), $("[data-speed-menu]"));
  $$("[data-speed]").forEach((b) => b.addEventListener("click", () => {
    video.playbackRate = parseFloat(b.dataset.speed);
    $("[data-speed-btn]").textContent = `${b.dataset.speed}×`;
    $$("[data-speed]").forEach((x) => x.setAttribute("aria-checked", String(x === b)));
  }));
  menu($("[data-quality-btn]"), $("[data-quality-menu]"));

  function buildQualityMenu() {
    const panel = $("[data-quality-menu]");
    panel.innerHTML = "";
    const add = (label, level) => {
      const b = document.createElement("button");
      b.type = "button";
      b.setAttribute("role", "menuitemradio");
      b.dataset.level = level;
      b.textContent = label;
      b.addEventListener("click", () => { hls.currentLevel = level; markQuality(level); updateQualityLabel(); });
      panel.appendChild(b);
    };
    add("Auto", -1);
    hls.levels.map((l, i) => ({ l, i })).sort((a, b) => b.l.height - a.l.height)
      .forEach(({ l, i }) => add(`${Math.min(l.height, l.width)}p`, i));
    markQuality(-1);
  }
  function markQuality(level) { $$("[data-level]").forEach((b) => b.setAttribute("aria-checked", String(parseInt(b.dataset.level, 10) === level))); }
  function updateQualityLabel() {
    if (!hls) return;
    const level = hls.levels[hls.currentLevel] || hls.levels[hls.loadLevel];
    const name = level ? `${Math.min(level.height, level.width)}p` : "";
    $("[data-quality-label]").textContent = hls.autoLevelEnabled ? `Auto${name ? " · " + name : ""}` : name;
  }

  // Keyboard shortcuts (not while typing)
  document.addEventListener("keydown", (e) => {
    if (e.target.closest("input, textarea, select, [contenteditable]") || e.metaKey || e.ctrlKey || e.altKey) return;
    const key = e.key.toLowerCase();
    if (key === " " || key === "k") { e.preventDefault(); togglePlay(); }
    else if (key === "j") video.currentTime -= 10;
    else if (key === "l") video.currentTime += 10;
    else if (key === "m") video.muted = !video.muted;
    else if (key === "f") $("[data-fullscreen]").click();
    else if (key === "c") ccBtn.click();
  });

  // Hide controls while playing without mouse movement
  let idleTimer = null;
  const wake = () => { player.classList.remove("idle"); clearTimeout(idleTimer); idleTimer = setTimeout(() => { if (!video.paused) player.classList.add("idle"); }, 2500); };
  ["mousemove", "touchstart", "keydown"].forEach((t) => player.addEventListener(t, wake));
  video.addEventListener("pause", () => player.classList.remove("idle"));

  // ---------------------------------------------------------------- tabs
  $$("[data-tab]").forEach((tab) => tab.addEventListener("click", () => {
    $$("[data-tab]").forEach((t) => t.setAttribute("aria-selected", String(t === tab)));
    $$("[data-panel]").forEach((p) => (p.hidden = p.dataset.panel !== tab.dataset.tab));
    if (tab.dataset.tab === "chat") $("#chat-q").focus();
  }));

  // ---------------------------------------------------------------- transcript
  const transcript = $("[data-transcript]");
  const follow = $("[data-follow]");
  const segEls = data.segments.map((s) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "seg";
    b.innerHTML = `<span class="w-11 shrink-0 pt-0.5 font-mono text-[11px] text-brand-600 dark:text-brand-400">${formatTs(s.start)}</span><span>${escapeHtml(s.text)}</span>`;
    b.addEventListener("click", () => seek(s.start));
    transcript.appendChild(b);
    return { el: b, start: s.start, end: s.end, text: s.text.toLowerCase() };
  });
  if (!segEls.length) transcript.innerHTML = '<p class="p-3 text-sm text-slate-500">Brak transkrypcji (film bez mowy albo bez ścieżki dźwiękowej).</p>';
  let activeSeg = null;
  let userScrolledAt = 0;
  transcript.addEventListener("wheel", () => { userScrolledAt = Date.now(); }, { passive: true });
  transcript.addEventListener("touchmove", () => { userScrolledAt = Date.now(); }, { passive: true });

  function syncTranscript() {
    const t = video.currentTime;
    const seg = segEls.find((s) => t >= s.start && t < s.end) || null;
    if (seg === activeSeg) return;
    if (activeSeg) activeSeg.el.classList.remove("is-active");
    activeSeg = seg;
    if (!seg) return;
    seg.el.classList.add("is-active");
    if (follow.checked && Date.now() - userScrolledAt > 4000 && !transcript.closest("[hidden]")) {
      transcript.scrollTo({ top: seg.el.offsetTop - transcript.clientHeight / 3, behavior: "smooth" });
    }
  }
  $("[data-transcript-filter]").addEventListener("input", (e) => {
    const q = e.target.value.trim().toLowerCase();
    segEls.forEach((s) => (s.el.hidden = q && !s.text.includes(q)));
  });

  // ---------------------------------------------------------------- chapters
  const chapterList = $("[data-chapters]");
  data.chapters.forEach((c) => {
    const li = document.createElement("li");
    const tile = data.sprite ? '<span class="frame-tile h-[45px] w-20 shrink-0 rounded-md" data-ch-tile></span>' : "";
    li.innerHTML = `<button type="button" class="seg items-center">${tile}<span class="ts-link">${formatTs(c.start)}</span><span class="font-medium">${escapeHtml(c.title)}</span></button>`;
    li.querySelector("button").addEventListener("click", () => seek(c.start));
    if (data.sprite) {
      const el = li.querySelector("[data-ch-tile]");
      const [px, py] = spritePos(c.start);
      el.style.backgroundImage = `url("${data.sprite.url}")`;
      el.style.backgroundPosition = `-${px / 2}px -${py / 2}px`;
      el.style.backgroundSize = `${(data.sprite.cols * data.sprite.tile_w) / 2}px auto`;
    }
    chapterList.appendChild(li);
  });
  if (!data.chapters.length) chapterList.innerHTML = '<li class="text-sm text-slate-500">Brak rozdziałów.</li>';

  // Key moments: sprite tiles
  $$("[data-tile-at]").forEach((el) => {
    if (!data.sprite) return;
    const [px, py] = spritePos(parseFloat(el.dataset.tileAt));
    el.style.backgroundImage = `url("${data.sprite.url}")`;
    el.style.backgroundSize = `${(data.sprite.cols * data.sprite.tile_w * 0.6)}px auto`;
    el.style.backgroundPosition = `-${px * 0.6}px -${py * 0.6}px`;
  });
  $$("[data-seek]").forEach((el) => el.addEventListener("click", () => seek(parseFloat(el.dataset.seek))));

  // ---------------------------------------------------------------- quiz
  const quizBox = $("[data-quiz]");
  data.quiz.forEach((q, qi) => {
    const card = document.createElement("div");
    card.className = "rounded-xl border border-slate-200 p-3 dark:border-slate-800";
    card.innerHTML = `<p class="text-sm font-semibold">${qi + 1}. ${escapeHtml(q.question)}</p><div class="mt-2 space-y-1.5" data-options></div><div class="mt-2 hidden text-xs" data-feedback></div>`;
    const options = card.querySelector("[data-options]");
    q.options.forEach((option, oi) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "block w-full rounded-lg border border-slate-200 px-3 py-1.5 text-left text-sm hover:border-brand-300 dark:border-slate-700";
      b.textContent = option;
      b.addEventListener("click", () => {
        const ok = oi === q.answer_index;
        options.querySelectorAll("button").forEach((x, xi) => {
          x.disabled = true;
          if (xi === q.answer_index) x.classList.add("border-emerald-500", "bg-emerald-50", "dark:bg-emerald-950");
        });
        if (!ok) b.classList.add("border-rose-500", "bg-rose-50", "dark:bg-rose-950");
        const fb = card.querySelector("[data-feedback]");
        fb.classList.remove("hidden");
        fb.innerHTML = `<span class="font-semibold ${ok ? "text-emerald-700 dark:text-emerald-400" : "text-rose-700 dark:text-rose-400"}">${ok ? "Dobrze!" : "Nie tym razem."}</span> ${escapeHtml(q.explanation || "")}`;
        if (q.time != null) {
          const jump = document.createElement("button");
          jump.type = "button";
          jump.className = "ts-link ml-1";
          jump.textContent = `▶ ${formatTs(q.time)}`;
          jump.addEventListener("click", () => seek(q.time));
          fb.appendChild(jump);
        }
      });
      options.appendChild(b);
    });
    quizBox.appendChild(card);
  });
  if (!data.quiz.length) quizBox.innerHTML = '<p class="text-sm text-slate-500">Quiz nie jest dostępny dla tego filmu.</p>';

  // ---------------------------------------------------------------- in-video semantic search
  const searchForm = $("[data-search-form]");
  const searchResults = $("[data-search-results]");
  searchForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const q = new FormData(searchForm).get("q");
    searchResults.innerHTML = '<div class="skeleton h-16"></div><div class="skeleton h-16"></div>';
    try {
      const result = await api(`${data.search}&q=${encodeURIComponent(q)}`);
      searchResults.innerHTML = "";
      if (!result.results.length) searchResults.innerHTML = '<p class="text-sm text-slate-500">Brak trafień. Spróbuj innymi słowami.</p>';
      result.results.forEach((r) => {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "card flex w-full gap-3 p-2.5 text-left hover:border-brand-300 dark:hover:border-brand-700";
        b.innerHTML = `${data.sprite ? '<span class="frame-tile h-[45px] w-20 shrink-0 rounded-md"></span>' : ""}<span class="min-w-0"><span class="ts-link">▶ ${r.label}</span> <span class="text-[11px] text-slate-500">${Math.round(r.score * 100)}%</span><span class="mt-1 line-clamp-2 block text-xs text-slate-600 dark:text-slate-300">${escapeHtml(r.text)}</span></span>`;
        if (data.sprite) {
          const tile = b.querySelector(".frame-tile");
          const [px, py] = spritePos(r.start);
          tile.style.backgroundImage = `url("${data.sprite.url}")`;
          tile.style.backgroundSize = `${(data.sprite.cols * data.sprite.tile_w) / 2}px auto`;
          tile.style.backgroundPosition = `-${px / 2}px -${py / 2}px`;
        }
        b.addEventListener("click", () => seek(r.start));
        searchResults.appendChild(b);
      });
    } catch (err) { searchResults.innerHTML = `<p class="text-sm text-rose-600">${escapeHtml(err.message)}</p>`; }
  });

  // ---------------------------------------------------------------- chat (SSE over fetch)
  const chatLog = $("[data-chat-log]");
  const chatForm = $("[data-chat-form]");
  const history = [];
  const agentMode = $("[data-chat-agent]");
  const TS = /\[(?:(\d{1,2}):)?(\d{1,2}):(\d{2})\]/g;

  function renderAnswer(el, text, sources, final, valid) {
    // Text is escaped first; only [mm:ss] inside a retrieved fragment becomes a link.
    const inSource = (t) => sources.some((s) => t >= s.start - 5 && t <= s.end + 5);
    el.innerHTML = escapeHtml(text).replace(TS, (m, h, mm, ss) => {
      const t = (parseInt(h || "0", 10) * 3600) + parseInt(mm, 10) * 60 + parseInt(ss, 10);
      const ok = final ? valid.has(m.slice(1, -1)) : inSource(t);
      return ok ? `<button type="button" class="ts-link" data-jump="${t}">${m.slice(1, -1)}</button>` : m;
    }).replace(/\n/g, "<br>");
    el.classList.toggle("typing", !final);
  }

  chatLog.addEventListener("click", (e) => {
    const jump = e.target.closest("[data-jump]");
    if (jump) seek(parseFloat(jump.dataset.jump));
  });
  $$("[data-suggest]").forEach((b) => b.addEventListener("click", () => { $("#chat-q").value = b.textContent; chatForm.requestSubmit(); }));

  chatForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const input = $("#chat-q");
    const question = input.value.trim();
    if (!question) return;
    input.value = "";
    const sendBtn = $("[data-chat-send]");
    sendBtn.disabled = true;
    const suggestions = $("[data-suggestions]");
    if (suggestions) suggestions.remove();
    const userEl = document.createElement("div");
    userEl.className = "chat-bubble-user";
    userEl.textContent = question;
    const botEl = document.createElement("div");
    botEl.className = "chat-bubble-bot typing";
    const sourcesEl = document.createElement("div");
    sourcesEl.className = "mr-4 flex flex-wrap gap-1 text-[11px] text-slate-500";
    chatLog.append(userEl, botEl, sourcesEl);
    chatLog.scrollTop = chatLog.scrollHeight;

    let text = "";
    let sources = [];
    try {
      const response = await fetch(data.chat, {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-CSRF-Token": csrf(), Accept: "text/event-stream" },
        body: JSON.stringify({ question, history: history.slice(-6), mode: agentMode && agentMode.checked ? "agent" : "rag" }),
      });
      if (!response.ok) {
        let message = "Nie udało się wysłać pytania.";
        try { message = (await response.json()).detail || message; } catch (err) { /* not JSON */ }
        throw new Error(message);
      }
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let finished = false;
      while (!finished) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");
        let cut;
        while ((cut = buffer.indexOf("\n\n")) >= 0) {
          const block = buffer.slice(0, cut);
          buffer = buffer.slice(cut + 2);
          let event = "message", payload = "";
          block.split("\n").forEach((line) => {
            if (line.startsWith("event:")) event = line.slice(6).trim();
            else if (line.startsWith("data:")) payload += line.slice(5).trim();
          });
          if (!payload) continue;
          const value = JSON.parse(payload);
          if (event === "tool") {
            // Agent mode: each tool call shows up as a step until the answer starts.
            const step = document.createElement("div");
            step.className = "text-[11px] italic text-slate-500";
            step.textContent = `🔧 ${value.label}`;
            chatLog.insertBefore(step, botEl);
            chatLog.scrollTop = chatLog.scrollHeight;
          } else if (event === "sources") {
            sources = value;
            sourcesEl.innerHTML = sources.length ? "Źródła: " : "";
            sources.forEach((s) => {
              const b = document.createElement("button");
              b.type = "button";
              b.className = "ts-link";
              b.dataset.jump = s.start;
              b.title = s.text.slice(0, 160);
              b.textContent = s.label;
              b.addEventListener("click", () => seek(s.start));
              sourcesEl.appendChild(b);
            });
          } else if (event === "token") {
            text += value;
            renderAnswer(botEl, text, sources, false);
            chatLog.scrollTop = chatLog.scrollHeight;
          } else if (event === "done") {
            renderAnswer(botEl, text, sources, true, new Set(value.citations.map((c) => c.label)));
            finished = true;
          } else if (event === "error") {
            throw new Error(value);
          }
        }
      }
      history.push({ role: "user", text: question }, { role: "assistant", text });
    } catch (err) {
      botEl.classList.remove("typing");
      botEl.classList.add("text-rose-700", "dark:text-rose-300");
      botEl.textContent = err.message;
    } finally {
      sendBtn.disabled = false;
      chatLog.scrollTop = chatLog.scrollHeight;
    }
  });

  paintTimeline();
  hydrate();
})();
