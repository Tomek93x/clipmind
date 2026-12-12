// Resumable multipart upload straight to MinIO (S3) with presigned part URLs.
//
// 1. POST /api/uploads            -> video id, part size, number of parts
// 2. POST /api/uploads/:id/urls   -> presigned PUT URLs for a batch of parts
// 3. PUT each part to MinIO       (3 in parallel, retried with backoff)
//
// Parts are 5 MB, so that one part fits in the ingress read timeout (60 s) even on a 1 Mbit/s
// uplink. Parallel parts share the link, so after a slow (> 25 s) or failed part the uploader
// drops to one part at a time.
// 4. POST /api/uploads/:id/complete -> the server assembles what it has and starts the pipeline
//
// The video id is remembered in localStorage per file (name + size + mtime). Choosing the same
// file again after a reload asks the server which parts it already has and sends only the rest.
(function () {
  "use strict";
  const { api, formatTs } = window.ClipMind;
  const form = document.getElementById("upload-form");
  if (!form) return;

  const $ = (sel) => form.querySelector(sel);
  const fileInput = $("#file");
  const dropzone = document.getElementById("dropzone");
  const errorBox = document.getElementById("upload-error");
  const progressBox = document.getElementById("upload-progress");
  const bar = $("[data-progress-bar]");
  const label = $("[data-progress-label]");
  const stats = $("[data-progress-stats]");
  const submit = $("[data-submit]");
  const maxBytes = parseInt(form.dataset.maxBytes, 10);
  const maxDuration = parseInt(form.dataset.maxDuration, 10);
  const PARALLEL = 3;
  const SLOW_PART_MS = 25000;
  const PART_TIMEOUT_MS = 120000;
  const STORE = "clipmind-uploads";

  let file = null;
  let paused = false;
  let cancelled = false;
  let state = null; // {videoId, partSize, parts, done: Map(part -> bytes)}

  const saved = () => { try { return JSON.parse(localStorage.getItem(STORE) || "{}"); } catch (e) { return {}; } };
  const fileKey = (f) => `${f.name}:${f.size}:${f.lastModified}`;
  function remember(f, videoId) { const all = saved(); all[fileKey(f)] = { videoId, name: f.name, at: Date.now() }; localStorage.setItem(STORE, JSON.stringify(all)); }
  function forget(f) { const all = saved(); delete all[fileKey(f)]; localStorage.setItem(STORE, JSON.stringify(all)); }

  // Banner about an unfinished upload (younger than a day).
  const pending = Object.values(saved()).filter((u) => Date.now() - u.at < 86400000);
  if (pending.length) {
    const banner = document.getElementById("resume-banner");
    banner.querySelector("[data-resume-name]").textContent = pending[pending.length - 1].name;
    banner.hidden = false;
  }

  function showError(message) { errorBox.textContent = message; errorBox.hidden = !message; }

  function setProgress(fraction, text) {
    bar.style.width = `${Math.min(100, fraction * 100).toFixed(1)}%`;
    if (text) label.textContent = text;
  }

  function probeDuration(f) {
    return new Promise((resolve) => {
      const video = document.createElement("video");
      video.preload = "metadata";
      const url = URL.createObjectURL(f);
      let finished = false;
      const done = (value) => {
        if (finished) return;
        finished = true;
        // Detach the element first, so it does not keep reading the revoked URL.
        video.onerror = null;
        video.removeAttribute("src");
        video.load();
        URL.revokeObjectURL(url);
        resolve(value);
      };
      video.onloadedmetadata = () => done(isFinite(video.duration) ? video.duration : null);
      video.onerror = () => done(null); // e.g. MKV in Safari: the server will check
      setTimeout(() => done(null), 5000);
      video.src = url;
    });
  }

  async function choose(f) {
    showError("");
    file = null;
    submit.disabled = true;
    const info = form.querySelector("[data-file-info]");
    if (!f) return;
    if (!/\.(mp4|m4v|mov|webm|mkv)$/i.test(f.name)) { showError("Nieobsługiwany format pliku. Dozwolone formaty: MP4, MOV, WebM i MKV."); return; }
    if (f.size > maxBytes) {
      const guest = form.dataset.guest === "true";
      showError(`Plik ma ${(f.size / 1048576).toFixed(0)} MB, a limit to ${(maxBytes / 1048576).toFixed(0)} MB.` + (guest ? " Zaloguj się do demo, żeby wgrać większy plik." : ""));
      return;
    }
    const duration = await probeDuration(f);
    if (duration && duration > maxDuration + 1) {
      showError(`Film trwa ${formatTs(duration)}, a limit dla tego konta to ${formatTs(maxDuration)}.`);
      return;
    }
    file = f;
    info.textContent = `${f.name} · ${(f.size / 1048576).toFixed(1)} MB${duration ? " · " + formatTs(duration) : ""}`;
    if (saved()[fileKey(f)]) info.textContent += " · wznowię wgrywanie";
    submit.disabled = false;
  }

  fileInput.addEventListener("change", () => choose(fileInput.files[0]));
  ["dragenter", "dragover"].forEach((type) => dropzone.addEventListener(type, (e) => { e.preventDefault(); dropzone.classList.add("border-brand-500"); }));
  ["dragleave", "drop"].forEach((type) => dropzone.addEventListener(type, (e) => { e.preventDefault(); dropzone.classList.remove("border-brand-500"); }));
  dropzone.addEventListener("drop", (e) => { const f = e.dataTransfer.files[0]; if (f) { fileInput.files = e.dataTransfer.files; choose(f); } });

  async function start() {
    const existing = saved()[fileKey(file)];
    if (existing) {
      try {
        const status = await api(`/api/uploads/${existing.videoId}/parts`);
        const partSize = status.part_size;
        state = { videoId: existing.videoId, partSize, parts: Math.ceil(file.size / partSize), done: new Map() };
        // Only complete parts count (the last one may be shorter by design).
        status.parts.forEach((p) => { if (p.size === expectedSize(p.number)) state.done.set(p.number, p.size); });
        return;
      } catch (e) { forget(file); /* expired or finished: start over */ }
    }
    const created = await api("/api/uploads", {
      method: "POST",
      body: JSON.stringify({ filename: file.name, size: file.size, content_type: contentType(file), title: $("#title").value || null }),
    });
    state = { videoId: created.video_id, partSize: created.part_size, parts: created.parts, done: new Map() };
    remember(file, created.video_id);
  }

  function contentType(f) {
    if (f.type) return f.type === "video/x-m4v" ? "video/mp4" : f.type;
    const ext = f.name.split(".").pop().toLowerCase();
    return { mp4: "video/mp4", m4v: "video/mp4", mov: "video/quicktime", webm: "video/webm", mkv: "video/x-matroska" }[ext];
  }

  function expectedSize(number) {
    const start = (number - 1) * state.partSize;
    return Math.min(state.partSize, file.size - start);
  }

  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  function putPart(url, blob, onProgress) {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      let settled = false;
      const fail = (why) => () => { if (!settled) { settled = true; reject(new Error(why)); } };
      xhr.open("PUT", url);
      // A hung connection must not stall the upload: give up well after the ingress limit.
      xhr.timeout = PART_TIMEOUT_MS;
      xhr.upload.onprogress = (e) => onProgress(e.loaded);
      xhr.onload = () => {
        if (settled) return;
        settled = true;
        if (xhr.status >= 200 && xhr.status < 300) resolve(); else reject(new Error(`HTTP ${xhr.status}`));
      };
      xhr.onerror = xhr.upload.onerror = fail("network");
      xhr.onabort = xhr.upload.onabort = fail("aborted");
      xhr.ontimeout = xhr.upload.ontimeout = fail("timeout");
      // Some network errors end the request without an error event; loadend always fires.
      xhr.onloadend = fail(`network (status ${xhr.status})`);
      xhr.send(blob);
    });
  }

  async function uploadAll() {
    const todo = [];
    for (let n = 1; n <= state.parts; n++) if (!state.done.has(n)) todo.push(n);
    const inflight = new Map();
    const started = performance.now();
    const alreadyDone = [...state.done.values()].reduce((a, b) => a + b, 0);
    const report = () => {
      const sent = [...state.done.values()].reduce((a, b) => a + b, 0) + [...inflight.values()].reduce((a, b) => a + b, 0);
      const speed = (sent - alreadyDone) / Math.max(0.5, (performance.now() - started) / 1000);
      const eta = speed > 0 ? (file.size - sent) / speed : 0;
      setProgress(sent / file.size, paused ? "Wstrzymano" : "Wgrywanie…");
      stats.textContent = `${(sent / 1048576).toFixed(1)} / ${(file.size / 1048576).toFixed(1)} MB · ${(speed / 1048576).toFixed(1)} MB/s · ${formatTs(eta)}`;
    };

    let lanes = PARALLEL;
    let active = 0; // parts taken by any lane and not yet finished or handed back
    const slowLink = () => { lanes = 1; };

    async function worker(lane) {
      while (!cancelled && lane < lanes) {
        while (paused && !cancelled) await sleep(300);
        if (!todo.length) {
          // Lane 0 stays until the other lanes finish: they may hand a failed part back.
          if (lane === 0 && active > 0) { await sleep(300); continue; }
          break;
        }
        const n = todo.shift();
        active++;
        let urls;
        try {
          ({ urls } = await api(`/api/uploads/${state.videoId}/urls`, { method: "POST", body: JSON.stringify({ parts: [n] }) }));
        } catch (e) { active--; throw e; }
        const startByte = (n - 1) * state.partSize;
        const blob = file.slice(startByte, startByte + expectedSize(n));
        for (let attempt = 1; ; attempt++) {
          const t0 = performance.now();
          try {
            await putPart(urls[String(n)], blob, (loaded) => { inflight.set(n, loaded); report(); });
            if (performance.now() - t0 > SLOW_PART_MS) slowLink();
            break;
          } catch (e) {
            inflight.set(n, 0);
            slowLink();
            if (lane >= lanes) { // extra lanes hand their part back; lane 0 sends it alone
              inflight.delete(n);
              todo.unshift(n);
              active--;
              return;
            }
            if (attempt >= 5 || cancelled) { active--; throw new Error("Połączenie z magazynem zostało przerwane. Wybierz plik ponownie, aby wznowić."); }
            await sleep(1000 * 2 ** attempt);
          }
        }
        inflight.delete(n);
        state.done.set(n, blob.size);
        active--;
        report();
      }
    }
    report();
    await Promise.all(Array.from({ length: PARALLEL }, (_, lane) => worker(lane)));
  }

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (!file) return;
    showError("");
    submit.disabled = true;
    fileInput.disabled = true;
    progressBox.hidden = false;
    paused = cancelled = false;
    try {
      setProgress(0, "Przygotowanie…");
      await start();
      await uploadAll();
      if (cancelled) return;
      setProgress(1, "Składanie pliku…");
      const done = await api(`/api/uploads/${state.videoId}/complete`, { method: "POST" });
      forget(file);
      label.textContent = "Gotowe – przechodzę do filmu…";
      window.location.href = done.url;
    } catch (e) {
      if (!cancelled) showError(e.message);
      submit.disabled = false;
      fileInput.disabled = false;
    }
  });

  $("[data-pause]").addEventListener("click", () => { paused = true; $("[data-pause]").hidden = true; $("[data-resume]").hidden = false; label.textContent = "Wstrzymano"; });
  $("[data-resume]").addEventListener("click", () => { paused = false; $("[data-resume]").hidden = true; $("[data-pause]").hidden = false; });
  $("[data-cancel]").addEventListener("click", async () => {
    cancelled = true;
    if (state) { try { await api(`/api/uploads/${state.videoId}`, { method: "DELETE" }); } catch (e) { /* already gone */ } }
    if (file) forget(file);
    progressBox.hidden = true;
    submit.disabled = !file;
    fileInput.disabled = false;
  });
})();
