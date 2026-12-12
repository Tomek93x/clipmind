// Shared helpers: theme toggle, toasts, CSRF-aware fetch, sprite tiles and progress bars.
// No inline styles in the markup (CSP: style-src 'self'); sizes come from data-* attributes.
(function () {
  "use strict";

  const csrf = () => document.querySelector('meta[name="csrf-token"]').content;

  async function api(url, options = {}) {
    const response = await fetch(url, {
      ...options,
      headers: { "X-CSRF-Token": csrf(), "Content-Type": "application/json", ...(options.headers || {}) },
      credentials: "same-origin",
    });
    if (!response.ok) {
      let message = "Wystąpił błąd. Spróbuj ponownie.";
      try { message = (await response.json()).detail || message; } catch (e) { /* not JSON */ }
      const error = new Error(message);
      error.status = response.status;
      throw error;
    }
    return response.status === 204 ? null : response.json();
  }

  function toast(message, kind = "info") {
    const box = document.getElementById("toasts");
    if (!box) return;
    const el = document.createElement("div");
    el.setAttribute("role", kind === "error" ? "alert" : "status");
    el.className =
      "pointer-events-auto max-w-sm rounded-xl px-4 py-3 text-sm shadow-lg ring-1 transition " +
      (kind === "error"
        ? "bg-rose-600 text-white ring-rose-700"
        : "bg-slate-900 text-white ring-slate-800 dark:bg-white dark:text-slate-900 dark:ring-slate-200");
    el.textContent = message;
    box.appendChild(el);
    setTimeout(() => { el.style.opacity = "0"; setTimeout(() => el.remove(), 300); }, 3500);
  }

  function formatTs(seconds) {
    const total = Math.max(0, Math.floor(seconds || 0));
    const h = Math.floor(total / 3600), m = Math.floor((total % 3600) / 60), s = total % 60;
    const pad = (n) => String(n).padStart(2, "0");
    return h ? `${h}:${pad(m)}:${pad(s)}` : `${pad(m)}:${pad(s)}`;
  }

  // Sprite tiles (search results, key moments) and progress bars.
  function hydrate(root = document) {
    root.querySelectorAll("[data-sprite]").forEach((el) => {
      el.style.backgroundImage = `url("${el.dataset.sprite}")`;
      el.style.backgroundPosition = `-${el.dataset.x}px -${el.dataset.y}px`;
    });
    root.querySelectorAll("[data-progress]").forEach((el) => {
      el.style.width = `${Math.round(parseFloat(el.dataset.progress || "0") * 100)}%`;
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    hydrate();
    document.querySelectorAll("[data-theme-toggle]").forEach((button) =>
      button.addEventListener("click", () => {
        const dark = !document.documentElement.classList.contains("dark");
        document.documentElement.classList.toggle("dark", dark);
        try { localStorage.setItem("theme", dark ? "dark" : "light"); } catch (e) { /* private mode */ }
      })
    );
  });
  document.addEventListener("htmx:afterSwap", (event) => hydrate(event.target));

  window.ClipMind = { api, toast, formatTs, hydrate, csrf };
})();
