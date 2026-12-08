// Shared behaviour: page-transition fallback, reveal-on-scroll with stagger, FAQ accordion, copy buttons.
(() => {
  // Fallback page transition for browsers without cross-document View Transitions.
  const hasVT = "CSSViewTransitionRule" in window;
  if (!hasVT) {
    document.addEventListener("click", (e) => {
      const a = e.target.closest("a");
      if (!a || a.target || e.metaKey || e.ctrlKey || e.shiftKey || e.button !== 0) return;
      const url = new URL(a.href, location.href);
      if (url.origin !== location.origin || url.pathname === location.pathname) return;
      e.preventDefault();
      document.body.classList.add("leaving");
      setTimeout(() => (location.href = url.href), 230);
    });
    window.addEventListener("pageshow", () => document.body.classList.remove("leaving"));
  }

  // Reveal on scroll; siblings in the same list come in one after another.
  const STAGGER = ".tile, .link-item, .update, .card, .row, .qa, .cli-block > *";
  document.querySelectorAll(STAGGER).forEach((el) => {
    if (el.closest(".hero")) return;
    el.classList.add("reveal");
    const i = Array.prototype.indexOf.call(el.parentElement.children, el);
    el.style.transitionDelay = `${Math.min(i, 8) * 70}ms`;
  });
  document.querySelectorAll(".section-title, .tiles-section > .label, .use-intro, .rows-note").forEach((el) => el.classList.add("reveal"));
  const io = new IntersectionObserver((entries) => {
    for (const e of entries) if (e.isIntersecting) { e.target.classList.add("in"); io.unobserve(e.target); }
  }, { rootMargin: "0px 0px -8% 0px" });
  window.observeReveal = (root = document) => root.querySelectorAll(".reveal:not(.in)").forEach((el) => io.observe(el));
  window.observeReveal();

  document.querySelectorAll(".qa").forEach((qa) => qa.addEventListener("click", () => qa.classList.toggle("open")));

  document.querySelectorAll(".copy-btn").forEach((b) => b.addEventListener("click", async () => {
    const text = b.parentElement.dataset.copy || b.parentElement.innerText.replace(b.innerText, "").trim();
    let ok = false;
    try { await navigator.clipboard.writeText(text); ok = true; } catch {
      // Plain http has no Clipboard API; fall back to a hidden textarea.
      const ta = Object.assign(document.createElement("textarea"), { value: text });
      ta.style.cssText = "position:fixed;opacity:0";
      document.body.appendChild(ta); ta.select();
      try { ok = document.execCommand("copy"); } catch { ok = false; }
      ta.remove();
    }
    b.textContent = ok ? "Copied" : "Select and copy";
    setTimeout(() => (b.textContent = "Copy"), 1600);
  }));
})();
