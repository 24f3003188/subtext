// SUBTEXT app page: generator (with the orb button), showcase explorer, results.
(() => {
  const $ = (s, r = document) => r.querySelector(s);
  const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
  const pct = (x) => (x == null ? "-" : `${(x * 100).toFixed(1)}%`);
  const CAP_NAMES = { clean: "Clean", scan: "Scan", fax: "Fax", phone: "Phone", fold: "Fold", lowlight: "Low light", crop: "Crop" };
  const MODEL_NAMES = { "claude-haiku-5.5": "Claude Haiku 5.5", "gpt-4.1": "GPT-4.1", "gpt-4.1-mini": "GPT-4.1-mini" };
  const MARK_NAMES = { circle_query: "Circle", nme: "NME note", stamp_nonpayable: "NON-PAYABLE", strike: "Strike", x_margin: "Margin X" };
  let META = null;

  // ---------- plain-language glossary
  const PACK_INFO = {
    tpa_std: ["Standard review rules", "A struck-out line, a NON-PAYABLE stamp or an \"NME\" note (non-medical expense) means the line is not paid. \"valid\" written next to a struck line puts it back. Underlining means nothing."],
    tpa_alt: ["Alternative review rules", "The same marks with different meanings. A cross in the margin means not paid. Strike-throughs are clerical corrections and change nothing. A circled amount is queried with the hospital, not refused."],
    tpa_roomcap: ["Room-rent cap rules", "The standard rules, plus a limit on room rent set by the room type ticked on the claim form. A costlier room cuts the room, surgery, doctor and test charges in proportion."],
  };
  const CAP_INFO = {
    clean: "The digital page with no photo effects.",
    scan: "An office scan: slight tilt, shading and blur.",
    fax: "A fax: low resolution, black and white.",
    phone: "A phone photo on a desk: angle, glare, shadow and blur.",
    fold: "A letter folded in three, with creases and uneven light.",
    lowlight: "A photo in a dim room: dark, warm and grainy.",
    crop: "A photo with part of the page out of the frame.",
  };
  const REASON_INFO = {
    read: "Read one mark or field",
    bind: "Match marks to the right bill lines",
    aggregate: "Apply the rules and add up",
    "multi-hop": "Combine facts from several pages",
    consistency: "Compare two pages",
    abstain: "Say when it cannot be read",
  };
  const MARK = {
    strike: "Strike-through", stamp_nonpayable: "NON-PAYABLE stamp", nme: "\"NME\" note", valid_reinstate: "\"valid\" note",
    x_margin: "Margin cross", circle_query: "Circled amount", underline: "Underline",
  };
  const FIELD = {
    "form:room": "Room type tick", "form:hosp_type": "Network hospital tick", "form:cause": "Cause of admission tick",
    "form:injury_cause": "Injury cause tick", "form:fir": "Police report (FIR) tick", "hand:claimed": "Handwritten claimed amount",
    "hand:doa": "Handwritten admission date", "hand:pharm_items": "Handwritten pharmacy items", "hand:pharm_total": "Handwritten pharmacy total",
    "printed:breakup": "Printed bill break-up", "printed:doa": "Printed admission date", "printed:summary": "Printed bill summary",
    "printed:summary_total": "Printed bill total", "sig:insured": "Insured person's signature", "sig:witness": "Witness signature",
  };
  const WHERE = { bill: "bill line", pharm: "pharmacy line" };
  function chipLabel(code) {
    const m = code.match(/^(bill|pharm):(\d+):(\w+)$/);
    if (m) return `${MARK[m[3]] || m[3]} on ${WHERE[m[1]]} ${m[2]}`;
    return FIELD[code] || code;
  }
  const WHY = {
    arithmetic_error: "found the right lines but added up wrong", circle_as_disallow: "treated a circled amount as refused",
    consistency_check_failed: "missed a mismatch between pages", consistent_with_own_list: "total matches its own wrong list of lines",
    fir_tick_misread: "misread the police report tick", ignored_all_marks: "ignored every pen mark",
    ignored_margin_x: "ignored the margin crosses", ignored_nme: "ignored the NME notes", ignored_room_cap: "ignored the room-rent cap",
    ignored_strikes: "ignored the strike-throughs", misread_handwriting: "misread the handwriting", misread_tick: "misread a tick box",
    missed_reinstatement: "missed a \"valid\" note", missed_some_marks: "missed some marks", mixed_line_errors: "several line mistakes",
    network_misread: "misread the network hospital tick", over_read_some_lines: "saw marks that are not there",
    room_read_as_twin: "read the room type as twin sharing", rows_shifted_down: "read every mark one row off",
    signature_misread: "misjudged a signature", skipped_fir_rule: "skipped the police report rule", unexplained: "no single clear cause",
    witness_counted_as_insured: "took the witness signature for the insured's",
  };
  function whyLabel(code) {
    let m = code.match(/^missed:(\w+)@(\d+)$/);
    if (m) return `missed the ${(MARK[m[1]] || m[1]).toLowerCase()} on line ${m[2]}`;
    m = code.match(/^over_read:(\w+)@(\d+)$/);
    if (m) return `saw a ${(MARK[m[1]] || m[1]).toLowerCase()} on line ${m[2]} that does not count`;
    m = code.match(/^neighbour_row@(\d+)$/);
    if (m) return `marked line ${m[1]}, next to the right one`;
    m = code.match(/^phantom@(\d+)$/);
    if (m) return `listed line ${m[1]}, which has no mark`;
    m = code.match(/^room_read_as_(\d+)$/);
    if (m) return `read the room type wrong`;
    return WHY[code] || code.replace(/_/g, " ");
  }

  // ---------- lightbox
  const lb = $("#lightbox"), lbImg = $("img", lb);
  function openLb(src, caption) {
    lbImg.src = src;
    $("#lb-caption").textContent = `${caption}. Scroll to read, click the page to zoom.`;
    lb.classList.remove("zoom");
    lb.hidden = false;
    lb.scrollTop = 0;
    document.body.classList.add("lb-open");
  }
  function closeLb() { lb.hidden = true; document.body.classList.remove("lb-open"); }
  lb.addEventListener("click", (e) => { if (e.target === lb) closeLb(); });
  $("#lb-close").addEventListener("click", closeLb);
  lbImg.addEventListener("click", (e) => {
    const r = lbImg.getBoundingClientRect();
    const fx = (e.clientX - r.left) / r.width, fy = (e.clientY - r.top) / r.height;
    lb.classList.toggle("zoom");
    // keep the clicked spot under the cursor after zooming
    const r2 = lbImg.getBoundingClientRect();
    lb.scrollLeft += r2.left + fx * r2.width - e.clientX;
    lb.scrollTop += r2.top + fy * r2.height - e.clientY;
  });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !lb.hidden) closeLb(); });
  function renderPages(el, urls) {
    el.innerHTML = urls.map((u, i) => `<div class="pg" data-src="${esc(u)}"><img alt="Page ${i + 1}" src="${esc(u)}" loading="lazy"><span class="n">Page ${i + 1}</span></div>`).join("");
    el.querySelectorAll("img").forEach((img) => {
      const done = () => img.classList.add("loaded");
      img.complete ? done() : img.addEventListener("load", done);
    });
    el.querySelectorAll(".pg").forEach((pg) => pg.addEventListener("click", () => openLb(pg.dataset.src, $(".n", pg).textContent)));
  }
  const skeleton = (el, n = 7) => (el.innerHTML = Array.from({ length: n }, () => '<div class="skeleton"></div>').join(""));

  // ---------- orb button
  const btn = $("#gen-btn"), label = $("#gen-label"), note = $("#gen-note");
  const STEPS = ["Sampling the claim", "Solving every question", "Drawing pages and ink", "Photographing the pages", "Checking the evidence"];
  let stepTimer = null;
  function setLabel(text) {
    label.classList.add("swap");
    setTimeout(() => { label.textContent = text; label.classList.remove("swap"); }, 180);
  }
  function orb(state) {
    btn.dataset.state = state;
    clearInterval(stepTimer);
    if (state === "thinking") {
      let i = 0;
      setLabel(STEPS[0]);
      stepTimer = setInterval(() => { if (i < STEPS.length - 1) setLabel(STEPS[++i]); }, 3800);
    } else if (state === "done") {
      setLabel("Built");
      setTimeout(() => { if (btn.dataset.state === "done") { btn.dataset.state = "idle"; setLabel("Build claim file"); } }, 1600);
    } else if (state === "error") {
      setLabel("Try again");
    } else setLabel("Build claim file");
  }

  // ---------- generator
  const form = $("#gen-form");
  form.strength.addEventListener("input", () => ($("#strength-val").textContent = Number(form.strength.value).toFixed(1)));
  const showPack = () => { const [n, d] = PACK_INFO[form.pack.value] || [form.pack.value, META.packs[form.pack.value]]; $("#pack-help").innerHTML = `<b>${esc(n)}.</b> ${esc(d)}`; };
  const showCap = () => { $("#capture-help").textContent = CAP_INFO[form.capture.value] || ""; form.strength.disabled = form.capture.value === "clean"; };
  form.pack.addEventListener("change", showPack);
  form.capture.addEventListener("change", showCap);

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (btn.dataset.state === "thinking") return;
    const body = {
      seed: Math.max(0, Math.floor(Number(form.seed.value) || 0)),
      pack: form.pack.value,
      capture: form.capture.value,
      strength: Number(form.strength.value),
      variant: Number(form.variant.value),
    };
    const out = $("#gen-out");
    out.hidden = false;
    $("#gen-title").textContent = "Building…";
    $("#gen-summary").textContent = "";
    $("#gen-rows").innerHTML = "";
    skeleton($("#gen-pages"));
    orb("thinking");
    note.textContent = "The server is building the file now.";
    const t0 = performance.now();
    try {
      const r = await fetch("/api/generate", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      if (!r.ok) throw new Error(`Server returned ${r.status}`);
      const d = await r.json();
      if (!d.ok) throw new Error(d.error);
      const secs = ((performance.now() - t0) / 1000).toFixed(1);
      $("#gen-title").textContent = `${d.file_id} · ${(PACK_INFO[d.pack] || [d.pack])[0]} · ${CAP_NAMES[d.capture]}`;
      $("#gen-summary").textContent =
        `${d.pages.length} pages and ${d.rows.length} questions. ` +
        (d.relabelled ? `Gate G4 relabelled ${d.relabelled} to CANNOT_DETERMINE because the capture hid the evidence. ` : "Every answer's evidence survived the capture. ") +
        "The solver computed each answer before the pages were drawn.";
      renderPages($("#gen-pages"), d.pages);
      $("#gen-rows").innerHTML = d.rows.map((row) => {
        const faded = new Set();
        const reasons = (row.lost || []).map((s) => {
          let m = s.match(/^(\S+) faded to ([\d.]+)$/);
          if (m) { faded.add(m[1]); return `the ${chipLabel(m[1]).toLowerCase()} is only ${Math.round(Number(m[2]) * 100)}% visible`; }
          m = s.match(/^(\w+):(\d+) row out of frame$/);
          if (m) return `${WHERE[m[1]] || m[1]} ${m[2]} is cropped out, so no one can rule out a mark there`;
          return s;
        });
        const why = reasons.length ? `<div class="label lost">Lost in capture: ${esc(reasons.join("; "))}</div>` : "";
        return `
        <div class="qrow">
          <div class="q"><span>${esc(row.question)}</span><span class="label">${esc(REASON_INFO[row.reasoning] || row.reasoning)}</span></div>
          <div class="a">${row.relabelled ? `<span class="relab">Cannot determine</span><div class="label gray">was ${esc(row.original)} before the photo</div>${why}` : esc(row.answer)}</div>
          ${row.trace.length ? `<div class="trace">${row.trace.map((t) => `<span class="chip${faded.has(t) ? " warn" : ""}" title="${esc(t)}">${esc(chipLabel(t))}</span>`).join("")}</div>` : ""}
        </div>`;
      }).join("");
      $("#gen-prompt").textContent = d.prompt;
      note.textContent = d.cached ? "Loaded from cache." : `Built in ${secs} s.`;
      orb("done");
    } catch (err) {
      $("#gen-title").innerHTML = `<span class="toast">${esc(err.message || "Something went wrong.")}</span>`;
      $("#gen-pages").innerHTML = "";
      note.textContent = "";
      orb("error");
    }
  });

  // ---------- explorer
  const sel = $("#doc-select");
  async function explore(doc) {
    $("#ex-title").textContent = "Redrawing the pages from the showcase seed…";
    $("#ex-score").innerHTML = "";
    $("#ex-rows").innerHTML = "";
    skeleton($("#ex-pages"));
    try {
      const r = await fetch(`/api/explore?doc=${encodeURIComponent(doc)}`);
      if (!r.ok) throw new Error(`Server returned ${r.status}`);
      const d = await r.json();
      $("#ex-title").textContent = `${d.file_id} · ${(PACK_INFO[d.pack] || [d.pack])[0]} · ${CAP_NAMES[d.capture]}. Pages are byte-identical to the images the models saw.`;
      $("#ex-score").innerHTML = Object.entries(d.score).map(([m, [c, n]]) => `<span class="chip">${esc(MODEL_NAMES[m] || m)} ${c}/${n}</span>`).join("")
        + (d.score["claude-haiku-5.5"] ? "" : '<span class="chip">Haiku did not answer this one</span>');
      renderPages($("#ex-pages"), d.pages);
      $("#ex-rows").innerHTML = d.rows.map((row) => `
        <div class="qrow">
          <div class="q"><span>${esc(row.question)}</span></div>
          <div class="a">${row.relabelled ? '<span class="relab">Cannot determine</span>' : esc(row.answer)}</div>
          ${META.models.map((m) => {
            const a = row.answers[m];
            if (!a) return '<div class="ans na">-</div>';
            const why = a.why.length ? `<span class="why" title="${esc(a.why.join(", "))}">${esc(a.why.slice(0, 3).map(whyLabel).join("; "))}${a.why.length > 3 ? "…" : ""}</span>` : "";
            return `<div class="ans"><span class="v"><span class="dot ${a.correct ? "ok" : "no"}"></span><span>${esc(a.pred)}</span></span>${why}</div>`;
          }).join("")}
        </div>`).join("");
    } catch (err) {
      $("#ex-title").innerHTML = `<span class="toast">${esc(err.message)}</span>`;
      $("#ex-pages").innerHTML = "";
    }
  }
  sel.addEventListener("change", () => explore(sel.value));
  $("#doc-random").addEventListener("click", async () => {
    const d = await (await fetch("/api/random-doc")).json();
    sel.value = d.doc;
    explore(d.doc);
  });

  // ---------- results
  function renderResults(res) {
    $("#acc-rows").innerHTML = res.accuracy.map((a) => `
      <div class="row${a.baseline ? " baseline" : ""}">
        <div class="name"><span>${esc(MODEL_NAMES[a.model] || a.model)}</span>
          <span class="acc-caps">${Object.entries(a.by_capture).map(([c, v]) => `${CAP_NAMES[c] || c} ${pct(v)}`).join(" · ")}</span></div>
        <div class="value big">${pct(a.acc)}</div>
      </div>`).join("");
    $("#acc-note").textContent = `Accuracy on the same ${res.items.toLocaleString()} questions: the 130-document sample Claude Haiku 5.5 answered. Both GPT models answered all 3,840.`;
    $("#mark-rows").innerHTML = res.mark_kinds.map((k) => `
      <div class="row">
        <div class="name"><span>${esc(MARK_NAMES[k] || k)}</span>
          <span class="acc-caps">${META.models.map((m) => `${MODEL_NAMES[m]} ${pct(res.marks[m][k])}`).join(" · ")}</span></div>
        <div class="value">${pct(res.marks["claude-haiku-5.5"][k])}</div>
      </div>`).join("");
  }

  // ---------- boot
  (async () => {
    try {
      META = await (await fetch("/api/meta")).json();
    } catch {
      $("#ex-title").innerHTML = '<span class="toast">Could not reach the server.</span>';
      return;
    }
    form.pack.innerHTML = Object.keys(META.packs).map((p) => `<option value="${p}">${esc((PACK_INFO[p] || [p])[0])}</option>`).join("");
    form.capture.innerHTML = META.captures.map((c) => `<option value="${c}"${c === "phone" ? " selected" : ""}>${CAP_NAMES[c]}</option>`).join("");
    showPack();
    showCap();
    sel.innerHTML = META.docs.map((d) => { const [f, c] = d.split("|"); return `<option value="${esc(d)}">${f} · ${CAP_NAMES[c]}</option>`; }).join("");
    sel.value = "F01-v2|phone";
    renderResults(META.results);
    explore(sel.value);
  })();
})();
