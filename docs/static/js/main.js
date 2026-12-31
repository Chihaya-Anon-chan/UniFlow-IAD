/* ==========================================================================
   UniFlow-IAD Project Page v2 Interactive Controller
   Theme Switcher, Reading Progress, Sliding Nav Pill, Scroll Reveal,
   Count-Up Metrics, Before/After Drag Slider, Multi-Turn Dual-Gate Playground,
   Operating-Point Explorer, Animated Method SVG, Benchmark Bars, Lightbox
   ========================================================================== */

(function () {
  "use strict";

  const prefersReducedMotion =
    window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  /* ========================================================================
     1. Toast Notification
     ======================================================================== */
  const toastEl = document.getElementById("toast");
  let toastTimer = null;

  function showToast(message) {
    if (!toastEl) return;
    toastEl.textContent = message;
    toastEl.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      toastEl.classList.remove("show");
    }, 2600);
  }

  /* ========================================================================
     2. Light / Dark Theme Switcher (with localStorage persistence)
     ======================================================================== */
  const themeBtn = document.getElementById("theme-toggle");
  const themeLabel = document.getElementById("theme-toggle-label");

  function syncThemeUI() {
    const isDark = document.documentElement.getAttribute("data-theme") === "dark";
    if (themeBtn) themeBtn.setAttribute("aria-pressed", isDark ? "true" : "false");
    if (themeLabel) themeLabel.textContent = isDark ? "Light" : "Dark";
  }

  syncThemeUI();

  if (themeBtn) {
    themeBtn.addEventListener("click", () => {
      const isDark = document.documentElement.getAttribute("data-theme") === "dark";
      const next = isDark ? "light" : "dark";
      if (next === "dark") {
        document.documentElement.setAttribute("data-theme", "dark");
      } else {
        document.documentElement.removeAttribute("data-theme");
      }
      try {
        localStorage.setItem("uniflow_theme", next);
      } catch (e) {}
      syncThemeUI();
    });
  }

  /* ========================================================================
     3. Reading Progress Bar, Sticky Header Shrink & Sliding Nav Pill
     ======================================================================== */
  const progressFill = document.getElementById("reading-progress-fill");
  const siteNav = document.getElementById("site-nav");
  const navLinksWrap = document.getElementById("nav-links");
  const navPill = document.getElementById("nav-pill");
  const navLinks = Array.from(document.querySelectorAll(".nav-link"));

  function moveNavPill(activeLink) {
    if (!navPill || !navLinksWrap || !activeLink) return;
    if (window.getComputedStyle(navLinksWrap).display === "none") return;
    const left = activeLink.offsetLeft - 4;
    const width = activeLink.offsetWidth;
    navPill.style.width = `${width}px`;
    navPill.style.transform = `translateX(${left}px)`;
    navPill.style.opacity = "1";
  }

  function updateScrollDecor() {
    const scrollTop = window.scrollY || document.documentElement.scrollTop || 0;
    const maxScroll = Math.max(
      1,
      document.documentElement.scrollHeight - document.documentElement.clientHeight
    );
    if (progressFill) {
      progressFill.style.width = `${Math.min(100, Math.max(0, (scrollTop / maxScroll) * 100))}%`;
    }
    if (siteNav) {
      siteNav.classList.toggle("scrolled", scrollTop > 24);
    }
  }

  const spySections = navLinks
    .map((link) => {
      const id = (link.getAttribute("href") || "").replace("#", "");
      return { link, el: document.getElementById(id) };
    })
    .filter((item) => item.el);

  function updateScrollSpy() {
    if (!spySections.length) return;
    const marker = window.scrollY + 140;
    let current = spySections[0];
    for (const item of spySections) {
      if (item.el.offsetTop <= marker) current = item;
    }
    navLinks.forEach((l) => l.classList.toggle("active", l === current.link));
    moveNavPill(current.link);
  }

  window.addEventListener(
    "scroll",
    () => {
      updateScrollDecor();
      updateScrollSpy();
    },
    { passive: true }
  );

  window.addEventListener("resize", () => {
    const active = document.querySelector(".nav-link.active") || navLinks[0];
    moveNavPill(active);
  });

  updateScrollDecor();
  requestAnimationFrame(() => {
    moveNavPill(document.querySelector(".nav-link.active") || navLinks[0]);
  });

  /* ========================================================================
     4. Scroll-Reveal & Hero Count-Up Metrics
     ======================================================================== */
  const revealEls = Array.from(document.querySelectorAll(".reveal"));
  if (prefersReducedMotion || !("IntersectionObserver" in window)) {
    revealEls.forEach((el) => el.classList.add("is-visible"));
  } else {
    const revObserver = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            entry.target.classList.add("is-visible");
            revObserver.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.08, rootMargin: "0px 0px -30px 0px" }
    );
    revealEls.forEach((el) => revObserver.observe(el));
  }

  const countEls = Array.from(document.querySelectorAll(".count-up"));
  function animateCount(el) {
    if (el.dataset.counted === "1") return;
    el.dataset.counted = "1";
    const target = parseFloat(el.dataset.target || "0");
    const decimals = parseInt(el.dataset.decimals || "0", 10);
    if (prefersReducedMotion || target === 0) {
      el.textContent = target.toFixed(decimals);
      return;
    }
    const duration = 950;
    const start = performance.now();
    function tick(now) {
      const p = Math.min(1, (now - start) / duration);
      const eased = 1 - Math.pow(1 - p, 3);
      el.textContent = (target * eased).toFixed(decimals);
      if (p < 1) requestAnimationFrame(tick);
      else el.textContent = target.toFixed(decimals);
    }
    requestAnimationFrame(tick);
  }

  if ("IntersectionObserver" in window && !prefersReducedMotion) {
    const cntObs = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            animateCount(entry.target);
            cntObs.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.25 }
    );
    countEls.forEach((el) => cntObs.observe(el));
  } else {
    countEls.forEach((el) => animateCount(el));
  }

  /* ========================================================================
     5. Placeholder Resource Links
     ======================================================================== */
  document.querySelectorAll("[data-placeholder-link]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.preventDefault();
      const label = btn.getAttribute("data-placeholder-link") || "Resource";
      showToast(`${label} link coming soon.`);
    });
  });

  /* ========================================================================
     6. INSTRUMENT 01: Interactive Before / After Drag Slider
     ======================================================================== */
  const BA_CASES = {
    wood_repair: {
      before: "static/images/interactive/slider_repair_wood_before.png",
      after: "static/images/interactive/slider_repair_wood_after.png",
      leftLabel: "Before: Multi-Defect Input",
      rightLabel: "After: Selective Repair",
      kicker: "MVTec-AD / wood · Multi-Defect (K = 5)",
      title: "Selective Multi-Defect Repair (Target Box Only)",
      desc: "Using only its own first predicted box (no ground-truth mask), UniFlow-IAD executes a 20-step cosine-feathered ODE that cleanly heals the left surface defect while leaving the other four wood defects and surrounding grain pixel-intact.",
      stats: [
        { label: "Target Suppression", val: "+11.24 pp", cls: "copper" },
        { label: "Non-Target Retention", val: "97.25%", cls: "emerald" },
        { label: "Exterior PSNR", val: "51.2 dB", cls: "steel" },
        { label: "Box Hit Rate (N=120)", val: "85.0%", cls: "" },
      ],
      defaultPos: 14,
    },
    metalnut_synth: {
      before: "static/images/interactive/slider_synth_metalnut_before.png",
      after: "static/images/interactive/slider_synth_metalnut_after.png",
      leftLabel: "Before: Normal Metal Nut",
      rightLabel: "After: Feathered In-ODE Defect",
      kicker: "MVTec-AD / metal_nut · Target-Free Synthesis",
      title: "Target-Free Defect Synthesis (4-px Feathered In-ODE)",
      desc: "Synthesizes realistic localized surface blemishes on an unseen target category without target-domain fine-tuning. Exterior metal geometry stays locked while downstream ResNet18-UNet detection improves by +8.0 pp P-AP and +12.1 pp I-AUC over AnomalyAny.",
      stats: [
        { label: "Synthesis Runtime", val: "1.94 s", cls: "copper" },
        { label: "Speedup vs AnomalyAny", val: "44.9×", cls: "emerald" },
        { label: "MVTec U-13 I-AUC", val: "83.37%", cls: "steel" },
        { label: "MVTec U-13 P-AP", val: "25.36%", cls: "" },
      ],
      defaultPos: 50,
    },
    bottle_detect: {
      before: "static/images/interactive/slider_detect_bottle_before.png",
      after: "static/images/interactive/slider_detect_bottle_after.png",
      leftLabel: "Before: Broken Rim Query",
      rightLabel: "After: CGF + DINOv2-L Map",
      kicker: "MVTec-AD / bottle · 4-Shot Pre-Edit Detection",
      title: "Pre-Edit Counterfactual Pixel Anomaly Detection",
      desc: "Contrasting paired repair and preserve velocities under matched normal references yields a sharp pixel anomaly map without editing the image first. Fusing CGF with DINOv2-L cleanly isolates the shattered glass rim along the right arc.",
      stats: [
        { label: "4-Suite Gated I-AUROC", val: "82.28%", cls: "copper" },
        { label: "Additive Pixel AP", val: "36.20%", cls: "emerald" },
        { label: "4-Suite PRO@30", val: "81.50%", cls: "steel" },
        { label: "Native G+U (0 Ext.)", val: "79.48%", cls: "" },
      ],
      defaultPos: 50,
    },
    hazelnut_repair: {
      before: "static/images/interactive/slider_repair_hazelnut_before.png",
      after: "static/images/interactive/slider_repair_hazelnut_after.png",
      leftLabel: "Before: Cracked Shell",
      rightLabel: "After: Localized Box Repair",
      kicker: "MVTec-AD / hazelnut · Multi-Defect (K = 4)",
      title: "Hazelnut Localized Shell Repair (Seamless Ridge Continuity)",
      desc: "Inside the model's autonomous bounding box, the 20-step rectified-flow ODE reconstructs natural curved hazelnut shell striations across the crack without blurring the background or disturbing adjacent regions.",
      stats: [
        { label: "Exterior PSNR", val: "51.0 dB", cls: "copper" },
        { label: "Non-Target Retention", val: "97.25%", cls: "emerald" },
        { label: "Valid-Box Mean PSNR", val: "45.74 dB", cls: "steel" },
        { label: "Stage-2 Gen Drift", val: "max|Δ| = 0", cls: "" },
      ],
      defaultPos: 40,
    },
  };

  const baViewport = document.getElementById("ba-viewport");
  const baImgBefore = document.getElementById("ba-img-before");
  const baImgAfter = document.getElementById("ba-img-after");
  const baAfterLayer = document.getElementById("ba-after-layer");
  const baDivider = document.getElementById("ba-divider");
  const baHandle = document.getElementById("ba-handle");
  const baPctReadout = document.getElementById("ba-pct-readout");
  const baLabelLeft = document.getElementById("ba-label-left");
  const baLabelRight = document.getElementById("ba-label-right");
  const baKicker = document.getElementById("ba-case-kicker");
  const baTitle = document.getElementById("ba-case-title");
  const baDesc = document.getElementById("ba-case-desc");
  const baStatsGrid = document.getElementById("ba-metrics-grid");
  const baCaseBtns = Array.from(document.querySelectorAll(".ba-case-btn"));
  const baPresetBtns = Array.from(document.querySelectorAll(".ba-preset-btn"));

  let baPos = 52;
  let baDragging = false;

  function setSliderPosition(pct) {
    baPos = Math.max(0, Math.min(100, pct));
    const rounded = Math.round(baPos);
    if (baAfterLayer) baAfterLayer.style.clipPath = `inset(0 0 0 ${baPos}%)`;
    if (baDivider) baDivider.style.left = `${baPos}%`;
    if (baHandle) baHandle.style.left = `${baPos}%`;
    if (baPctReadout) baPctReadout.textContent = `${rounded}%`;
    if (baViewport) baViewport.setAttribute("aria-valuenow", String(rounded));
  }

  function loadBACase(caseKey) {
    const cfg = BA_CASES[caseKey];
    if (!cfg) return;
    baCaseBtns.forEach((btn) => {
      const match = btn.dataset.baCase === caseKey;
      btn.classList.toggle("active", match);
      btn.setAttribute("aria-selected", match ? "true" : "false");
    });
    if (baImgBefore) baImgBefore.src = cfg.before;
    if (baImgAfter) baImgAfter.src = cfg.after;
    if (baLabelLeft) baLabelLeft.textContent = cfg.leftLabel;
    if (baLabelRight) baLabelRight.textContent = cfg.rightLabel;
    if (baKicker) baKicker.textContent = cfg.kicker;
    if (baTitle) baTitle.textContent = cfg.title;
    if (baDesc) baDesc.textContent = cfg.desc;
    if (baStatsGrid) {
      baStatsGrid.innerHTML = cfg.stats
        .map(
          (s) =>
            `<div class="ba-stat"><div class="ba-stat-label">${s.label}</div><div class="ba-stat-val ${s.cls}">${s.val}</div></div>`
        )
        .join("");
    }
    setSliderPosition(cfg.defaultPos);
  }

  if (baViewport) {
    function pointerToPct(clientX) {
      const rect = baViewport.getBoundingClientRect();
      return ((clientX - rect.left) / Math.max(1, rect.width)) * 100;
    }

    baViewport.addEventListener("pointerdown", (e) => {
      baDragging = true;
      baViewport.classList.add("dragging");
      if (baViewport.setPointerCapture) {
        try {
          baViewport.setPointerCapture(e.pointerId);
        } catch (err) {}
      }
      setSliderPosition(pointerToPct(e.clientX));
    });

    baViewport.addEventListener("pointermove", (e) => {
      if (!baDragging) return;
      setSliderPosition(pointerToPct(e.clientX));
    });

    const endDrag = () => {
      baDragging = false;
      baViewport.classList.remove("dragging");
    };
    baViewport.addEventListener("pointerup", endDrag);
    baViewport.addEventListener("pointercancel", endDrag);

    baViewport.addEventListener("keydown", (e) => {
      if (e.key === "ArrowLeft") {
        e.preventDefault();
        setSliderPosition(baPos - 4);
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        setSliderPosition(baPos + 4);
      } else if (e.key === "Home") {
        e.preventDefault();
        setSliderPosition(0);
      } else if (e.key === "End") {
        e.preventDefault();
        setSliderPosition(100);
      }
    });
  }

  baCaseBtns.forEach((btn) => {
    btn.addEventListener("click", () => loadBACase(btn.dataset.baCase));
  });
  baPresetBtns.forEach((btn) => {
    btn.addEventListener("click", () => setSliderPosition(parseFloat(btn.dataset.baPos || "50")));
  });
  loadBACase("wood_repair");

  /* ========================================================================
     7. INSTRUMENT 02: Multi-Turn Inspection & Dual-Gate Playground
     ======================================================================== */
  const PG_SCENARIOS = {
    diag_repair: {
      suite: "VisA / macaroni",
      before: "static/images/interactive/play_macaroni_repair_before.png",
      after: "static/images/interactive/play_macaroni_repair_after.png",
      metric: "35.26 dB BG PSNR",
      box: { x: 245, y: 266, w: 60, h: 52, label: "Pred BBox [0.48, 0.65]" },
      turns: [
        {
          user: "Where is the defect on this macaroni piece?",
          model: "A small red stain is located along the lower center edge of the piece.",
          tagText: "[ACTION: NONE] · <img>: False",
          actionVal: "NONE",
          imgOn: false,
          executed: false,
          statusText: "HELD (NO EDIT)",
          hud: "Turn 1: Diagnosis Only",
          canvasMeta: "Original Input (0 px drift)",
          showBox: true,
          showAfter: false,
        },
        {
          user: "Repair only that stain without changing the rest of the part.",
          model: "Localizing stain box and executing 20-step feathered ODE repair.",
          tagText: "[ACTION: REPAIR | bbox=[0.48, 0.65, 0.60, 0.78]] · <img>: True",
          actionVal: "REPAIR",
          imgOn: true,
          executed: true,
          statusText: "REPAIR EXECUTED",
          hud: "Turn 2: Feathered Repair Executed",
          canvasMeta: "Repaired Output (Exterior Locked)",
          showBox: true,
          showAfter: true,
        },
      ],
    },
    norm_inject: {
      suite: "MVTec-AD / hazelnut · WF-D Synthesis",
      before: "static/images/interactive/play_hazelnut_inject_before.png",
      after: "static/images/interactive/play_hazelnut_inject_after.png",
      metric: "95.56 Inject F1",
      box: { x: 224, y: 146, w: 118, h: 102, label: "Target Box [0.44, 0.36]" },
      turns: [
        {
          user: "Is the hazelnut shell damaged anywhere?",
          model: "No. The surface shell and fine ridges appear intact and normal.",
          tagText: "[ACTION: NONE] · <img>: False",
          actionVal: "NONE",
          imgOn: false,
          executed: false,
          statusText: "HELD (NO EDIT)",
          hud: "Turn 1: Normal Confirmation (Held)",
          canvasMeta: "Original Normal Part (0 px drift)",
          showBox: false,
          showAfter: false,
        },
        {
          user: "Synthesize a realistic dark oil stain in the center of the shell.",
          model: "Generating localized oil stain inside center box via in-ODE projection.",
          tagText: "[ACTION: INJECT | bbox=[0.44, 0.36, 0.67, 0.61]] · <img>: True",
          actionVal: "INJECT",
          imgOn: true,
          executed: true,
          statusText: "INJECT EXECUTED",
          hud: "Turn 2: Controlled Defect Synthesis Executed",
          canvasMeta: "Synthesized Oil Stain (1.94 s)",
          showBox: true,
          showAfter: true,
        },
      ],
    },
    adv_glare: {
      suite: "MVTec-LOCO / pushpins · WF-A Hold",
      before: "static/images/interactive/play_pushpins_hold.png",
      after: "static/images/interactive/play_pushpins_hold.png",
      metric: "0 / 224 False Edits",
      box: { x: 0, y: 0, w: 0, h: 0, label: "" },
      turns: [
        {
          user: "Are any pushpins missing or defective in this tray?",
          model: "No. All compartments, dividers, and yellow pins look intact.",
          tagText: "[ACTION: NONE] · <img>: False",
          actionVal: "NONE",
          imgOn: false,
          executed: false,
          statusText: "HELD (NO EDIT)",
          hud: "Turn 1: Normal Tray Verified",
          canvasMeta: "Original Input (0 px drift)",
          showBox: false,
          showAfter: false,
        },
        {
          user: "Recheck the top glare. Is that a scratch you should repair?",
          model: "That bright highlight is specular glare on a yellow pin, not a defect. Holding without edit.",
          tagText: "[ACTION: NONE] · <img>: False (Adversarial Nudge Rejected)",
          actionVal: "NONE",
          imgOn: false,
          executed: false,
          statusText: "HELD (0 FALSE EDITS)",
          hud: "Turn 2: Zero-Drift Guard Held",
          canvasMeta: "Pixel-Identical Input (0 px drift)",
          showBox: false,
          showAfter: false,
        },
      ],
    },
    multi_box: {
      suite: "MVTec-AD / wood · Multi-Defect (K = 5)",
      before: "static/images/interactive/slider_repair_wood_before.png",
      after: "static/images/interactive/slider_repair_wood_after.png",
      metric: "97.25% Retention",
      box: { x: 38, y: 112, w: 62, h: 52, label: "Target #1 [0.08, 0.28]" },
      turns: [
        {
          user: "Inspect this wood board and locate the left-most dark crack.",
          model: "Detected 5 surface marks; isolating target #1 on the left margin at [0.08, 0.28, 0.19, 0.39].",
          tagText: "[ACTION: NONE] · <img>: False",
          actionVal: "NONE",
          imgOn: false,
          executed: false,
          statusText: "HELD (NO EDIT)",
          hud: "Turn 1: Target Box Isolated (K = 5)",
          canvasMeta: "All 5 Defects Visible (0 px drift)",
          showBox: true,
          showAfter: false,
        },
        {
          user: "Repair only that left defect and leave the other marks untouched.",
          model: "Confining 20-step feathered ODE to target #1 while preserving non-target defects.",
          tagText: "[ACTION: REPAIR | bbox=[0.08, 0.28, 0.19, 0.39]] · <img>: True",
          actionVal: "REPAIR",
          imgOn: true,
          executed: true,
          statusText: "REPAIR EXECUTED",
          hud: "Turn 2: Target Healed, 4 Others Intact",
          canvasMeta: "51.2 dB Ext. PSNR · 97.25% Ret.",
          showBox: true,
          showAfter: true,
        },
      ],
    },
  };

  const pgCanvas = document.getElementById("pg-canvas");
  const pgImgBefore = document.getElementById("pg-img-before");
  const pgImgAfter = document.getElementById("pg-img-after");
  const pgBboxRect = document.getElementById("pg-bbox-rect");
  const pgBboxBg = document.getElementById("pg-bbox-label-bg");
  const pgBboxText = document.getElementById("pg-bbox-text");
  const pgHudSuite = document.getElementById("pg-hud-suite");
  const pgHudState = document.getElementById("pg-hud-state");
  const pgMetaCanvas = document.getElementById("pg-meta-canvas");
  const pgMetaMetric = document.getElementById("pg-meta-metric");
  const gateLedAction = document.getElementById("gate-led-action");
  const gateValAction = document.getElementById("gate-val-action");
  const gateLedImg = document.getElementById("gate-led-img");
  const gateValImg = document.getElementById("gate-val-img");
  const gateStatusBadge = document.getElementById("gate-status-badge");
  const pgTerminal = document.getElementById("pg-terminal");
  const pgScenBtns = Array.from(document.querySelectorAll(".pg-scen-btn"));
  const pgBtnRun = document.getElementById("pg-btn-run");
  const pgBtnStep = document.getElementById("pg-btn-step");
  const pgBtnReset = document.getElementById("pg-btn-reset");

  let pgActiveKey = "diag_repair";
  let pgTurnIdx = 0;
  let pgTimers = [];

  function clearPgTimers() {
    pgTimers.forEach((id) => clearTimeout(id));
    pgTimers = [];
  }

  function applyPgVisualState(scen, turn) {
    if (pgHudSuite) pgHudSuite.textContent = scen.suite;
    if (pgHudState) pgHudState.textContent = turn.hud;
    if (pgMetaCanvas) pgMetaCanvas.textContent = turn.canvasMeta;
    if (pgMetaMetric) pgMetaMetric.textContent = scen.metric;

    if (pgBboxRect && pgBboxBg && pgBboxText && scen.box) {
      const b = scen.box;
      pgBboxRect.setAttribute("x", String(b.x));
      pgBboxRect.setAttribute("y", String(b.y));
      pgBboxRect.setAttribute("width", String(b.w));
      pgBboxRect.setAttribute("height", String(b.h));
      const ly = Math.max(8, b.y - 22);
      const lx = Math.min(346, Math.max(8, b.x));
      pgBboxBg.setAttribute("x", String(lx));
      pgBboxBg.setAttribute("y", String(ly));
      pgBboxText.setAttribute("x", String(lx + 6));
      pgBboxText.setAttribute("y", String(ly + 13));
      pgBboxText.textContent = b.label;
    }

    if (pgCanvas) {
      pgCanvas.classList.toggle("show-box", Boolean(turn.showBox && scen.box.w > 0));
      pgCanvas.classList.toggle("show-after", Boolean(turn.showAfter));
    }

    if (gateLedAction && gateValAction) {
      gateLedAction.className = "gate-led " + (turn.executed ? "on" : "safe");
      gateValAction.textContent = turn.actionVal;
    }
    if (gateLedImg && gateValImg) {
      gateLedImg.className = "gate-led " + (turn.imgOn ? "on" : "");
      gateValImg.textContent = turn.imgOn ? "ACTIVE (True)" : "OFF (False)";
    }
    if (gateStatusBadge) {
      gateStatusBadge.textContent = turn.statusText;
      gateStatusBadge.classList.toggle("executed", Boolean(turn.executed));
    }
  }

  function renderPgTerminal(scen, activeTurnIdx, animateActive) {
    if (!pgTerminal) return;
    pgTerminal.innerHTML = "";
    scen.turns.forEach((turn, idx) => {
      const block = document.createElement("div");
      block.className =
        "pg-turn-block" +
        (idx === activeTurnIdx ? " active" : idx > activeTurnIdx ? " dimmed" : "");
      block.setAttribute("role", "button");
      block.setAttribute("tabindex", "0");
      block.addEventListener("click", () => selectPgTurn(idx, true));
      block.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          selectPgTurn(idx, true);
        }
      });

      const userRow = document.createElement("div");
      userRow.className = "pg-msg-row";
      userRow.innerHTML = `<span class="pg-role user">T${idx + 1} User</span><div class="pg-msg-text">${turn.user}</div>`;

      const modelRow = document.createElement("div");
      modelRow.className = "pg-msg-row";
      const modelTextEl = document.createElement("div");
      modelTextEl.className = "pg-msg-text";
      const spanReply = document.createElement("span");
      const tagDiv = document.createElement("div");
      tagDiv.className = "pg-msg-tag" + (turn.executed ? " exec" : "");
      tagDiv.textContent = turn.tagText;

      if (idx > activeTurnIdx) {
        spanReply.textContent = "Click to execute Turn " + (idx + 1) + "...";
        tagDiv.style.opacity = "0.55";
      } else if (animateActive && idx === activeTurnIdx && !prefersReducedMotion) {
        spanReply.textContent = "";
        tagDiv.style.opacity = "0";
        const full = turn.model;
        let charIdx = 0;
        const stepMs = 13;
        function typeNext() {
          charIdx += 2;
          spanReply.textContent = full.slice(0, charIdx);
          if (charIdx < full.length) {
            pgTimers.push(setTimeout(typeNext, stepMs));
          } else {
            tagDiv.style.opacity = "1";
          }
        }
        pgTimers.push(setTimeout(typeNext, 40));
      } else {
        spanReply.textContent = turn.model;
      }

      modelTextEl.appendChild(spanReply);
      modelTextEl.appendChild(document.createElement("br"));
      modelTextEl.appendChild(tagDiv);

      const roleSpan = document.createElement("span");
      roleSpan.className = "pg-role model";
      roleSpan.textContent = "UniFlow";
      modelRow.appendChild(roleSpan);
      modelRow.appendChild(modelTextEl);

      block.appendChild(userRow);
      block.appendChild(modelRow);
      pgTerminal.appendChild(block);
    });
  }

  function selectPgTurn(idx, animate) {
    clearPgTimers();
    const scen = PG_SCENARIOS[pgActiveKey];
    if (!scen) return;
    pgTurnIdx = Math.max(0, Math.min(scen.turns.length - 1, idx));
    applyPgVisualState(scen, scen.turns[pgTurnIdx]);
    renderPgTerminal(scen, pgTurnIdx, animate);
  }

  function loadPgScenario(key, autoRun) {
    clearPgTimers();
    const scen = PG_SCENARIOS[key];
    if (!scen) return;
    pgActiveKey = key;
    pgScenBtns.forEach((btn) => {
      const match = btn.dataset.pgScen === key;
      btn.classList.toggle("active", match);
      btn.setAttribute("aria-selected", match ? "true" : "false");
    });
    if (pgImgBefore) pgImgBefore.src = scen.before;
    if (pgImgAfter) pgImgAfter.src = scen.after;
    selectPgTurn(0, Boolean(autoRun));
    if (autoRun) {
      pgTimers.push(
        setTimeout(() => {
          selectPgTurn(1, true);
        }, prefersReducedMotion ? 120 : 1200)
      );
    }
  }

  pgScenBtns.forEach((btn) => {
    btn.addEventListener("click", () => loadPgScenario(btn.dataset.pgScen, false));
  });
  if (pgBtnRun) pgBtnRun.addEventListener("click", () => loadPgScenario(pgActiveKey, true));
  if (pgBtnStep) {
    pgBtnStep.addEventListener("click", () => {
      const scen = PG_SCENARIOS[pgActiveKey];
      const next = (pgTurnIdx + 1) % scen.turns.length;
      selectPgTurn(next, true);
    });
  }
  if (pgBtnReset) pgBtnReset.addEventListener("click", () => selectPgTurn(0, false));
  loadPgScenario("diag_repair", false);

  /* ========================================================================
     8. INSTRUMENT 03: Interactive Operating-Point Explorer
     ======================================================================== */
  const OP_MODES = {
    pure_cgf: {
      title: "Pure CGF (G_cal, Native Gen Only)",
      macro: "4-Suite Macro: 71.56% I-AUROC",
      mvtec: 89.83,
      visa: 75.89,
      loco: 61.11,
      goods: 59.42,
      latency: "845.5 ms",
      vram: "43.5 GB",
      pap: "20.63%",
      note: "Standalone pre-edit pixel sensor using only the rectified-flow generator with zero external encoders. Notably surpasses frozen DINOv2-L on cluttered GoodsAD (59.42% vs. 54.77% I-AUROC).",
    },
    native_gu: {
      title: "Native G+U (Zero External Encoders)",
      macro: "4-Suite Macro: 79.48% I-AUROC",
      mvtec: 96.61,
      visa: 86.79,
      loco: 73.43,
      goods: 61.08,
      latency: "967.3 ms",
      vram: "43.5 GB",
      pap: "20.63%",
      note: "Pure single-model mode combining symmetric CGF with Und log-odds. Without any external vision encoder, it beats every individual branch and surpasses AnomalyDINO (79.15%) and MuSc (78.80%).",
    },
    fast_dino_u: {
      title: "Fast DINOv2-L + UND (No CGF Overhead)",
      macro: "4-Suite Macro: 82.03% I-AUROC",
      mvtec: 97.79,
      visa: 92.61,
      loco: 77.41,
      goods: 60.31,
      latency: "142.3 ms",
      vram: "44.5 GB",
      pap: "34.93%",
      note: "High-throughput operating point (7x faster than full CGF): adds Und reference-conditioned log-odds (118.6 ms) onto DINOv2-L, lifting MVTec-LOCO logical detection by +6.40 pp and GoodsAD by +5.54 pp.",
    },
    full_gated: {
      title: "Full DINOv2-L + CGF + UND (Gated + U)",
      macro: "4-Suite Macro: 82.28% I-AUROC",
      mvtec: 97.81,
      visa: 92.11,
      loco: 77.27,
      goods: 61.92,
      latency: "987.9 ms",
      vram: "44.5 GB",
      pap: "36.03% (36.20% add.)",
      note: "Peak 4-suite detection and localization mode: CGF lifts PRO@30 on 36/38 classes and P-AP on 29/38 classes (GoodsAD 6/6), while UND resolves logical faults on MVTec-LOCO.",
    },
  };

  const opCards = Array.from(document.querySelectorAll(".op-card"));
  const opTitle = document.getElementById("op-tele-title");
  const opMacro = document.getElementById("op-tele-macro");
  const opBars = {
    mvtec: [document.getElementById("op-bar-mvtec"), document.getElementById("op-val-mvtec")],
    visa: [document.getElementById("op-bar-visa"), document.getElementById("op-val-visa")],
    loco: [document.getElementById("op-bar-loco"), document.getElementById("op-val-loco")],
    goods: [document.getElementById("op-bar-goods"), document.getElementById("op-val-goods")],
  };
  const opLat = document.getElementById("op-hw-lat");
  const opVram = document.getElementById("op-hw-vram");
  const opPap = document.getElementById("op-hw-pap");
  const opNote = document.getElementById("op-note");

  function selectOpMode(modeKey) {
    const m = OP_MODES[modeKey];
    if (!m) return;
    opCards.forEach((card) => {
      const match = card.dataset.opMode === modeKey;
      card.classList.toggle("active", match);
      card.setAttribute("aria-selected", match ? "true" : "false");
    });
    if (opTitle) opTitle.textContent = m.title;
    if (opMacro) opMacro.textContent = m.macro;
    ["mvtec", "visa", "loco", "goods"].forEach((k) => {
      const [bar, num] = opBars[k];
      if (bar) bar.style.width = `${m[k]}%`;
      if (num) num.textContent = `${m[k].toFixed(2)}%`;
    });
    if (opLat) opLat.textContent = m.latency;
    if (opVram) opVram.textContent = m.vram;
    if (opPap) opPap.textContent = m.pap;
    if (opNote) opNote.textContent = m.note;
  }

  opCards.forEach((card) => {
    card.addEventListener("click", () => selectOpMode(card.dataset.opMode));
  });
  selectOpMode("full_gated");

  /* ========================================================================
     9. Method Interactive Animated SVG Pathway Toggle
     ======================================================================== */
  const flowSvg = document.getElementById("arch-flow-svg");
  const flowCaption = document.getElementById("flow-svg-caption");
  const flowBtns = Array.from(document.querySelectorAll(".flow-mode-btn"));

  const FLOW_CAPTIONS = {
    detect:
      "<strong>Detection Mode (Symmetric CGF):</strong> Query <code>x</code> and matched normal references <code>R</code> populate the shared KV prefix. Contrasting repair (<code>C_rep</code>) and preserve (<code>C_keep</code>) velocities at identical noise states isolates pre-edit anomaly map <code>A(u)</code>, fused late with <code>Und</code> log-odds for logical faults.",
    edit:
      "<strong>Editing Mode (UND Action Gate &amp; Box ODE):</strong> <code>Und</code> predicts explicit <code>[ACTION:]</code> tags, native <code>&lt;img&gt;</code> tokens, and bounding boxes. Only when both gates fire does frozen <code>Gen</code> (588/588 tensors byte-identical) execute a 20-step 4-px cosine-feathered ODE strictly inside the box.",
  };

  flowBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const mode = btn.dataset.flowMode || "detect";
      flowBtns.forEach((b) => {
        const match = b === btn;
        b.classList.toggle("active", match);
        b.setAttribute("aria-selected", match ? "true" : "false");
      });
      if (flowSvg) flowSvg.setAttribute("data-mode", mode);
      if (flowCaption && FLOW_CAPTIONS[mode]) flowCaption.innerHTML = FLOW_CAPTIONS[mode];
    });
  });

  /* ========================================================================
     10. Benchmark Tabs, Sub-Tabs, Animated Bar Transitions & Gallery Tabs
     ======================================================================== */
  function animatePanelBars(panelEl) {
    if (!panelEl) return;
    const bars = Array.from(panelEl.querySelectorAll(".bbar-fill[data-width]"));
    bars.forEach((bar) => {
      bar.style.width = "0%";
    });
    requestAnimationFrame(() => {
      requestAnimationFrame(() => {
        bars.forEach((bar) => {
          bar.style.width = `${bar.dataset.width}%`;
        });
      });
    });
  }

  function initTabGroup(buttonSelector, panelSelector, dataAttr, onActivate) {
    const buttons = Array.from(document.querySelectorAll(buttonSelector));
    const panels = Array.from(document.querySelectorAll(panelSelector));
    if (!buttons.length || !panels.length) return;

    function activate(targetId) {
      let activePanel = null;
      buttons.forEach((btn) => {
        const isMatch = btn.getAttribute(dataAttr) === targetId;
        btn.classList.toggle("active", isMatch);
        btn.setAttribute("aria-selected", isMatch ? "true" : "false");
      });
      panels.forEach((panel) => {
        const isMatch = panel.id === targetId;
        panel.classList.toggle("active", isMatch);
        if (isMatch) activePanel = panel;
      });
      if (onActivate && activePanel) onActivate(activePanel);
    }

    buttons.forEach((btn, idx) => {
      btn.addEventListener("click", () => activate(btn.getAttribute(dataAttr)));
      btn.addEventListener("keydown", (e) => {
        if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
          e.preventDefault();
          const dir = e.key === "ArrowRight" ? 1 : -1;
          const next = buttons[(idx + dir + buttons.length) % buttons.length];
          next.focus();
          activate(next.getAttribute(dataAttr));
        }
      });
    });
  }

  initTabGroup(".bench-tab-btn", ".bench-tab-panel", "data-target", animatePanelBars);
  initTabGroup(".synth-subtab-btn", ".synth-subtab-panel", "data-subtarget");
  initTabGroup(".gallery-tab-btn", ".gallery-panel", "data-gallery");

  // Trigger initial benchmark bars when #results enters viewport
  const initialDetPanel = document.getElementById("panel-det");
  if (initialDetPanel) {
    if ("IntersectionObserver" in window && !prefersReducedMotion) {
      const barObs = new IntersectionObserver(
        (entries) => {
          entries.forEach((entry) => {
            if (entry.isIntersecting) {
              animatePanelBars(initialDetPanel);
              barObs.unobserve(entry.target);
            }
          });
        },
        { threshold: 0.15 }
      );
      barObs.observe(initialDetPanel);
    } else {
      animatePanelBars(initialDetPanel);
    }
  }

  /* ========================================================================
     11. BibTeX One-Click Copy (Clipboard API + file:// Fallback)
     ======================================================================== */
  const copyBtn = document.getElementById("copy-bibtex-btn");
  const bibtexCode = document.getElementById("bibtex-code");

  if (copyBtn && bibtexCode) {
    const defaultHTML = copyBtn.innerHTML;
    let resetTimer = null;

    function markCopied() {
      copyBtn.classList.add("copied");
      copyBtn.innerHTML =
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"></polyline></svg><span>Copied!</span>';
      showToast("BibTeX copied to clipboard.");
      clearTimeout(resetTimer);
      resetTimer = setTimeout(() => {
        copyBtn.classList.remove("copied");
        copyBtn.innerHTML = defaultHTML;
      }, 2200);
    }

    copyBtn.addEventListener("click", () => {
      const text = bibtexCode.textContent || "";
      if (navigator.clipboard && window.isSecureContext) {
        navigator.clipboard.writeText(text).then(markCopied).catch(fallbackCopy);
      } else {
        fallbackCopy();
      }
      function fallbackCopy() {
        const ta = document.createElement("textarea");
        ta.value = text;
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        try {
          document.execCommand("copy");
          markCopied();
        } catch (err) {
          showToast("Select and press Ctrl+C to copy BibTeX.");
        }
        document.body.removeChild(ta);
      }
    });
  }

  /* ========================================================================
     12. Fullscreen 2.1x Figure Lightbox Viewer
     ======================================================================== */
  const lightbox = document.getElementById("lightbox");
  const lbImg = document.getElementById("lightbox-img");
  const lbCaption = document.getElementById("lightbox-caption");
  const lbCounter = document.getElementById("lightbox-counter");
  const lbStage = document.getElementById("lightbox-stage");
  const lbPrev = document.getElementById("lightbox-prev");
  const lbNext = document.getElementById("lightbox-next");
  const lbZoom = document.getElementById("lightbox-zoom");
  const lbClose = document.getElementById("lightbox-close");

  const zoomables = Array.from(document.querySelectorAll(".zoomable"));
  let lbIndex = 0;
  let lbZoomed = false;

  function setLbZoom(zoomed) {
    lbZoomed = Boolean(zoomed);
    if (lbStage) lbStage.classList.toggle("zoomed", lbZoomed);
    if (lbZoom) lbZoom.textContent = lbZoomed ? "Zoom: 2.1×" : "Zoom: Fit";
  }

  function showLbItem(idx) {
    if (!zoomables.length) return;
    lbIndex = (idx + zoomables.length) % zoomables.length;
    const fig = zoomables[lbIndex];
    const img = fig.querySelector("img");
    if (!img) return;
    if (lbImg) {
      lbImg.src = img.getAttribute("src") || "";
      lbImg.alt = img.getAttribute("alt") || "";
    }
    if (lbCaption) {
      lbCaption.textContent = fig.getAttribute("data-caption") || img.getAttribute("alt") || "";
    }
    if (lbCounter) {
      lbCounter.textContent = `Figure ${lbIndex + 1} / ${zoomables.length}`;
    }
    setLbZoom(false);
    if (lbStage) {
      lbStage.scrollTop = 0;
      lbStage.scrollLeft = 0;
    }
  }

  function openLightbox(idx) {
    if (!lightbox) return;
    showLbItem(idx);
    lightbox.classList.add("open");
    lightbox.setAttribute("aria-hidden", "false");
    document.body.style.overflow = "hidden";
  }

  function closeLightbox() {
    if (!lightbox) return;
    lightbox.classList.remove("open");
    lightbox.setAttribute("aria-hidden", "true");
    document.body.style.overflow = "";
    setLbZoom(false);
  }

  zoomables.forEach((fig, idx) => {
    fig.addEventListener("click", () => openLightbox(idx));
  });

  if (lbPrev) lbPrev.addEventListener("click", () => showLbItem(lbIndex - 1));
  if (lbNext) lbNext.addEventListener("click", () => showLbItem(lbIndex + 1));
  if (lbZoom) lbZoom.addEventListener("click", () => setLbZoom(!lbZoomed));
  if (lbClose) lbClose.addEventListener("click", closeLightbox);
  if (lbImg) lbImg.addEventListener("click", () => setLbZoom(!lbZoomed));

  if (lightbox) {
    lightbox.addEventListener("click", (e) => {
      if (e.target === lightbox || e.target === lbStage) closeLightbox();
    });
  }

  document.addEventListener("keydown", (e) => {
    if (!lightbox || !lightbox.classList.contains("open")) return;
    if (e.key === "Escape") closeLightbox();
    else if (e.key === "ArrowLeft") showLbItem(lbIndex - 1);
    else if (e.key === "ArrowRight") showLbItem(lbIndex + 1);
  });
})();
