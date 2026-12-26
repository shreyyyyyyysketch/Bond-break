/* BondBreak — Reaction Studio Frontend Controller
 * - Warm editorial parchment studio + Rowan-inspired crisp 3Dmol.js rendering
 * - Real SSE progress streaming with Last-Event-ID resume & polling fallback (NO fake timers)
 * - GPU waiting room UI ("Position #X in GPU queue...")
 * - Multi-step mechanism decomposition cards (e.g., Aldol Condensation)
 * - Alvarez dual-threshold solid + dashed partial-bond cylinders
 * - Interactive SVG gas-vs-solvated energy profile synced to trajectory scrubber
 * - Resize-reactive mobile detection: 30 FPS cap + reduced cylinder tessellation
 * - One-click client-side exports: .mp4/.webm, .gif, .csv, .xyz
 */

// ── API Base Detection ────────────────────────────────────────────────────────
const API_BASE = window.BONDBREAK_API_BASE || (
  location.protocol === 'file:' ? 'http://localhost:8000' : ''
);

// ── Mobile Detection & Resize-Reactive Quality Profile ────────────────────────
function detectMobileProfile() {
  return (
    /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent || '') ||
    (window.matchMedia && window.matchMedia('(pointer: coarse)').matches) ||
    window.innerWidth <= 640
  );
}

let isMobile = detectMobileProfile();
let targetFps = isMobile ? 30 : 60;
let minRenderIntervalMs = Math.round(1000 / targetFps);

function updatePerfProfile() {
  isMobile = detectMobileProfile();
  targetFps = isMobile ? 30 : 60;
  minRenderIntervalMs = Math.round(1000 / targetFps);
  const pill = document.getElementById('mobilePerfPill');
  if (!pill) return;
  if (isMobile) {
    pill.textContent = '30 FPS (mobile)';
  } else {
    pill.textContent = '60 FPS';
  }
}

// ── Rowan-Inspired CPK Palette & Radii ────────────────────────────────────────
const ELEMENT_STYLE = {
  H:  { color: '#f3ede0', radius: 0.20, vdw: 1.05 },
  B:  { color: '#e29898', radius: 0.34, vdw: 1.60 },
  C:  { color: '#9a9285', radius: 0.33, vdw: 1.52 },
  N:  { color: '#5c84ea', radius: 0.32, vdw: 1.40 },
  O:  { color: '#e05248', radius: 0.31, vdw: 1.36 },
  F:  { color: '#6cc949', radius: 0.27, vdw: 1.30 },
  Si: { color: '#d2ae60', radius: 0.41, vdw: 1.75 },
  P:  { color: '#ea8630', radius: 0.37, vdw: 1.62 },
  S:  { color: '#e0b83a', radius: 0.37, vdw: 1.62 },
  Cl: { color: '#4cb55c', radius: 0.36, vdw: 1.56 },
  Br: { color: '#c4583b', radius: 0.40, vdw: 1.66 },
  I:  { color: '#9869c9', radius: 0.44, vdw: 1.76 },
  Na: { color: '#8f72e8', radius: 0.44, vdw: 1.85 },
  K:  { color: '#8558d6', radius: 0.48, vdw: 2.00 },
  Ca: { color: '#4cb55c', radius: 0.46, vdw: 1.90 },
  Fe: { color: '#e07b3a', radius: 0.44, vdw: 1.80 },
  Cu: { color: '#d28a44', radius: 0.42, vdw: 1.72 },
  Zn: { color: '#8b97a6', radius: 0.42, vdw: 1.72 },
  default: { color: '#b8afa0', radius: 0.34, vdw: 1.50 },
};

const SOLID_BOND_COLOR = '#a39b8d';
const FORMING_COLOR = '#7fa088';
const BREAKING_COLOR = '#b33b2e';
const PARTIAL_COLOR = '#5f7382';
const VIEWPORT_BG = '#141210';

const RENDER_MODES = [
  { key: 'ball_stick', label: 'Ball & Stick' },
  { key: 'stick', label: 'Stick' },
  { key: 'spacefill', label: 'Spacefill' },
];

const STAGE_ORDER = [
  { key: 'queued', label: 'Queue' },
  { key: 'gatekeeper', label: 'RDKit Gate' },
  { key: 'mapping_3d', label: 'AAM + 3D Dock' },
  { key: 'calculator', label: 'MLIP / Solv' },
  { key: 'ts_fast_lane', label: 'Fast Lane' },
  { key: 'geodesic', label: 'Geodesic' },
  { key: 'ci_neb', label: 'CI-NEB' },
  { key: 'sella_refine', label: 'Sella TS' },
  { key: 'hessian_check', label: 'Hessian 1-imag' },
  { key: 'irc', label: 'Bidirectional IRC' },
  { key: 'solvation_sp', label: 'xTB-ALPB SP' },
  { key: 'smoothing', label: 'Alvarez Bonds' },
  { key: 'done', label: 'Done' },
];

const CHART = { vbW: 340, vbH: 170, left: 38, right: 332, top: 16, bottom: 142 };
const SPEED_STEPS = [1, 2, 5, 10];

// ── Mutable State ─────────────────────────────────────────────────────────────
let viewer = null;
let rafId = null;
let isPlaying = false;
let lastAnimTick = 0;
let speedMultiplier = 2;
let currentFrameDelayMs = 110;
let frameIndex = 0;
let renderModeIdx = 0;
let forceRecompute = false;

let activeResult = null;
let activePlan = null;
let activeBondPairs = [];
let activeChartMeta = null;
let isScrubbingChart = false;

let activeEventSource = null;
let pollTimer = null;
let elapsedTimer = null;
let jobStartMs = 0;
let lastEventId = '0-0';
let activeJobId = null;
let chatHistory = [];
let cameraInitialized = false;
let exportToastTimer = null;

// ── Initialization & Event Wiring ─────────────────────────────────────────────
window.addEventListener('DOMContentLoaded', () => {
  updatePerfProfile();
  window.addEventListener('resize', () => {
    updatePerfProfile();
    if (viewer) {
      viewer.resize();
      viewer.render();
    }
  });

  // Topbar health dot toggles live SSE queue panel
  document.getElementById('tickerPill').addEventListener('click', () => {
    const qp = document.getElementById('queuePanel');
    if (activeJobId || !qp.hidden) {
      qp.hidden = !qp.hidden;
    }
  });

  // Popover helper (Recent, Export, Options, Style)
  const popovers = [
    { btn: document.getElementById('recentMenuBtn'), menu: document.getElementById('recentDropdown') },
    { btn: document.getElementById('exportMenuBtn'), menu: document.getElementById('exportDropdown') },
    { btn: document.getElementById('optionsMenuBtn'), menu: document.getElementById('optionsMenu') },
    { btn: document.getElementById('styleMenuBtn'), menu: document.getElementById('stylePopover') },
  ].filter((p) => p.btn && p.menu);
  const closeAllPopovers = (exceptMenu = null) => {
    popovers.forEach(({ btn, menu }) => {
      if (menu !== exceptMenu && !menu.hidden) {
        menu.hidden = true;
        btn.setAttribute('aria-expanded', 'false');
      }
    });
  };
  popovers.forEach(({ btn, menu }) => {
    btn.addEventListener('click', (e) => {
      e.stopPropagation();
      const willOpen = menu.hidden;
      closeAllPopovers(willOpen ? menu : null);
      menu.hidden = !willOpen;
      btn.setAttribute('aria-expanded', String(willOpen));
    });
    menu.addEventListener('click', (e) => e.stopPropagation());
  });
  document.addEventListener('click', () => closeAllPopovers());

  document.querySelectorAll('[data-export]').forEach((btn) => {
    btn.addEventListener('click', () => {
      closeAllPopovers();
      const kind = btn.dataset.export;
      if (kind === 'video') exportVideo();
      else if (kind === 'gif') exportGIF();
      else if (kind === 'csv') exportCSV();
      else if (kind === 'xyz') exportXYZ();
      else if (kind === 'share') sharePermalink();
    });
  });

  // Style mode options inside gear popover
  document.querySelectorAll('[data-render-mode]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const modeKey = btn.dataset.renderMode;
      const idx = RENDER_MODES.findIndex((m) => m.key === modeKey);
      if (idx >= 0) renderModeIdx = idx;
      document.querySelectorAll('[data-render-mode]').forEach((b) => {
        b.classList.toggle('active', b.dataset.renderMode === modeKey);
      });
      if (activeResult) renderFrame(frameIndex);
    });
  });

  // AI Chemist Drawer toggle
  document.getElementById('aiDrawerBtn').addEventListener('click', () => toggleAiDrawer());
  document.getElementById('closeAiBtn').addEventListener('click', () => toggleAiDrawer(false));

  // Command bar controls
  const rxnInput = document.getElementById('rxnInput');
  rxnInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') handleSimulate();
  });
  rxnInput.addEventListener('input', () => {
    document.querySelectorAll('.preset-chip').forEach((c) => c.classList.remove('active'));
  });

  const bypassBtn = document.getElementById('forceRecomputeBtn');
  bypassBtn.addEventListener('click', () => {
    forceRecompute = !forceRecompute;
    bypassBtn.setAttribute('aria-pressed', String(forceRecompute));
  });

  document.getElementById('decomposeBtn').addEventListener('click', () => handleDecompose());
  document.getElementById('simulateBtn').addEventListener('click', () => handleSimulate());

  // Quiet preset links populate input + solvent cleanly without cluttering status
  document.querySelectorAll('.preset-chip').forEach((chip) => {
    chip.addEventListener('click', () => {
      document.querySelectorAll('.preset-chip').forEach((c) => c.classList.remove('active'));
      chip.classList.add('active');
      rxnInput.value = chip.dataset.rxn || '';
      const solventSel = document.getElementById('solventSelect');
      if (chip.dataset.solvent) solventSel.value = chip.dataset.solvent;
      setStatus('');
    });
  });

  // Multi-step band controls
  document.getElementById('runAllStepsBtn').addEventListener('click', runAllStepsSequentially);
  document.getElementById('closeStepsBtn').addEventListener('click', () => {
    document.getElementById('stepsPanel').hidden = true;
  });
  document.getElementById('splitStepwiseBtn').addEventListener('click', applyStepwiseSuggestion);

  // Queue / SSE band controls
  document.getElementById('toggleLogBtn').addEventListener('click', () => {
    const log = document.getElementById('logDrawer');
    log.hidden = !log.hidden;
  });
  document.getElementById('closeQueueBtn').addEventListener('click', () => {
    document.getElementById('queuePanel').hidden = true;
  });

  // Viewport controls (Rowan-style corner icons)
  document.getElementById('fullscreenBtn').addEventListener('click', () => {
    const wrap = document.getElementById('viewportWrap');
    if (document.fullscreenElement) {
      document.exitFullscreen?.();
    } else {
      wrap.requestFullscreen?.();
    }
  });
  document.addEventListener('fullscreenchange', () => {
    if (viewer) {
      setTimeout(() => {
        viewer.resize();
        viewer.zoomTo();
        viewer.render();
      }, 120);
    }
  });

  document.getElementById('resetViewBtn').addEventListener('click', () => {
    if (viewer) {
      viewer.zoomTo();
      viewer.render();
    }
  });

  // Scrubber & single speed cycle button
  document.getElementById('playBtn').addEventListener('click', togglePlay);
  document.getElementById('scrubber').addEventListener('input', (e) => scrubTo(e.target.value));
  const speedBtn = document.getElementById('speedCycleBtn');
  speedBtn.addEventListener('click', () => {
    const nextIdx = (SPEED_STEPS.indexOf(speedMultiplier) + 1) % SPEED_STEPS.length;
    const nextSpeed = SPEED_STEPS[nextIdx];
    updateSpeed(nextSpeed);
    speedBtn.textContent = `${nextSpeed}x`;
  });
  updateSpeed(2);

  // Interactive SVG energy chart scrubbing (bound once)
  const svg = document.getElementById('energySvg');
  const scrubFromPointer = (evt) => {
    if (!activeResult || !activeChartMeta) return;
    const rect = svg.getBoundingClientRect();
    const svgX = ((evt.clientX - rect.left) / Math.max(rect.width, 1)) * CHART.vbW;
    const t = Math.max(0, Math.min(1, (svgX - CHART.left) / (CHART.right - CHART.left)));
    scrubTo(Math.round(t * (activeResult.frames.length - 1)));
  };
  svg.addEventListener('pointerdown', (e) => {
    if (!activeResult) return;
    isScrubbingChart = true;
    svg.setPointerCapture?.(e.pointerId);
    scrubFromPointer(e);
  });
  svg.addEventListener('pointermove', (e) => {
    if (isScrubbingChart) scrubFromPointer(e);
  });
  svg.addEventListener('pointerup', () => { isScrubbingChart = false; });
  svg.addEventListener('pointercancel', () => { isScrubbingChart = false; });

  // AI Chemist form & starter chips
  document.getElementById('chatForm').addEventListener('submit', (e) => {
    e.preventDefault();
    askGroq();
  });
  bindStarterChips();

  initViewer();
  fetchHealth();
  renderRecentMenu();

  const recentBtn = document.getElementById('recentMenuBtn');
  if (recentBtn) {
    recentBtn.addEventListener('click', () => renderRecentMenu());
  }

  const compareSel = document.getElementById('compareSolventSelect');
  if (compareSel) {
    compareSel.addEventListener('change', () => {
      runSolventCompare(compareSel.value);
    });
  }

  const shareMatch = location.pathname.match(/^\/r\/([a-f0-9]{16,64})$/i);
  if (shareMatch) {
    loadSharedReaction(shareMatch[1]);
  } else {
    const params = new URLSearchParams(location.search);
    const presetRxn = params.get('preset');
    const presetSolvent = params.get('solvent');
    if (presetRxn) {
      document.getElementById('rxnInput').value = presetRxn;
      if (presetSolvent) {
        const sSel = document.getElementById('solventSelect');
        if ([...sSel.options].some((o) => o.value === presetSolvent)) {
          sSel.value = presetSolvent;
        }
      }
      handleSimulate();
    }
  }
});

function toggleAiDrawer(forceState) {
  const drawer = document.getElementById('aiDrawer');
  const btn = document.getElementById('aiDrawerBtn');
  const nextOpen = typeof forceState === 'boolean' ? forceState : drawer.hidden;
  drawer.hidden = !nextOpen;
  btn.setAttribute('aria-expanded', String(nextOpen));
}

function bindStarterChips() {
  document.querySelectorAll('#aiStarters .starter-chip').forEach((chip) => {
    chip.onclick = () => {
      document.getElementById('chatInput').value = chip.textContent.trim();
      askGroq();
    };
  });
}

async function fetchHealth() {
  const dot = document.getElementById('backendDot');
  const pill = document.getElementById('backendPill');
  const ticker = document.getElementById('tickerPill');
  const summary = document.getElementById('backendSummary');
  try {
    const res = await fetch(`${API_BASE}/health`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const h = await res.json();
    const txt = `${h.worker_backend} · ${h.mlip_backend} · q:${h.queue_length}`;
    dot.className = 'dot ok';
    pill.textContent = txt;
    ticker.title = `Connected: ${txt}`;
    if (summary) summary.textContent = `${h.worker_backend} (q:${h.queue_length})`;
  } catch {
    dot.className = 'dot error';
    pill.textContent = 'API offline';
    ticker.title = 'API offline';
    if (summary) summary.textContent = 'Offline';
  }
}

function setStatus(msg, cls = '') {
  const el = document.getElementById('statusLine');
  el.className = cls ? `status-line ${cls}` : 'status-line';
  el.innerHTML = msg;
}

function setButtonsBusy(busy) {
  document.getElementById('simulateBtn').disabled = busy;
  document.getElementById('decomposeBtn').disabled = busy;
}

function setExportEnabled(enabled) {
  document.getElementById('exportMenuBtn').disabled = !enabled;
}

function stopActiveStreams() {
  if (activeEventSource) {
    activeEventSource.close();
    activeEventSource = null;
  }
  if (pollTimer) {
    clearInterval(pollTimer);
    pollTimer = null;
  }
  if (elapsedTimer) {
    clearInterval(elapsedTimer);
    elapsedTimer = null;
  }
}

// ── Decomposition & Simulation Dispatch ───────────────────────────────────────
async function handleDecompose() {
  const rxn = document.getElementById('rxnInput').value.trim();
  if (!rxn) return;
  const solvent = document.getElementById('solventSelect').value || null;

  stopActiveStreams();
  setStatus('<span class="spinner"></span>Analyzing reaction & decomposing elementary steps…');
  setButtonsBusy(true);

  try {
    const res = await fetch(`${API_BASE}/api/decompose`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ reaction: rxn, solvent }),
    });
    const data = await safeParseJson(res);
    if (!res.ok) {
      const errMsg = data?.detail?.error || data?.error || `HTTP ${res.status} ${res.statusText}`;
      setStatus(`Error: ${escapeHtml(errMsg)}`, 'error');
      return;
    }

    activePlan = data;
    renderPlanSteps(data);
    setStatus(
      `Decomposed into ${data.elementary_steps.length} elementary step(s) via ${data.source}. Select a step to simulate.`,
      data.elementary_steps.length > 1 ? 'warn' : ''
    );
  } catch (e) {
    setStatus(`Network error calling /api/decompose: ${escapeHtml(e.message)}`, 'error');
  } finally {
    setButtonsBusy(false);
  }
}

async function handleSimulate() {
  const rxn = document.getElementById('rxnInput').value.trim();
  if (!rxn) return;
  const solvent = document.getElementById('solventSelect').value || null;

  stopActiveStreams();
  setButtonsBusy(true);

  // Fast path: explicit SMILES reaction skips LLM decomposition completely
  if (rxn.includes('>>')) {
    const parts = rxn.split('>>');
    const rSmiles = (parts[0] || '').trim();
    const pSmiles = (parts.slice(1).join('>>') || '').trim();
    if (!rSmiles || !pSmiles) {
      setStatus('Invalid SMILES reaction. Expected "reactants>>products".', 'error');
      setButtonsBusy(false);
      return;
    }
    const rawCharge = document.getElementById('chargeInput')?.value.trim();
    const rawSpin = document.getElementById('spinInput')?.value.trim();
    const payload = {
      reaction: rxn,
      reactant_smiles: rSmiles,
      product_smiles: pSmiles,
      solvent,
      force_recompute: forceRecompute,
    };
    if (rawCharge !== '' && rawCharge != null) {
      payload.total_charge = parseInt(rawCharge, 10);
    }
    if (rawSpin !== '' && rawSpin != null) {
      payload.spin_multiplicity = parseInt(rawSpin, 10);
    }
    try {
      await submitSimulatePayload(payload, rSmiles + ' >> ' + pSmiles);
    } finally {
      setButtonsBusy(false);
    }
    return;
  }

  // Natural-language path: decompose via Groq LLM first
  setStatus('<span class="spinner"></span>Parsing reaction & decomposing elementary steps…');
  try {
    const res = await fetch(`${API_BASE}/api/decompose`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ reaction: rxn, solvent }),
    });
    const data = await safeParseJson(res);
    if (!res.ok) {
      const errMsg = data?.detail?.error || data?.error || `HTTP ${res.status} ${res.statusText}`;
      setStatus(`Error: ${escapeHtml(errMsg)}`, 'error');
      return;
    }
    activePlan = data;
    renderPlanSteps(data);

    if (data.elementary_steps.length === 1) {
      await simulateStep(data.elementary_steps[0], data.reaction_name);
    } else {
      setStatus(
        `Multi-step mechanism (${data.elementary_steps.length} single-TS steps via ${data.source}). Pick a step or click "Run All Sequentially".`,
        'warn'
      );
    }
  } catch (e) {
    setStatus(`Network error calling /api/decompose: ${escapeHtml(e.message)}`, 'error');
  } finally {
    setButtonsBusy(false);
  }
}

function renderPlanSteps(plan) {
  const panel = document.getElementById('stepsPanel');
  const grid = document.getElementById('stepsGrid');
  const meta = document.getElementById('planMeta');
  grid.innerHTML = '';

  const chargeTxt = plan.total_charge >= 0 ? `+${plan.total_charge}` : `${plan.total_charge}`;
  meta.textContent = `${plan.reaction_name} · ${plan.elementary_steps.length} step(s) · ${plan.solvent} · q=${chargeTxt} · mult=${plan.spin_multiplicity}`;
  document.getElementById('planRationale').textContent = plan.rationale || '';
  document.getElementById('runAllStepsBtn').hidden = plan.elementary_steps.length <= 1;

  plan.elementary_steps.forEach((step) => {
    const card = document.createElement('div');
    card.className = 'step-card';
    card.id = `step-card-${step.step_index}`;
    const ionicTag = step.is_ionic
      ? '<span class="pill-tag ionic">Ionic · Δ-Solv</span>'
      : '<span class="pill-tag">Neutral</span>';
    card.innerHTML = `
      <div>
        <div class="step-card-head">
          <span class="step-card-title">Step ${step.step_index}: ${escapeHtml(step.name)}</span>
          ${ionicTag}
        </div>
        <div class="muted" style="font-size:11px;margin-top:4px;line-height:1.4;">${escapeHtml(step.description)}</div>
      </div>
      <div>
        <div class="step-card-smiles" style="margin-bottom:8px;">${escapeHtml(step.reactant_smiles)} &gt;&gt; ${escapeHtml(step.product_smiles)}</div>
        <div class="step-card-foot">
          <span class="muted">${escapeHtml(step.reaction_class.replace(/_/g, ' '))}</span>
          <button class="link-action" type="button">Simulate Step ${step.step_index} →</button>
        </div>
      </div>
    `;
    card.querySelector('button').addEventListener('click', () => simulateStep(step, plan.reaction_name));
    grid.appendChild(card);
  });

  panel.hidden = false;
}

function applyStepwiseSuggestion() {
  const sw = activeResult && activeResult.stepwise_suggestion;
  if (!sw || !sw.detected || !Array.isArray(sw.suggested_steps) || !sw.suggested_steps.length) return;

  const steps = sw.suggested_steps.map((s, idx) => ({
    step_index: s.step_index ?? (idx + 1),
    name: s.name || `Step ${idx + 1}`,
    description: s.description || '',
    reactant_smiles: s.reactant_smiles || '',
    product_smiles: s.product_smiles || '',
    total_charge: s.total_charge ?? 0,
    spin_multiplicity: s.spin_multiplicity ?? 1,
    solvent: s.solvent || activeResult.solvent || 'gas',
    reaction_class: s.reaction_class || 'stepwise',
    is_ionic: Boolean(s.is_ionic),
  }));
  const first = steps[0] || {};
  const mechLabel = sw.mechanism_type
    ? String(sw.mechanism_type).replace(/_/g, ' ').toUpperCase()
    : 'Stepwise';
  const plan = {
    reaction_name: `${activeResult.reaction_name || 'Reaction'} (${mechLabel})`,
    solvent: first.solvent || activeResult.solvent || 'gas',
    total_charge: first.total_charge ?? 0,
    spin_multiplicity: first.spin_multiplicity ?? 1,
    rationale: sw.reason || '',
    source: 'stepwise_detector',
    elementary_steps: steps,
  };
  activePlan = plan;
  renderPlanSteps(plan);
  document.getElementById('stepsPanel')?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

async function runAllStepsSequentially() {
  if (!activePlan || !activePlan.elementary_steps.length) return;
  for (const step of activePlan.elementary_steps) {
    setStatus(`<span class="spinner"></span>Running Step ${step.step_index}/${activePlan.elementary_steps.length}: ${escapeHtml(step.name)}…`);
    const ok = await simulateStep(step, activePlan.reaction_name, true);
    if (!ok) break;
  }
}

async function simulateStep(step, reactionName, waitCompletion = false) {
  stopActiveStreams();
  document.querySelectorAll('.step-card').forEach((c) => c.classList.remove('selected'));
  const card = document.getElementById(`step-card-${step.step_index}`);
  if (card) card.classList.add('selected');

  const solventOverride = document.getElementById('solventSelect').value || step.solvent;
  return await submitSimulatePayload({
    reaction: reactionName,
    reactant_smiles: step.reactant_smiles,
    product_smiles: step.product_smiles,
    total_charge: step.total_charge,
    spin_multiplicity: step.spin_multiplicity,
    solvent: solventOverride,
    reaction_class: step.reaction_class,
    is_ionic: step.is_ionic,
    step_index: step.step_index,
    force_recompute: forceRecompute,
  }, step.name, waitCompletion);
}

async function submitSimulatePayload(payload, label, waitCompletion = false) {
  setStatus(`<span class="spinner"></span>Validating "${escapeHtml(label)}" with RDKit Gatekeeper…`);
  try {
    const res = await fetch(`${API_BASE}/api/simulate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const data = await safeParseJson(res);

    if (res.status === 400) {
      setStatus(`Gatekeeper rejected (${escapeHtml(data.error_code)}): ${escapeHtml(data.error)}`, 'error');
      return false;
    }

    if (res.status === 200) {
      hideQueuePanel();
      onSimulationComplete(data);
      const prefix = data.is_barrierless ? 'Barrierless' : `Ea ${data.barrier_kcal.toFixed(2)} kcal/mol`;
      setStatus(`Cache hit · ${data.frame_count} frames · ${prefix} · ΔE ${fmtSigned(data.reaction_energy_kcal)} kcal/mol (${data.solvent})`);
      return true;
    }

    if (res.status === 202) {
      activeJobId = data.job_id;
      lastEventId = '0-0';
      showQueuePanel(data);
      return await connectSSEWithFallback(data.job_id, waitCompletion);
    }

    setStatus(`Unexpected response (${res.status}): ${escapeHtml(data.error || 'unknown error')}`, 'error');
    return false;
  } catch (e) {
    setStatus(`Connection error: ${escapeHtml(e.message)}`, 'error');
    return false;
  }
}

// ── GPU Waiting Room & Real SSE + Last-Event-ID + Polling Fallback ────────────
function showQueuePanel(accepted) {
  const panel = document.getElementById('queuePanel');
  panel.hidden = false;
  document.getElementById('logDrawer').textContent = '';
  document.getElementById('queueDot').className = 'dot pulse';
  document.getElementById('queueWorkerTag').textContent =
    `${accepted.worker_backend} · ${accepted.cache_key.slice(0, 10)}…`;
  document.getElementById('queueTitle').textContent =
    `Position #${accepted.queue_position} in GPU queue...`;
  document.getElementById('queueSub').textContent = `job ${accepted.job_id.slice(0, 8)} · connecting SSE`;
  updateProgressUI('queued', 0, `Position #${accepted.queue_position} in GPU queue...`, accepted.queue_position);

  jobStartMs = Date.now();
  if (elapsedTimer) clearInterval(elapsedTimer);
  elapsedTimer = setInterval(() => {
    const sec = ((Date.now() - jobStartMs) / 1000).toFixed(1);
    document.getElementById('elapsedLabel').textContent = `${sec}s`;
  }, 200);
}

function hideQueuePanel() {
  document.getElementById('queuePanel').hidden = true;
  if (elapsedTimer) {
    clearInterval(elapsedTimer);
    elapsedTimer = null;
  }
}

function updateProgressUI(stage, pct, message, queuePos = 0) {
  const clamped = Math.max(0, Math.min(100, pct || 0));
  document.getElementById('progressFill').style.width = `${clamped}%`;
  document.getElementById('progressPct').textContent = `${clamped}%`;
  document.getElementById('progressLabel').textContent = message || '';

  const qDot = document.getElementById('queueDot');
  if (stage === 'done') {
    qDot.className = 'dot ok';
    document.getElementById('queueTitle').textContent = 'Simulation Complete';
  } else if (stage === 'failed') {
    qDot.className = 'dot error';
    document.getElementById('queueTitle').textContent = 'Simulation Failed';
  } else if (queuePos > 0) {
    qDot.className = 'dot pulse';
    document.getElementById('queueTitle').textContent = `Position #${queuePos} in GPU queue...`;
  } else {
    qDot.className = 'dot pulse';
    document.getElementById('queueTitle').textContent = `Running: ${(stage || '').replace(/_/g, ' ')}`;
  }

  const activeIdx = STAGE_ORDER.findIndex((s) => s.key === stage);
  const strip = document.getElementById('stageChips');
  strip.innerHTML = '';
  STAGE_ORDER.forEach((s, idx) => {
    if (idx > 0) {
      const arrow = document.createElement('span');
      arrow.className = 'stage-arrow';
      arrow.textContent = '→';
      strip.appendChild(arrow);
    }
    const chip = document.createElement('span');
    chip.className = 'stage-chip';
    if (stage === 'done' || (activeIdx >= 0 && idx < activeIdx)) chip.classList.add('done');
    else if (idx === activeIdx) chip.classList.add('active');
    chip.textContent = s.label;
    strip.appendChild(chip);
  });

  const log = document.getElementById('logDrawer');
  log.textContent += `[${new Date().toISOString().slice(11, 19)}] [${stage}] (${clamped}%) ${message}\n`;
  log.scrollTop = log.scrollHeight;
}

function connectSSEWithFallback(jobId, _waitCompletion) {
  return new Promise((resolve) => {
    let settled = false;
    let sseRetries = 0;

    function finish(ok) {
      if (settled) return;
      settled = true;
      stopActiveStreams();
      fetchHealth();
      resolve(ok);
    }

    function startPollingFallback() {
      if (pollTimer || settled) return;
      document.getElementById('queueSub').textContent = 'polling /api/jobs';
      pollTimer = setInterval(async () => {
        try {
          const r = await fetch(`${API_BASE}/api/jobs/${jobId}`);
          if (!r.ok) return;
          const job = await r.json();
          updateProgressUI(job.stage, job.pct, job.message, job.queue_position);
          if (job.status === 'completed' && job.result) {
            onSimulationComplete(job.result);
            finish(true);
          } else if (job.status === 'failed') {
            setStatus(`Simulation failed: ${escapeHtml(job.error || 'unknown error')}`, 'error');
            finish(false);
          }
        } catch {
          // retry silently
        }
      }, 900);
    }

    function openSSE() {
      if (settled) return;
      const url = `${API_BASE}/api/jobs/${jobId}/stream?last_event_id=${encodeURIComponent(lastEventId)}`;
      const es = new EventSource(url);
      activeEventSource = es;
      document.getElementById('queueSub').textContent = `SSE cursor ${lastEventId}`;

      const handleEvent = (ev) => {
        if (ev.lastEventId) lastEventId = ev.lastEventId;
        let payload;
        try { payload = JSON.parse(ev.data); } catch { return; }
        updateProgressUI(payload.stage, payload.pct, payload.message, payload.queue_position);
      };

      es.addEventListener('queued', handleEvent);
      es.addEventListener('running', handleEvent);
      es.addEventListener('completed', handleEvent);
      es.addEventListener('failed', handleEvent);

      es.addEventListener('terminal', async () => {
        es.close();
        try {
          const r = await fetch(`${API_BASE}/api/jobs/${jobId}`);
          const job = await r.json();
          if (job.status === 'completed' && job.result) {
            onSimulationComplete(job.result);
            finish(true);
          } else {
            setStatus(`Simulation failed: ${escapeHtml(job.error || 'unknown error')}`, 'error');
            finish(false);
          }
        } catch (err) {
          setStatus(`Failed fetching job result: ${escapeHtml(err.message)}`, 'error');
          finish(false);
        }
      });

      es.onerror = () => {
        es.close();
        activeEventSource = null;
        sseRetries += 1;
        if (sseRetries <= 2 && !settled) {
          setTimeout(openSSE, 1000 * sseRetries);
        } else {
          startPollingFallback();
        }
      };
    }

    if (typeof EventSource !== 'undefined') openSSE();
    else startPollingFallback();
  });
}

// ── Render Simulation Results ─────────────────────────────────────────────────
function onSimulationComplete(result) {
  activeResult = result;
  cameraInitialized = false;
  frameIndex = 0;
  activeBondPairs = detectDynamicBondPairs(result);
  compareOverlay = null;
  const cmpSel = document.getElementById('compareSolventSelect');
  if (cmpSel) cmpSel.value = '';
  const cmpDelta = document.getElementById('compareDeltaLabel');
  if (cmpDelta) { cmpDelta.textContent = ''; cmpDelta.hidden = true; }
  saveRecentRun(result);

  if (elapsedTimer) {
    clearInterval(elapsedTimer);
    elapsedTimer = null;
  }

  const freq = result.frequency_report || {};
  const ep = result.endpoint_check || {};
  const sanity = result.irc_sanity || {};
  const energyRef = result.energy_reference || {};
  const smoothness = result.irc_smoothness || null;
  const thermo = result.thermo || null;
  const ref = result.refinement || null;
  const isRefined = Boolean(ref && ref.refined && ref.refined_barrier_kcal != null);
  const methodName = (ref && ref.refined && ref.refined_method)
    ? ref.refined_method
    : ((ref && ref.draft_method) || result.calculator_used || '');
  const maeLabel = (ref && ref.estimated_mae_kcal) || '';
  const confidenceTier = result.confidence_tier || 'draft';
  const validationTier = result.validation_tier || 'clean_pass';
  const isBarrierless = Boolean(result.is_barrierless);
  const sanityFlags = [];
  if (sanity.no_bond_change) sanityFlags.push('no_bond_change');
  if (energyRef.unphysical_energy) sanityFlags.push('unphysical_energy');
  if (energyRef.reference_mismatch) sanityFlags.push('reference_mismatch');
  const isQuarantined = validationTier === 'quarantine_fail' || sanityFlags.length > 0;
  const fullLabel = result.reaction_label || (
    isBarrierless
      ? 'Barrierless / Spontaneous (No Saddle Point)'
      : (freq.verified_ts ? 'Verified TS Saddle Point' : 'Unverified TS Candidate')
  );
  const shortLabel = isQuarantined
    ? 'Quarantined'
    : (isBarrierless
      ? 'Barrierless'
      : (freq.verified_ts ? 'Verified TS' : 'Unverified TS'));

  // Keep status line whisper-quiet on clean success; show warnings/errors when relevant
  if (isQuarantined) {
    const flagTxt = sanityFlags.length ? ` (${sanityFlags.join(' · ')})` : '';
    setStatus(`Quarantined${flagTxt} · check Technical details.`, 'error');
  } else if (!isBarrierless && (!freq.verified_ts || !ep.verified)) {
    setStatus(`${fullLabel} · check Technical details for verification status.`, 'warn');
  } else {
    setStatus('');
  }

  // Reveal split workspace & scrubber bar
  document.getElementById('workspace').classList.remove('is-empty');
  document.getElementById('scrubberBar').hidden = false;
  document.getElementById('viewportEmpty').hidden = true;

  // Minimal top-left viewport pill
  const badge = document.getElementById('tsClassBadge');
  const badgeDot = document.getElementById('tsClassDot');
  badge.hidden = false;
  const titleParts = [isQuarantined ? `Quarantined${sanityFlags.length ? ` (${sanityFlags.join(', ')})` : ''}` : fullLabel];
  if (methodName) titleParts.push(maeLabel ? `${methodName} (${maeLabel})` : methodName);
  if (confidenceTier) titleParts.push(`confidence: ${confidenceTier}`);
  if (validationTier) titleParts.push(`tier: ${validationTier}`);
  badge.title = titleParts.join(' · ');
  document.getElementById('tsClassText').textContent = shortLabel;
  if (isQuarantined) {
    badge.className = 'status-pill err';
    badgeDot.className = 'dot error';
  } else if (isBarrierless) {
    badge.className = 'status-pill warn';
    badgeDot.className = 'dot warn';
  } else if (freq.verified_ts) {
    badge.className = 'status-pill ok';
    badgeDot.className = 'dot ok';
  } else {
    badge.className = 'status-pill err';
    badgeDot.className = 'dot error';
  }

  // Right-rail KPIs (prefer refined energies when available)
  const displayBarrierKcal = isRefined ? Number(ref.refined_barrier_kcal) : Number(result.barrier_kcal || 0);
  const displayBarrierEv = isRefined ? (displayBarrierKcal / 23.0605) : Number(result.barrier_ev || 0);
  document.getElementById('kpiEa').textContent = isBarrierless ? '≈ 0.0' : displayBarrierKcal.toFixed(1);
  document.getElementById('kpiEaSub').textContent = isRefined
    ? `kcal/mol · ${displayBarrierEv.toFixed(2)} eV · ${ref.refined_method || 'refined'}`
    : `kcal/mol · ${displayBarrierEv.toFixed(2)} eV`;

  const kpiThermoSub = document.getElementById('kpiThermoSub');
  if (kpiThermoSub) {
    if (thermo && thermo.delta_g_ddagger_kcal != null && !isBarrierless) {
      const dgTxt = `ΔG‡ ${Number(thermo.delta_g_ddagger_kcal).toFixed(1)} kcal/mol`;
      kpiThermoSub.textContent = thermo.half_life_label
        ? `${dgTxt} · t½ ${thermo.half_life_label}`
        : dgTxt;
      kpiThermoSub.hidden = false;
    } else {
      kpiThermoSub.textContent = '';
      kpiThermoSub.hidden = true;
    }
  }

  const displayDeKcal = (isRefined && ref.refined_reaction_energy_kcal != null)
    ? Number(ref.refined_reaction_energy_kcal)
    : Number(result.reaction_energy_kcal || 0);
  document.getElementById('kpiDe').textContent = `${displayDeKcal >= 0 ? '+' : ''}${displayDeKcal.toFixed(1)}`;
  const deEv = displayDeKcal / 23.0605;
  document.getElementById('kpiDeSub').textContent = `kcal/mol · ${deEv >= 0 ? '+' : ''}${deEv.toFixed(2)} eV`;

  // Compact primary telemetry (3 crisp rows)
  const telFreq = document.getElementById('telFreq');
  if (isBarrierless) {
    telFreq.textContent = 'None (barrierless)';
    telFreq.className = 'warn';
  } else if (freq.primary_imaginary_cm1 != null) {
    telFreq.textContent = `${freq.primary_imaginary_cm1.toFixed(1)} cm⁻¹`;
    telFreq.className = freq.verified_ts ? 'ok' : 'warn';
  } else {
    telFreq.textContent = 'None found';
    telFreq.className = 'err';
  }

  const coupledModes = (Array.isArray(ep.coupled_modes) && ep.coupled_modes.length)
    ? ep.coupled_modes
    : (Array.isArray(sanity.coupled_modes) ? sanity.coupled_modes : []);
  const coupledLabels = coupledModes
    .map((m) => {
      const label = m.label || `${m.i}-${m.j}`;
      return m.delta_r_ang != null ? `${label} (Δr ${Number(m.delta_r_ang).toFixed(2)} Å)` : label;
    });

  const telIrc = document.getElementById('telIrc');
  if (ep.verified) {
    telIrc.textContent = ep.distance_fallback_used ? 'Verified R ↔ P (cutoff)' : 'Verified R ↔ P';
    telIrc.className = 'ok';
  } else if (ep.mismatch_reason) {
    telIrc.textContent = `Mismatch · ${formatMismatchReason(ep.mismatch_reason)}`;
    telIrc.className = (ep.mismatch_reason === 'no_bond_change') ? 'err' : 'warn';
  } else {
    telIrc.textContent = `Mismatch (${ep.backward_matches}/${ep.forward_matches})`;
    telIrc.className = 'warn';
  }
  const ircTips = [];
  if (ep.details) ircTips.push(ep.details);
  if (ep.bwd_edge_diff != null || ep.fwd_edge_diff != null) {
    ircTips.push(`edge diff bwd/fwd: ${ep.bwd_edge_diff ?? 0}/${ep.fwd_edge_diff ?? 0}`);
  }
  if (coupledLabels.length) ircTips.push(`coupled: ${coupledLabels.join(', ')}`);
  telIrc.title = ircTips.join(' · ');

  document.getElementById('telSolvent').textContent = result.solvent || 'gas';

  // Technical details drawer — provenance & RRHO thermochemistry
  const telMethod = document.getElementById('telMethod');
  if (methodName && maeLabel) {
    telMethod.textContent = `${methodName} (${maeLabel})`;
    telMethod.className = isRefined ? 'ok' : '';
  } else if (methodName) {
    telMethod.textContent = methodName;
    telMethod.className = isRefined ? 'ok' : '';
  } else {
    telMethod.textContent = '—';
    telMethod.className = '';
  }

  const telConfidence = document.getElementById('telConfidence');
  telConfidence.textContent = confidenceTier || '—';
  telConfidence.className = confidenceTier === 'high' ? 'ok' : (confidenceTier === 'unverified' ? 'err' : 'warn');

  const telThermo = document.getElementById('telThermo');
  if (thermo && (thermo.delta_h_ddagger_kcal != null || thermo.t_delta_s_ddagger_kcal != null)) {
    const dh = thermo.delta_h_ddagger_kcal != null ? fmtSigned1(thermo.delta_h_ddagger_kcal) : '—';
    const tds = thermo.t_delta_s_ddagger_kcal != null ? fmtSigned1(thermo.t_delta_s_ddagger_kcal) : '—';
    telThermo.textContent = `${dh} / ${tds} kcal/mol`;
  } else {
    telThermo.textContent = '—';
  }

  const telKinetics = document.getElementById('telKinetics');
  const kStr = thermo ? formatRateConstant(thermo.eyring_k_s_inv) : null;
  const halfLife = (thermo && thermo.half_life_label) || '';
  if (kStr && halfLife) {
    telKinetics.textContent = `${kStr} · ${halfLife}`;
  } else if (kStr || halfLife) {
    telKinetics.textContent = kStr || halfLife;
  } else {
    telKinetics.textContent = '—';
  }

  const telDeltaG = document.getElementById('telDeltaG');
  telDeltaG.textContent = (thermo && thermo.delta_g_rxn_kcal != null)
    ? `${fmtSigned1(thermo.delta_g_rxn_kcal)} kcal/mol`
    : '—';

  const telSelectivity = document.getElementById('telSelectivity');
  if (telSelectivity) {
    const sel = result.selectivity || null;
    const cands = Array.isArray(sel?.candidates) ? sel.candidates : [];
    if (cands.length > 1) {
      const sorted = [...cands].sort((a, b) => {
        const ea = a.rel_energy_kcal ?? a.ddg_kcal ?? 0;
        const eb = b.rel_energy_kcal ?? b.ddg_kcal ?? 0;
        return Number(ea) - Number(eb);
      });
      const top1 = sorted[0];
      const top2 = sorted[1];
      const top1Label = String(top1.label || 'conformer').replace(/_/g, ' ');
      const pop = top1.population_pct != null ? `${Math.round(Number(top1.population_pct))}%` : '';
      const ddgVal = top2.ddg_kcal != null ? Number(top2.ddg_kcal) : Number(top2.rel_energy_kcal);
      if (Number.isFinite(ddgVal)) {
        const ddgStr = `ΔΔG‡ ${ddgVal >= 0 ? '+' : ''}${ddgVal.toFixed(1)}`;
        telSelectivity.textContent = pop ? `${top1Label} (${pop}) · ${ddgStr}` : `${top1Label} · ${ddgStr}`;
      } else {
        telSelectivity.textContent = sel.summary || (pop ? `${top1Label} (${pop})` : top1Label);
      }
      telSelectivity.title = sel.summary || sorted
        .map((c) => `${String(c.label || '').replace(/_/g, ' ')}: ${c.population_pct != null ? `${Number(c.population_pct).toFixed(1)}%` : '—'} (${c.ddg_kcal != null ? fmtSigned1(c.ddg_kcal) : '0.0'} kcal/mol)`)
        .join(' · ');
    } else {
      telSelectivity.textContent = '—';
      telSelectivity.title = '';
    }
  }

  document.getElementById('telLabel').textContent = fullLabel;
  const telMode = document.getElementById('telMode');
  if (isBarrierless) {
    telMode.textContent = 'Constrained scan';
    telMode.className = '';
  } else if (freq.reacting_atom_fraction != null) {
    const kePct = Math.round(freq.reacting_atom_fraction * 100);
    const projTxt = freq.reacting_bond_projection != null ? ` · proj ${freq.reacting_bond_projection.toFixed(2)}` : '';
    telMode.textContent = `${kePct}% rxn KE${projTxt}`;
    telMode.className = freq.spectator_mode_rejected ? 'err' : (kePct >= 40 ? 'ok' : 'warn');
  } else {
    telMode.textContent = '—';
    telMode.className = '';
  }

  const telIrcSanity = document.getElementById('telIrcSanity');
  if (telIrcSanity) {
    if (sanityFlags.length) {
      telIrcSanity.textContent = sanityFlags.join(' · ');
      telIrcSanity.className = 'err';
    } else if (validationTier === 'quarantine_fail') {
      telIrcSanity.textContent = 'quarantine fail';
      telIrcSanity.className = 'err';
    } else if (validationTier === 'ambiguous_edge') {
      telIrcSanity.textContent = 'ambiguous edge';
      telIrcSanity.className = 'warn';
    } else {
      telIrcSanity.textContent = 'clean pass';
      telIrcSanity.className = 'ok';
    }
    const sanityTips = [];
    if (coupledLabels.length) sanityTips.push(`coupled: ${coupledLabels.join(', ')}`);
    if (sanity.max_delta_r_ang != null) sanityTips.push(`max Δr ${Number(sanity.max_delta_r_ang).toFixed(2)} Å`);
    if (Array.isArray(energyRef.warnings) && energyRef.warnings.length) sanityTips.push(...energyRef.warnings);
    telIrcSanity.title = sanityTips.join(' · ');
  }

  const telSmoothness = document.getElementById('telSmoothness');
  if (telSmoothness) {
    if (!smoothness) {
      telSmoothness.textContent = '—';
      telSmoothness.className = '';
      telSmoothness.title = '';
    } else if (smoothness.is_smooth) {
      telSmoothness.textContent = 'Smooth';
      telSmoothness.className = 'ok';
      const smTips = [];
      if (smoothness.step_size_cv != null) smTips.push(`step CV ${Number(smoothness.step_size_cv).toFixed(2)}`);
      if (smoothness.imag_mode_alignment != null) smTips.push(`mode align ${Number(smoothness.imag_mode_alignment).toFixed(2)}`);
      telSmoothness.title = smTips.join(' · ');
    } else {
      telSmoothness.textContent = `Zig-zag (${smoothness.zigzag_frame_count || 0} frames)`;
      telSmoothness.className = 'warn';
      const smTips = [];
      if (Array.isArray(smoothness.warnings) && smoothness.warnings.length) smTips.push(...smoothness.warnings);
      if (smoothness.h_oscillation_ang != null) smTips.push(`H osc ${Number(smoothness.h_oscillation_ang).toFixed(2)} Å`);
      if (smoothness.branch_non_monotone_steps != null) smTips.push(`non-monotone steps: ${smoothness.branch_non_monotone_steps}`);
      telSmoothness.title = smTips.join(' · ');
    }
  }

  document.getElementById('telLane').textContent = result.lane_used.replace(/_/g, ' ');
  document.getElementById('telSolv').textContent = result.solvation_mode.replace(/_/g, ' ');
  document.getElementById('telAam').textContent = `${result.mapping_method || 'n/a'} (${Math.round((result.mapping_confidence || 0) * 100)}%)`;

  const telCache = document.getElementById('telCache');
  telCache.textContent = result.cache_hit ? 'SHA-256 Hit' : `Computed (${(result.compute_time_s || 0).toFixed(1)}s)`;
  telCache.className = result.cache_hit ? 'ok' : '';

  // Warnings note (tucked cleanly inside Technical details)
  const warnStrip = document.getElementById('warningStrip');
  const noticeCount = document.getElementById('noticeCount');
  if (result.warnings && result.warnings.length) {
    warnStrip.hidden = false;
    warnStrip.innerHTML = result.warnings.map((w) => escapeHtml(w)).join('<br />');
    if (noticeCount) {
      noticeCount.textContent = `(${result.warnings.length})`;
      noticeCount.hidden = false;
    }
  } else {
    warnStrip.hidden = true;
    if (noticeCount) noticeCount.hidden = true;
  }

  // 1-click stepwise split suggestion banner
  const swBanner = document.getElementById('stepwiseBanner');
  if (swBanner) {
    const sw = result.stepwise_suggestion;
    const swSteps = Array.isArray(sw?.suggested_steps) ? sw.suggested_steps : [];
    if (sw?.detected && swSteps.length) {
      const nSteps = swSteps.length;
      const headEl = document.getElementById('stepwiseHeading');
      const intEl = document.getElementById('stepwiseInt');
      const reasonEl = document.getElementById('stepwiseReason');
      const splitBtn = document.getElementById('splitStepwiseBtn');
      if (headEl) headEl.textContent = `Suggested ${nSteps}-step path`;
      if (intEl) {
        const intSmiles = (sw.intermediate_smiles || '').trim();
        intEl.textContent = intSmiles;
        intEl.hidden = !intSmiles;
      }
      if (reasonEl) {
        const reasonTxt = (sw.reason || '').trim();
        reasonEl.textContent = reasonTxt;
        reasonEl.hidden = !reasonTxt;
      }
      if (splitBtn) splitBtn.textContent = `Split into ${nSteps} steps`;
      swBanner.hidden = false;
    } else {
      const intEl = document.getElementById('stepwiseInt');
      const reasonEl = document.getElementById('stepwiseReason');
      if (intEl) { intEl.textContent = ''; intEl.hidden = true; }
      if (reasonEl) { reasonEl.textContent = ''; reasonEl.hidden = true; }
      swBanner.hidden = true;
    }
  }

  // Element swatches inside style popover
  buildLegend(result.symbols);

  // Scrubber & TS saddle pin
  const scrubber = document.getElementById('scrubber');
  const maxIdx = Math.max(0, result.frames.length - 1);
  scrubber.disabled = false;
  scrubber.max = maxIdx;
  scrubber.value = 0;
  document.getElementById('playBtn').disabled = false;
  setExportEnabled(true);

  const tsPin = document.getElementById('tsSaddlePin');
  if (!isBarrierless && maxIdx > 0) {
    const pct = (Math.min(Math.max(result.ts_frame_index || 0, 0), maxIdx) / maxIdx) * 100;
    tsPin.style.left = `${pct}%`;
    tsPin.hidden = false;
  } else {
    tsPin.hidden = true;
  }

  // Update AI Chemist context & starter chips
  updateAiContext(result);

  // Ensure viewer exists and resize cleanly after layout switches to 2 columns
  if (!viewer) initViewer();
  requestAnimationFrame(() => {
    viewer.resize();
    drawEnergyProfileSVG(result);
    startPlayback();
  });
}

function detectDynamicBondPairs(result) {
  const framesV2 = result.bonds_v2 || [];
  if (!framesV2.length) return [];
  const pairStats = new Map();
  framesV2.forEach((frameBonds) => {
    (frameBonds || []).forEach((b) => {
      if (b.status === 'partial' || b.kind === 'forming' || b.kind === 'breaking') {
        const key = `${Math.min(b.i, b.j)}-${Math.max(b.i, b.j)}`;
        const prev = pairStats.get(key) || { i: b.i, j: b.j, kind: b.kind, count: 0 };
        prev.count += 1;
        if (b.kind === 'forming' || b.kind === 'breaking') prev.kind = b.kind;
        pairStats.set(key, prev);
      }
    });
  });
  return [...pairStats.values()]
    .sort((a, b) => b.count - a.count)
    .slice(0, 3);
}

// ── Rowan-Style 3Dmol.js Rendering ────────────────────────────────────────────
function initViewer() {
  const el = document.getElementById('viewer');
  el.innerHTML = '';
  viewer = $3Dmol.createViewer(el, {
    backgroundColor: VIEWPORT_BG,
    antialias: !isMobile,
    preserveDrawingBuffer: true, // REQUIRED for video/GIF WebGL capture
  });
}

function buildXYZ(positions, symbols) {
  let xyz = `${positions.length}\n\n`;
  for (let i = 0; i < positions.length; i++) {
    xyz += `${symbols[i]} ${positions[i][0].toFixed(4)} ${positions[i][1].toFixed(4)} ${positions[i][2].toFixed(4)}\n`;
  }
  return xyz;
}

function getPerpUnit(p1, p2) {
  const dx = p2.x - p1.x;
  const dy = p2.y - p1.y;
  const dz = p2.z - p1.z;
  const len = Math.hypot(dx, dy, dz) || 1;
  const ux = dx / len, uy = dy / len, uz = dz / len;
  // Choose reference vector not parallel to u
  const rx = Math.abs(uz) < 0.9 ? 0 : 0;
  const ry = Math.abs(uz) < 0.9 ? 0 : 1;
  const rz = Math.abs(uz) < 0.9 ? 1 : 0;
  let cx = uy * rz - uz * ry;
  let cy = uz * rx - ux * rz;
  let cz = ux * ry - uy * rx;
  const clen = Math.hypot(cx, cy, cz) || 1;
  return { x: cx / clen, y: cy / clen, z: cz / clen };
}

function addDashedCylinder(p1, p2, radius, color, opacity, segments) {
  const dx = p2.x - p1.x;
  const dy = p2.y - p1.y;
  const dz = p2.z - p1.z;
  const step = 1.0 / (segments * 2 - 1);
  for (let s = 0; s < segments; s++) {
    const t0 = s * 2 * step;
    const t1 = Math.min(1.0, t0 + step * 1.02);
    viewer.addCylinder({
      start: { x: p1.x + dx * t0, y: p1.y + dy * t0, z: p1.z + dz * t0 },
      end:   { x: p1.x + dx * t1, y: p1.y + dy * t1, z: p1.z + dz * t1 },
      radius,
      color,
      opacity,
      fromCap: 1,
      toCap: 1,
    });
  }
}

function renderFrame(idx) {
  if (!activeResult || !viewer) return;
  const frames = activeResult.frames;
  const symbols = activeResult.symbols;
  const safeIdx = ((idx % frames.length) + frames.length) % frames.length;
  const positions = frames[safeIdx];
  const bondsV2 = (activeResult.bonds_v2 && activeResult.bonds_v2[safeIdx]) || null;
  const bondsLegacy = (activeResult.bonds && activeResult.bonds[safeIdx]) || [];
  const mode = RENDER_MODES[renderModeIdx].key;

  viewer.removeAllModels();
  viewer.removeAllShapes();

  const xyz = buildXYZ(positions, symbols);
  viewer.addModel(xyz, 'xyz');
  viewer.setStyle({}, { sphere: { radius: 0 } });

  const sphereRes = isMobile ? 12 : 22;
  symbols.forEach((sym, i) => {
    const st = ELEMENT_STYLE[sym] || ELEMENT_STYLE.default;
    const rad = mode === 'spacefill' ? st.vdw : mode === 'stick' ? 0.125 : st.radius;
    viewer.setStyle(
      { index: i },
      {
        sphere: {
          radius: rad,
          color: st.color,
          quality: sphereRes,
        },
      }
    );
  });

  if (mode !== 'spacefill') {
    const dashCount = isMobile ? 4 : 7;
    if (bondsV2 && bondsV2.length) {
      bondsV2.forEach((b) => {
        const p1 = { x: positions[b.i][0], y: positions[b.i][1], z: positions[b.i][2] };
        const p2 = { x: positions[b.j][0], y: positions[b.j][1], z: positions[b.j][2] };

        if (b.status === 'solid') {
          const order = Math.max(1, Math.round(b.order));
          const baseR = mode === 'stick'
            ? (order === 1 ? 0.125 : order === 2 ? 0.088 : 0.068)
            : (order === 1 ? 0.078 : order === 2 ? 0.056 : 0.044);

          if (order === 1) {
            viewer.addCylinder({ start: p1, end: p2, radius: baseR, color: SOLID_BOND_COLOR, fromCap: 1, toCap: 1 });
          } else {
            const perp = getPerpUnit(p1, p2);
            const offsets = order === 2 ? [-0.08, 0.08] : [-0.105, 0, 0.105];
            offsets.forEach((off) => {
              const ox = perp.x * off, oy = perp.y * off, oz = perp.z * off;
              viewer.addCylinder({
                start: { x: p1.x + ox, y: p1.y + oy, z: p1.z + oz },
                end:   { x: p2.x + ox, y: p2.y + oy, z: p2.z + oz },
                radius: baseR,
                color: SOLID_BOND_COLOR,
                fromCap: 1,
                toCap: 1,
              });
            });
          }
        } else {
          // Alvarez dual-threshold partial / forming-breaking bond -> dashed translucent cylinder
          const partialColor =
            b.kind === 'breaking' ? BREAKING_COLOR : b.kind === 'forming' ? FORMING_COLOR : PARTIAL_COLOR;
          const opacity = Math.max(0.55, Math.min(0.95, (b.strength || 0.6) + 0.18));
          const rad = Math.max(0.052, 0.075 * Math.max(0.7, b.strength || 0.7));
          addDashedCylinder(p1, p2, rad, partialColor, opacity, dashCount);
        }
      });
    } else {
      const baseR = mode === 'stick' ? 0.125 : 0.078;
      bondsLegacy.forEach(([i, j]) => {
        const p1 = { x: positions[i][0], y: positions[i][1], z: positions[i][2] };
        const p2 = { x: positions[j][0], y: positions[j][1], z: positions[j][2] };
        viewer.addCylinder({ start: p1, end: p2, radius: baseR, color: SOLID_BOND_COLOR, fromCap: 1, toCap: 1 });
      });
    }
  }

  if (!cameraInitialized) {
    viewer.zoomTo();
    cameraInitialized = true;
  }
  viewer.render();

  const isTs = !activeResult.is_barrierless && safeIdx === activeResult.ts_frame_index;
  document.getElementById('frameCounter').textContent = `${safeIdx + 1}/${frames.length}${isTs ? ' TS' : ''}`;
  document.getElementById('scrubber').value = safeIdx;

  // Live bond distance readout for dynamic reacting pairs
  updateBondDistanceReadout(positions, symbols);
  updateEnergyCursorSVG(safeIdx);
}

function updateBondDistanceReadout(positions, symbols) {
  const el = document.getElementById('bondDistReadout');
  if (!activeBondPairs.length) {
    el.hidden = true;
    return;
  }
  const chunks = activeBondPairs.map((pair) => {
    const a = positions[pair.i], b = positions[pair.j];
    const dist = Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
    const cls = pair.kind === 'breaking' ? 'swatch-break' : pair.kind === 'forming' ? 'swatch-form' : '';
    return `<span class="${cls}">${symbols[pair.i]}–${symbols[pair.j]}</span> ${dist.toFixed(2)} Å`;
  });
  el.innerHTML = chunks.join(' <span class="muted">·</span> ');
  el.hidden = false;
}

// ── Playback Loop with Resize-Reactive Mobile 30 FPS Cap ──────────────────────
function setPlayButtonUI(playing) {
  document.getElementById('playIcon').hidden = playing;
  document.getElementById('pauseIcon').hidden = !playing;
}

function startPlayback() {
  isPlaying = true;
  setPlayButtonUI(true);
  lastAnimTick = 0;
  if (rafId) cancelAnimationFrame(rafId);

  const loop = (ts) => {
    if (!isPlaying || !activeResult) return;
    const minInterval = Math.max(currentFrameDelayMs, minRenderIntervalMs);
    if (ts - lastAnimTick >= minInterval) {
      lastAnimTick = ts;
      renderFrame(frameIndex);
      frameIndex = (frameIndex + 1) % activeResult.frames.length;
    }
    rafId = requestAnimationFrame(loop);
  };
  rafId = requestAnimationFrame(loop);
}

function togglePlay() {
  if (!activeResult) return;
  if (isPlaying) {
    isPlaying = false;
    if (rafId) cancelAnimationFrame(rafId);
    setPlayButtonUI(false);
  } else {
    startPlayback();
  }
}

function scrubTo(val) {
  if (!activeResult) return;
  isPlaying = false;
  if (rafId) cancelAnimationFrame(rafId);
  setPlayButtonUI(false);
  frameIndex = Math.max(0, Math.min(activeResult.frames.length - 1, parseInt(val, 10) || 0));
  renderFrame(frameIndex);
}

function updateSpeed(mult) {
  speedMultiplier = mult;
  // 1x -> 220ms, 2x -> 110ms, 5x -> 50ms, 10x -> 28ms (clamped to minRenderIntervalMs)
  currentFrameDelayMs = Math.max(24, Math.round(220 / Math.max(mult, 1)));
}

function buildLegend(symbols) {
  const unique = [...new Set(symbols)].sort();
  const legend = document.getElementById('legend');
  const wrap = document.getElementById('legendWrap');
  legend.innerHTML = '';
  unique.forEach((sym) => {
    const st = ELEMENT_STYLE[sym] || ELEMENT_STYLE.default;
    const item = document.createElement('span');
    item.className = 'elem-item';
    item.innerHTML = `<span class="elem-dot" style="background:${st.color}"></span>${sym}`;
    legend.appendChild(item);
  });
  if (wrap) wrap.hidden = unique.length === 0;
}

// ── Interactive SVG Energy Profile (Gas vs. Solvated) ─────────────────────────
function drawEnergyProfileSVG(result) {
  const gas = result.energies_gas_kcal || [];
  const solv = result.energies_solvated_kcal || gas;
  const cmp = (compareOverlay && Array.isArray(compareOverlay.energies)) ? compareOverlay.energies : [];
  const all = gas.concat(solv, cmp);
  if (!all.length) return;

  const rawMin = Math.min(...all);
  const rawMax = Math.max(...all);
  const padVal = Math.max(0.5, (rawMax - rawMin) * 0.1);
  const minE = rawMin - padVal;
  const maxE = rawMax + padVal;
  const span = maxE - minE || 1;
  const pw = CHART.right - CHART.left;
  const ph = CHART.bottom - CHART.top;

  const ex = (i, len) => CHART.left + (i / Math.max(len - 1, 1)) * pw;
  const ey = (e) => CHART.bottom - ((e - minE) / span) * ph;

  activeChartMeta = { gas, solv, minE, maxE, span, pw, ph, ex, ey };

  // Subtle horizontal reference hairlines
  const grid = document.getElementById('chartGrid');
  grid.innerHTML = '';
  for (let g = 0; g <= 2; g++) {
    const y = CHART.top + (g / 2) * ph;
    const line = document.createElementNS('http://www.w3.org/2000/svg', 'line');
    line.setAttribute('x1', CHART.left);
    line.setAttribute('x2', CHART.right);
    line.setAttribute('y1', y);
    line.setAttribute('y2', y);
    line.setAttribute('stroke', 'rgba(26,25,23,0.06)');
    line.setAttribute('stroke-width', '1');
    grid.appendChild(line);
  }

  // Zero reference line when spanning 0
  const zeroLine = document.getElementById('zeroAxisLine');
  if (minE < 0 && maxE > 0) {
    const zy = ey(0);
    zeroLine.setAttribute('y1', zy);
    zeroLine.setAttribute('y2', zy);
    zeroLine.removeAttribute('hidden');
  } else {
    zeroLine.setAttribute('hidden', '');
  }

  document.getElementById('chartYMax').textContent = maxE.toFixed(0);
  document.getElementById('chartYMin').textContent = minE.toFixed(0);

  const buildPath = (arr) => arr.map((e, i) => `${i === 0 ? 'M' : 'L'}${ex(i, arr.length).toFixed(1)},${ey(e).toFixed(1)}`).join(' ');
  document.getElementById('gasCurvePath').setAttribute('d', gas.length > 1 ? buildPath(gas) : '');
  document.getElementById('solvCurvePath').setAttribute('d', solv.length > 1 ? buildPath(solv) : '');
  const cmpPath = document.getElementById('compareCurvePath');
  if (cmpPath) {
    if (cmp.length > 1) {
      cmpPath.setAttribute('d', buildPath(cmp));
      cmpPath.removeAttribute('hidden');
    } else {
      cmpPath.setAttribute('d', '');
      cmpPath.setAttribute('hidden', '');
    }
  }

  const tsDot = document.getElementById('chartTsDot');
  if (!result.is_barrierless && solv.length > 1) {
    const tsIdx = Math.min(Math.max(result.ts_frame_index || 0, 0), solv.length - 1);
    tsDot.setAttribute('cx', ex(tsIdx, solv.length).toFixed(1));
    tsDot.setAttribute('cy', ey(solv[tsIdx]).toFixed(1));
    tsDot.removeAttribute('hidden');
  } else {
    tsDot.setAttribute('hidden', '');
  }
}

function updateEnergyCursorSVG(idx) {
  if (!activeChartMeta) return;
  const { solv, ex, ey } = activeChartMeta;
  const safeIdx = Math.min(Math.max(idx, 0), Math.max(solv.length - 1, 0));
  const x = ex(safeIdx, solv.length).toFixed(1);
  const y = ey(solv[safeIdx] ?? 0).toFixed(1);

  const line = document.getElementById('chartScrubberLine');
  line.setAttribute('x1', x);
  line.setAttribute('x2', x);
  line.removeAttribute('hidden');

  const dot = document.getElementById('chartActiveDot');
  dot.setAttribute('cx', x);
  dot.setAttribute('cy', y);
  dot.removeAttribute('hidden');
}

// ── Client-Side One-Click Exports (.mp4/.webm, .gif, .csv, .xyz) ──────────────
function showExportToast(msg, persist = false) {
  const el = document.getElementById('exportStatus');
  if (!el) return;
  el.textContent = msg;
  el.hidden = false;
  if (exportToastTimer) clearTimeout(exportToastTimer);
  if (!persist) {
    exportToastTimer = setTimeout(() => {
      el.hidden = true;
    }, 3200);
  }
}

function triggerDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 4000);
}

function sharePermalink() {
  if (!activeResult) return;
  const key = activeResult.share_url
    ? activeResult.share_url.replace(/^\/r\//, '')
    : activeResult.cache_key;
  if (!key) {
    showExportToast('No shareable link available');
    return;
  }
  const url = `${location.origin}/r/${key}`;

  const fallbackCopy = () => {
    try {
      const ta = document.createElement('textarea');
      ta.value = url;
      ta.setAttribute('readonly', '');
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      const ok = document.execCommand && document.execCommand('copy');
      ta.remove();
      if (ok) {
        showExportToast('Copied shareable link');
        return;
      }
    } catch {
      // fall through to prompt
    }
    window.prompt?.('Copy shareable link:', url);
    showExportToast(`Share: ${url}`);
  };

  if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
    navigator.clipboard.writeText(url)
      .then(() => showExportToast('Copied shareable link'))
      .catch(fallbackCopy);
  } else {
    fallbackCopy();
  }
}

async function loadSharedReaction(key) {
  setStatus('<span class="spinner"></span>Loading shared reaction…');
  try {
    const res = await fetch(`${API_BASE}/api/reactions/${encodeURIComponent(key)}`);
    if (res.status === 404) {
      setStatus('Shared reaction not found or expired.', 'warn');
      return;
    }
    const data = await safeParseJson(res);
    if (!res.ok) {
      const errMsg = data?.detail?.error || data?.error || `HTTP ${res.status} ${res.statusText}`;
      setStatus(`Could not load shared reaction: ${escapeHtml(errMsg)}`, 'warn');
      return;
    }

    const rxnInput = document.getElementById('rxnInput');
    if (rxnInput && data.canonical_reactant_smiles && data.canonical_product_smiles) {
      rxnInput.value = `${data.canonical_reactant_smiles}>>${data.canonical_product_smiles}`;
    }
    const solventSel = document.getElementById('solventSelect');
    if (solventSel && data.solvent) {
      const hasOpt = Array.from(solventSel.options).some((opt) => opt.value === data.solvent);
      if (hasOpt) solventSel.value = data.solvent;
    }

    hideQueuePanel();
    onSimulationComplete(data);
  } catch (e) {
    setStatus(`Could not load shared reaction: ${escapeHtml(e.message)}`, 'warn');
  }
}

function exportXYZ() {
  if (!activeResult) return;
  const lines = [];
  const syms = activeResult.symbols;
  activeResult.frames.forEach((frame, idx) => {
    const eGas = activeResult.energies_gas_kcal[idx] ?? 0;
    const eSolv = activeResult.energies_solvated_kcal[idx] ?? eGas;
    const tsTag = !activeResult.is_barrierless && idx === activeResult.ts_frame_index ? ' TS' : '';
    lines.push(`${syms.length}`);
    lines.push(`frame=${idx}${tsTag} E_gas_kcal=${eGas.toFixed(3)} E_solv_kcal=${eSolv.toFixed(3)} solvent=${activeResult.solvent}`);
    frame.forEach(([x, y, z], a) => {
      lines.push(`${syms[a]} ${x.toFixed(5)} ${y.toFixed(5)} ${z.toFixed(5)}`);
    });
  });
  triggerDownload(new Blob([lines.join('\n') + '\n'], { type: 'chemical/x-xyz' }), 'bondbreak_irc.xyz');
  showExportToast('Exported bondbreak_irc.xyz');
}

function exportCSV() {
  if (!activeResult) return;
  const rows = [
    'frame_index,reaction_coordinate,arc_length_sqrt_amu_ang,energy_gas_kcal_mol,energy_solvated_kcal_mol,energy_preferred_ev,is_ts',
  ];
  const n = activeResult.frames.length;
  for (let i = 0; i < n; i++) {
    const rc = (i / Math.max(n - 1, 1)).toFixed(4);
    const arc = (activeResult.irc_arc_length[i] ?? 0).toFixed(4);
    const eGas = (activeResult.energies_gas_kcal[i] ?? 0).toFixed(4);
    const eSolv = (activeResult.energies_solvated_kcal[i] ?? 0).toFixed(4);
    const eEv = (activeResult.energies[i] ?? 0).toFixed(6);
    const isTs = !activeResult.is_barrierless && i === activeResult.ts_frame_index ? 1 : 0;
    rows.push(`${i},${rc},${arc},${eGas},${eSolv},${eEv},${isTs}`);
  }
  triggerDownload(new Blob([rows.join('\n') + '\n'], { type: 'text/csv' }), 'bondbreak_energies.csv');
  showExportToast('Exported bondbreak_energies.csv');
}

function getViewerCanvas() {
  return document.querySelector('#viewer canvas');
}

async function exportVideo() {
  if (!activeResult) return;
  const canvas = getViewerCanvas();
  if (!canvas || !canvas.captureStream || typeof MediaRecorder === 'undefined') {
    showExportToast('MediaRecorder unsupported in this browser.');
    return;
  }

  const candidates = [
    { mime: 'video/mp4;codecs=avc1', ext: 'mp4' },
    { mime: 'video/mp4', ext: 'mp4' },
    { mime: 'video/webm;codecs=vp9', ext: 'webm' },
    { mime: 'video/webm;codecs=vp8', ext: 'webm' },
    { mime: 'video/webm', ext: 'webm' },
  ];
  const chosen = candidates.find((c) => MediaRecorder.isTypeSupported(c.mime)) || { mime: '', ext: 'webm' };

  showExportToast(`Recording ${chosen.ext.toUpperCase()}…`, true);
  const wasPlaying = isPlaying;
  isPlaying = false;
  if (rafId) cancelAnimationFrame(rafId);

  const stream = canvas.captureStream(isMobile ? 24 : 30);
  const recorder = new MediaRecorder(stream, chosen.mime ? { mimeType: chosen.mime } : undefined);
  const chunks = [];
  recorder.ondataavailable = (e) => { if (e.data && e.data.size) chunks.push(e.data); };

  const done = new Promise((res) => { recorder.onstop = () => res(); });
  recorder.start();
  for (let i = 0; i < activeResult.frames.length; i++) {
    renderFrame(i);
    await new Promise((r) => setTimeout(r, 65));
  }
  recorder.stop();
  await done;

  const blob = new Blob(chunks, { type: chosen.mime || 'video/webm' });
  triggerDownload(blob, `bondbreak_reaction.${chosen.ext}`);
  showExportToast(`Exported bondbreak_reaction.${chosen.ext}`);
  if (wasPlaying) startPlayback();
}

async function exportGIF() {
  if (!activeResult || !window.BondBreakGIF) return;
  const srcCanvas = getViewerCanvas();
  if (!srcCanvas) return;

  showExportToast('Encoding GIF89a…', true);
  const wasPlaying = isPlaying;
  isPlaying = false;
  if (rafId) cancelAnimationFrame(rafId);

  const w = isMobile ? 260 : 380;
  const h = Math.round((srcCanvas.height / Math.max(srcCanvas.width, 1)) * w) || 240;
  const off = document.createElement('canvas');
  off.width = w;
  off.height = h;
  const ctx = off.getContext('2d', { willReadFrequently: true });

  const framesRGBA = [];
  const stride = activeResult.frames.length > 30 ? 2 : 1;
  for (let i = 0; i < activeResult.frames.length; i += stride) {
    renderFrame(i);
    await new Promise((r) => requestAnimationFrame(r));
    ctx.drawImage(srcCanvas, 0, 0, w, h);
    framesRGBA.push(ctx.getImageData(0, 0, w, h).data);
  }

  const blob = window.BondBreakGIF.encodeGIF(framesRGBA, w, h, 8 * stride);
  triggerDownload(blob, 'bondbreak_reaction.gif');
  showExportToast(`Exported bondbreak_reaction.gif (${framesRGBA.length} frames)`);
  if (wasPlaying) startPlayback();
}

// ── AI Chemist Drawer (Groq Q&A) ──────────────────────────────────────────────
function updateAiContext(result) {
  const ctxLabel = document.getElementById('aiContextLabel');
  ctxLabel.textContent = `${result.reaction_name} · ${result.solvent} · ${result.is_barrierless ? 'Barrierless' : `Ea ${result.barrier_kcal.toFixed(1)} kcal/mol`}`;

  const starters = document.getElementById('aiStarters');
  const q1 = result.is_barrierless
    ? 'Why is this reaction barrierless?'
    : `Explain the ${result.frequency_report?.primary_imaginary_cm1?.toFixed(0) || ''} cm⁻¹ mode`;
  const q2 = `How does ${result.solvent} solvation shift ΔE?`;
  const q3 = 'Summarize the bond-breaking & forming sequence';
  starters.innerHTML = [q1, q2, q3]
    .map((q) => `<button class="starter-chip" type="button">${escapeHtml(q)}</button>`)
    .join('');
  bindStarterChips();
}

async function askGroq() {
  const input = document.getElementById('chatInput');
  const sendBtn = document.getElementById('chatSendBtn');
  const q = input.value.trim();
  if (!q) return;
  input.value = '';
  sendBtn.disabled = true;

  appendChat(q, 'user');
  chatHistory.push({ role: 'user', content: q });

  const ctx = activeResult
    ? `Reaction: ${activeResult.reaction_name}. Label: ${activeResult.reaction_label}. Barrierless: ${activeResult.is_barrierless}. Solvent: ${activeResult.solvent} (${activeResult.solvation_mode}). Lane: ${activeResult.lane_used}. Barrier: ${activeResult.barrier_kcal} kcal/mol. dE: ${activeResult.reaction_energy_kcal} kcal/mol. Imaginary freq: ${activeResult.frequency_report?.primary_imaginary_cm1} cm^-1. Endpoints verified: ${activeResult.endpoint_check?.verified}. Validation tier: ${activeResult.validation_tier || 'clean_pass'}. Mismatch reason: ${activeResult.endpoint_check?.mismatch_reason || 'none'}. no_bond_change: ${Boolean(activeResult.irc_sanity?.no_bond_change)}. unphysical_energy: ${Boolean(activeResult.energy_reference?.unphysical_energy)}. reference_mismatch: ${Boolean(activeResult.energy_reference?.reference_mismatch)}.`
    : '';

  try {
    const res = await fetch(`${API_BASE}/api/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ messages: chatHistory, context: ctx }),
    });
    const data = await safeParseJson(res);
    const reply = data.reply || data.error || `HTTP ${res.status} ${res.statusText}`;
    appendChat(reply, 'ai');
    if (data.reply) chatHistory.push({ role: 'assistant', content: data.reply });
  } catch (e) {
    appendChat(`Connection error: ${e.message}`, 'ai');
  } finally {
    sendBtn.disabled = false;
  }
}

function appendChat(text, cls) {
  const msgs = document.getElementById('chatMessages');
  const div = document.createElement('div');
  div.className = `chat-bubble ${cls}`;
  const role = cls === 'user' ? 'You' : 'BondBreak AI';
  div.innerHTML = `<span class="chat-role">${role}</span>${escapeHtml(text).replace(/\n/g, '<br />')}`;
  msgs.appendChild(div);
  msgs.scrollTop = msgs.scrollHeight;
}

// ── Utilities ─────────────────────────────────────────────────────────────────
async function safeParseJson(res) {
  const text = await res.text();
  try {
    return JSON.parse(text);
  } catch {
    return { error: text.slice(0, 180) || `Non-JSON response (HTTP ${res.status})` };
  }
}

function fmtSigned(n) {
  const val = Number(n) || 0;
  return `${val >= 0 ? '+' : ''}${val.toFixed(2)}`;
}

function fmtSigned1(n) {
  const val = Number(n) || 0;
  return `${val >= 0 ? '+' : ''}${val.toFixed(1)}`;
}

function formatRateConstant(k) {
  if (k == null || !Number.isFinite(Number(k))) return null;
  const val = Number(k);
  if (val === 0) return '0 s⁻¹';
  return `${val.toExponential(1).replace('e+', 'e')} s⁻¹`;
}

function formatMismatchReason(reason) {
  const map = {
    endpoint_graph_mismatch: 'basin mismatch',
    valence_perception_ambiguity: 'valence/H ambiguity',
    premature_irc_stop: 'premature IRC stop',
    competing_edge_stretch: 'competing edge stretch',
    solvent_shift: 'solvent shift',
    no_bond_change: 'no bond change',
  };
  if (!reason) return '';
  return map[reason] || String(reason).replace(/_/g, ' ');
}

function escapeHtml(str) {
  return String(str || '').replace(/[&<>"']/g, (m) => (
    { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[m]
  ));
}

// ── Local Simulation History (localStorage, no login) ─────────────────────────
const RECENT_KEY = 'bb_recent_runs_v1';
let compareOverlay = null;

function saveRecentRun(result) {
  if (!result || !result.cache_key) return;
  try {
    const raw = JSON.parse(localStorage.getItem(RECENT_KEY) || '[]');
    const items = Array.isArray(raw) ? raw.filter((it) => it && it.cache_key !== result.cache_key) : [];
    items.unshift({
      cache_key: result.cache_key,
      name: result.reaction_name || `${result.canonical_reactant_smiles} >> ${result.canonical_product_smiles}`,
      solvent: result.solvent || 'gas',
      barrier_kcal: result.barrier_kcal,
      is_barrierless: Boolean(result.is_barrierless),
      validation_tier: result.validation_tier || 'clean_pass',
      ts: Date.now(),
    });
    localStorage.setItem(RECENT_KEY, JSON.stringify(items.slice(0, 12)));
  } catch (_) {}
}

function renderRecentMenu() {
  const listEl = document.getElementById('recentList');
  if (!listEl) return;
  try {
    const raw = JSON.parse(localStorage.getItem(RECENT_KEY) || '[]');
    const items = Array.isArray(raw) ? raw : [];
    if (!items.length) {
      listEl.innerHTML = '<div class="subtle" style="padding:8px 10px;font-size:11.5px;">No recent runs yet.</div>';
      return;
    }
    listEl.innerHTML = items.map((it) => {
      const eaTxt = it.is_barrierless ? 'Barrierless' : (it.barrier_kcal != null ? `Eₐ ${Number(it.barrier_kcal).toFixed(1)}` : '');
      const sub = [it.solvent || 'gas', eaTxt].filter(Boolean).join(' · ');
      return `<a class="recent-item" href="/r/${encodeURIComponent(it.cache_key)}">
        <span>${escapeHtml(String(it.name || '').slice(0, 40))}</span>
        <span class="recent-item-sub">${escapeHtml(sub)}</span>
      </a>`;
    }).join('');
  } catch (_) {}
}

// ── Solvent Compare Overlay ───────────────────────────────────────────────────
async function runSolventCompare(targetSolvent) {
  const deltaEl = document.getElementById('compareDeltaLabel');
  if (!targetSolvent || !activeResult) {
    compareOverlay = null;
    if (deltaEl) { deltaEl.textContent = ''; deltaEl.hidden = true; }
    if (activeResult) drawEnergyProfileSVG(activeResult);
    return;
  }
  if (targetSolvent === activeResult.solvent) {
    compareOverlay = null;
    if (deltaEl) { deltaEl.textContent = 'Same solvent'; deltaEl.hidden = false; }
    drawEnergyProfileSVG(activeResult);
    return;
  }
  if (deltaEl) { deltaEl.textContent = `Running ${targetSolvent}…`; deltaEl.hidden = false; }
  try {
    const payload = {
      reactant_smiles: activeResult.canonical_reactant_smiles,
      product_smiles: activeResult.canonical_product_smiles,
      total_charge: activeResult.total_charge ?? 0,
      spin_multiplicity: activeResult.spin_multiplicity ?? 1,
      solvent: targetSolvent,
      is_ionic: Boolean(activeResult.is_ionic),
    };
    const res = await fetch(`${API_BASE}/api/simulate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const data = await safeParseJson(res);
    let cmpRes = null;
    if (res.status === 200) {
      cmpRes = data.result || data;
    } else if (res.status === 202 && data.job_id) {
      for (let i = 0; i < 60; i++) {
        await new Promise((r) => setTimeout(r, 1500));
        const pr = await fetch(`${API_BASE}/api/jobs/${encodeURIComponent(data.job_id)}`);
        const pj = await safeParseJson(pr);
        if (pj.status === 'completed' && pj.result) { cmpRes = pj.result; break; }
        if (pj.status === 'failed') throw new Error(pj.error || 'Comparison failed');
      }
    } else {
      throw new Error(data.error || `HTTP ${res.status}`);
    }
    if (!cmpRes) throw new Error('Timed out');
    const energies = (cmpRes.solvent === 'gas' ? cmpRes.energies_gas_kcal : cmpRes.energies_solvated_kcal) || cmpRes.energies_gas_kcal || [];
    compareOverlay = { solvent: targetSolvent, energies, barrier_kcal: cmpRes.barrier_kcal };
    const ddEa = Number(cmpRes.barrier_kcal ?? 0) - Number(activeResult.barrier_kcal ?? 0);
    if (deltaEl) {
      deltaEl.textContent = `ΔEₐ ${ddEa >= 0 ? '+' : ''}${ddEa.toFixed(1)} vs ${activeResult.solvent}`;
      deltaEl.hidden = false;
    }
    drawEnergyProfileSVG(activeResult);
  } catch (err) {
    compareOverlay = null;
    if (deltaEl) { deltaEl.textContent = `Compare error`; deltaEl.title = err.message; deltaEl.hidden = false; }
  }
}
