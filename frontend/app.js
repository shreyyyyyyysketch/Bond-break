/* BondBreak v6.1 Frontend Controller
 * - Real SSE progress streaming with Last-Event-ID resume & polling fallback (NO fake timers!)
 * - GPU waiting room UI ("Position #X in GPU queue...")
 * - Multi-step mechanism decomposition cards (e.g. Aldol Condensation)
 * - 3Dmol.js solid + dashed/translucent partial-bond cylinders (Alvarez dual-threshold)
 * - Mobile browser detection: 30 FPS cap + reduced cylinder tessellation
 * - One-click client-side exports: .webm/.mp4, .gif, .csv, .xyz
 */

// ── API Base Detection ────────────────────────────────────────────────────────
const API_BASE = window.BONDBREAK_API_BASE || (
  location.protocol === 'file:' ? 'http://localhost:8000' : ''
);

// ── Mobile Detection & Quality Profile ────────────────────────────────────────
const IS_MOBILE = (
  /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent || '') ||
  (window.matchMedia && window.matchMedia('(pointer: coarse)').matches) ||
  window.innerWidth <= 640
);
const TARGET_FPS = IS_MOBILE ? 30 : 60;
const MIN_RENDER_INTERVAL_MS = Math.round(1000 / TARGET_FPS);

// ── Chemistry Display Tables ──────────────────────────────────────────────────
const ELEMENT_COLORS = {
  H: '#f8fafc', B: '#ffb5b5', C: '#4f5565', N: '#3b82f6', O: '#ef4444',
  F: '#84cc16', Si: '#eab308', P: '#f97316', S: '#facc15', Cl: '#22c55e',
  Br: '#a62929', I: '#9333ea', Na: '#8b5cf6', K: '#7c3aed', Ca: '#22c55e',
  Fe: '#ea580c', Cu: '#d97706', Zn: '#64748b', default: '#cbd5e1',
};
const ATOM_RADII = {
  H: 0.24, B: 0.36, C: 0.40, N: 0.38, O: 0.36, F: 0.32,
  Si: 0.46, P: 0.44, S: 0.43, Cl: 0.42, Br: 0.48, I: 0.52,
};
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

// ── Mutable State ─────────────────────────────────────────────────────────────
let viewer = null;
let rafId = null;
let isPlaying = false;
let lastAnimTick = 0;
let currentFrameDelayMs = 130;
let frameIndex = 0;

let activeResult = null;
let activePlan = null;
let activeEventSource = null;
let pollTimer = null;
let elapsedTimer = null;
let jobStartMs = 0;
let lastEventId = '0-0';
let activeJobId = null;
let chatHistory = [];
let cameraInitialized = false;

// ── Init ──────────────────────────────────────────────────────────────────────
window.addEventListener('DOMContentLoaded', () => {
  const perfPill = document.getElementById('mobilePerfPill');
  if (IS_MOBILE) {
    perfPill.textContent = 'Mobile · 30 FPS Cap · Low-Poly';
    perfPill.classList.add('mobile-on');
  } else {
    perfPill.textContent = 'Desktop · 60 FPS · Full Quality';
  }

  document.getElementById('rxnInput').addEventListener('keydown', (e) => {
    if (e.key === 'Enter') handleDecomposeOrSimulate();
  });
  document.getElementById('chatInput').addEventListener('keydown', (e) => {
    if (e.key === 'Enter') askGroq();
  });

  fetchHealth();
});

async function fetchHealth() {
  try {
    const res = await fetch(`${API_BASE}/health`);
    if (!res.ok) return;
    const h = await res.json();
    document.getElementById('backendPill').textContent =
      `Backend: ${h.worker_backend} · MLIP: ${h.mlip_backend} · Queue: ${h.queue_length}`;
  } catch {
    document.getElementById('backendPill').textContent = 'API offline';
  }
}

function setExample(el) {
  document.getElementById('rxnInput').value = el.textContent.trim();
}

function setStatus(msg, cls = '') {
  const el = document.getElementById('statusLine');
  el.className = cls;
  el.innerHTML = msg;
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
async function handleDecomposeOrSimulate() {
  const rxn = document.getElementById('rxnInput').value.trim();
  if (!rxn) return;
  const solvent = document.getElementById('solventSelect').value || null;

  stopActiveStreams();
  setStatus('<span class="spinner"></span>Analyzing reaction & decomposing elementary steps...');
  document.getElementById('simulateBtn').disabled = true;
  document.getElementById('decomposeBtn').disabled = true;

  try {
    const res = await fetch(`${API_BASE}/api/decompose`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ reaction: rxn, solvent }),
    });
    const data = await res.json();
    if (!res.ok) {
      const errMsg = data?.detail?.error || data?.error || 'Failed to parse reaction.';
      setStatus(`❌ ${errMsg}`, 'error');
      return;
    }

    activePlan = data;
    renderPlanSteps(data);

    // For single-step reactions, immediately dispatch the simulation!
    if (data.elementary_steps.length === 1) {
      await simulateStep(data.elementary_steps[0], data.reaction_name);
    } else {
      setStatus(
        `Decomposed into ${data.elementary_steps.length} single-TS elementary steps (${data.source}). Pick a step below or click "Run All Sequentially".`,
        'warn'
      );
    }
  } catch (e) {
    setStatus(`❌ Network error calling /api/decompose: ${e.message}`, 'error');
  } finally {
    document.getElementById('simulateBtn').disabled = false;
    document.getElementById('decomposeBtn').disabled = false;
  }
}

function renderPlanSteps(plan) {
  const panel = document.getElementById('stepsPanel');
  const grid = document.getElementById('stepsGrid');
  const headerMeta = document.getElementById('planMeta');
  grid.innerHTML = '';

  headerMeta.textContent =
    `${plan.reaction_name} · ${plan.elementary_steps.length} step(s) · ${plan.solvent} · charge ${plan.total_charge >= 0 ? '+' : ''}${plan.total_charge} · mult ${plan.spin_multiplicity}`;
  document.getElementById('planRationale').textContent = plan.rationale || '';
  document.getElementById('runAllStepsBtn').style.display = plan.elementary_steps.length > 1 ? 'inline-block' : 'none';

  plan.elementary_steps.forEach((step) => {
    const card = document.createElement('div');
    card.className = 'step-card';
    card.id = `step-card-${step.step_index}`;
    card.innerHTML = `
      <div class="step-tags">
        <span class="tag">Step ${step.step_index}</span>
        <span class="tag">${step.reaction_class.replace('_', ' ')}</span>
        ${step.is_ionic ? '<span class="tag ionic">Ionic · Δ-Solv</span>' : '<span class="tag">Neutral</span>'}
      </div>
      <div class="step-card-title">${escapeHtml(step.name)}</div>
      <div class="step-card-desc">${escapeHtml(step.description)}</div>
      <div class="step-card-smiles">${escapeHtml(step.reactant_smiles)} &gt;&gt; ${escapeHtml(step.product_smiles)}</div>
      <button class="btn btn-secondary btn-sm" type="button">Simulate Step ${step.step_index}</button>
    `;
    card.querySelector('button').addEventListener('click', () => simulateStep(step, plan.reaction_name));
    grid.appendChild(card);
  });

  panel.classList.add('visible');
}

async function runAllStepsSequentially() {
  if (!activePlan || !activePlan.elementary_steps.length) return;
  for (const step of activePlan.elementary_steps) {
    setStatus(`<span class="spinner"></span>Running Step ${step.step_index}/${activePlan.elementary_steps.length}: ${step.name}...`);
    const ok = await simulateStep(step, activePlan.reaction_name, /* waitCompletion */ true);
    if (!ok) break;
  }
}

async function simulateStep(step, reactionName, waitCompletion = false) {
  stopActiveStreams();
  document.querySelectorAll('.step-card').forEach((c) => c.classList.remove('selected'));
  const card = document.getElementById(`step-card-${step.step_index}`);
  if (card) card.classList.add('selected');

  const solventOverride = document.getElementById('solventSelect').value || step.solvent;
  const forceRecompute = document.getElementById('forceRecomputeChk').checked;

  setStatus(`<span class="spinner"></span>Validating step "${step.name}" with RDKit Gatekeeper...`);

  try {
    const res = await fetch(`${API_BASE}/api/simulate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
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
      }),
    });

    const data = await res.json();

    if (res.status === 400) {
      setStatus(`❌ Gatekeeper rejected (${data.error_code}): ${data.error}`, 'error');
      return false;
    }

    if (res.status === 200) {
      // Instant Canonical Cache Hit!
      hideQueuePanel();
      onSimulationComplete(data);
      setStatus(
        `⚡ Canonical cache hit · ${data.frame_count} frames · barrier ${data.barrier_kcal.toFixed(2)} kcal/mol (${data.solvent})`
      );
      return true;
    }

    if (res.status === 202) {
      activeJobId = data.job_id;
      lastEventId = '0-0';
      showQueuePanel(data);
      return await connectSSEWithFallback(data.job_id, waitCompletion);
    }

    setStatus(`❌ Unexpected API response (${res.status}): ${data.error || 'unknown error'}`, 'error');
    return false;
  } catch (e) {
    setStatus(`❌ Connection error: ${e.message}`, 'error');
    return false;
  }
}

// ── GPU Waiting Room & Real SSE + Last-Event-ID + Polling Fallback ────────────
function showQueuePanel(accepted) {
  const panel = document.getElementById('queuePanel');
  panel.classList.add('visible');
  document.getElementById('logDrawer').textContent = '';
  document.getElementById('queueWorkerTag').textContent =
    `worker: ${accepted.worker_backend} · cache: ${accepted.cache_key.slice(0, 12)}…`;
  document.getElementById('queueTitle').textContent =
    `Position #${accepted.queue_position} in GPU queue...`;
  document.getElementById('queueSub').textContent = `Job ${accepted.job_id.slice(0, 10)} · SSE stream connecting...`;
  updateProgressUI('queued', 0, `Position #${accepted.queue_position} in GPU queue...`);

  jobStartMs = Date.now();
  elapsedTimer = setInterval(() => {
    const sec = ((Date.now() - jobStartMs) / 1000).toFixed(1);
    document.getElementById('elapsedLabel').textContent = `${sec}s elapsed`;
  }, 200);
}

function hideQueuePanel() {
  document.getElementById('queuePanel').classList.remove('visible');
  if (elapsedTimer) {
    clearInterval(elapsedTimer);
    elapsedTimer = null;
  }
}

function updateProgressUI(stage, pct, message, queuePos = 0) {
  document.getElementById('progressFill').style.width = `${Math.max(0, Math.min(100, pct))}%`;
  document.getElementById('progressPct').textContent = `${pct}%`;
  document.getElementById('progressLabel').textContent = message;

  if (queuePos > 0) {
    document.getElementById('queueTitle').textContent = `Position #${queuePos} in GPU queue...`;
  } else if (stage === 'done') {
    document.getElementById('queueTitle').textContent = 'Simulation Complete';
  } else if (stage === 'failed') {
    document.getElementById('queueTitle').textContent = 'Simulation Failed';
  } else {
    document.getElementById('queueTitle').textContent = `Running: ${stage.replace('_', ' ')}`;
  }

  const activeIdx = STAGE_ORDER.findIndex((s) => s.key === stage);
  const strip = document.getElementById('stageChips');
  strip.innerHTML = '';
  STAGE_ORDER.forEach((s, idx) => {
    const chip = document.createElement('span');
    chip.className = 'stage-chip';
    if (stage === 'done' || (activeIdx >= 0 && idx < activeIdx)) chip.classList.add('done');
    else if (idx === activeIdx) chip.classList.add('active');
    chip.textContent = s.label;
    strip.appendChild(chip);
  });

  const log = document.getElementById('logDrawer');
  const line = `[${new Date().toISOString().slice(11, 19)}] [${stage}] (${pct}%) ${message}\n`;
  log.textContent += line;
  log.scrollTop = log.scrollHeight;
}

function connectSSEWithFallback(jobId, waitCompletion) {
  return new Promise((resolve) => {
    let settled = false;
    let sseRetries = 0;

    function finish(ok) {
      if (settled) return;
      settled = true;
      stopActiveStreams();
      resolve(ok);
    }

    function startPollingFallback() {
      if (pollTimer || settled) return;
      document.getElementById('queueSub').textContent = 'Polling fallback active (GET /api/jobs/:id)';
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
            setStatus(`❌ ${job.error || 'Simulation failed'}`, 'error');
            finish(false);
          }
        } catch {
          // keep retrying gently
        }
      }, 900);
    }

    function openSSE() {
      if (settled) return;
      const url = `${API_BASE}/api/jobs/${jobId}/stream?last_event_id=${encodeURIComponent(lastEventId)}`;
      const es = new EventSource(url);
      activeEventSource = es;
      document.getElementById('queueSub').textContent = `Live SSE stream (resume cursor: ${lastEventId})`;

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

      es.addEventListener('terminal', async (ev) => {
        es.close();
        try {
          const r = await fetch(`${API_BASE}/api/jobs/${jobId}`);
          const job = await r.json();
          if (job.status === 'completed' && job.result) {
            onSimulationComplete(job.result);
            finish(true);
          } else {
            setStatus(`❌ ${job.error || 'Simulation failed'}`, 'error');
            finish(false);
          }
        } catch (err) {
          setStatus(`❌ Failed retrieving completed job payload: ${err.message}`, 'error');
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

    if (!waitCompletion) {
      // Still resolves when job finishes so callers can await cleanly.
    }
  });
}

// ── Render Simulation Results ─────────────────────────────────────────────────
function onSimulationComplete(result) {
  activeResult = result;
  cameraInitialized = false;
  frameIndex = 0;

  if (elapsedTimer) {
    clearInterval(elapsedTimer);
    elapsedTimer = null;
  }

  const freq = result.frequency_report || {};
  const ep = result.endpoint_check || {};
  const isBarrierless = Boolean(result.is_barrierless);
  const label = result.reaction_label || (isBarrierless ? 'Barrierless / Spontaneous (No Saddle Point)' : (freq.verified_ts ? 'Verified TS Saddle Point' : 'Unverified TS Candidate'));
  const imagText = freq.primary_imaginary_cm1 != null ? `ν_imag = ${freq.primary_imaginary_cm1.toFixed(1)} cm⁻¹` : 'no imag';
  const projText = freq.reacting_atom_fraction != null
    ? ` · rxn-mode ${Math.round(freq.reacting_atom_fraction * 100)}%`
    : '';

  if (isBarrierless) {
    setStatus(
      `✓ ${label} · ${result.frame_count} frames · Ea ≈ ${result.barrier_kcal.toFixed(2)} kcal/mol · ΔE = ${result.reaction_energy_kcal >= 0 ? '+' : ''}${result.reaction_energy_kcal.toFixed(2)} kcal/mol`,
      ''
    );
  } else {
    setStatus(
      `✓ ${label} · ${result.frame_count} frames · ${result.symbols.length} atoms · ${result.lane_used} · ${imagText} · Ea = ${result.barrier_kcal.toFixed(2)} kcal/mol`,
      freq.verified_ts && ep.verified ? '' : 'warn'
    );
  }

  // Telemetry pills
  const strip = document.getElementById('telemetryStrip');
  strip.innerHTML = `
    <span class="tag ${isBarrierless ? 'verified' : (freq.verified_ts ? 'verified' : 'warn')}">${escapeHtml(label)}</span>
    ${isBarrierless
      ? '<span class="tag verified">No Saddle Point (Spontaneous)</span>'
      : `<span class="tag ${freq.verified_ts ? 'verified' : 'warn'}">TS Freq: ${imagText} (${freq.imaginary_count || 0} imag)${projText}</span>`}
    <span class="tag ${ep.verified ? 'verified' : 'warn'}">Endpoints: ${ep.verified ? 'Verified R↔P' : 'Mismatch'}</span>
    <span class="tag">Lane: ${result.lane_used}</span>
    <span class="tag">Solvation: ${result.solvation_mode}</span>
    <span class="tag">AAM: ${result.mapping_method} (${Math.round((result.mapping_confidence || 0) * 100)}%)</span>
    <span class="tag">Ea: ${result.barrier_kcal.toFixed(2)} kcal/mol (${result.barrier_ev.toFixed(3)} eV)</span>
    <span class="tag">ΔE_rxn: ${result.reaction_energy_kcal >= 0 ? '+' : ''}${result.reaction_energy_kcal.toFixed(2)} kcal/mol</span>
    ${result.cache_hit ? '<span class="tag verified">Cache Hit</span>' : ''}
  `;

  if (result.warnings && result.warnings.length) {
    const warnEl = document.getElementById('resultWarnings');
    warnEl.style.display = 'block';
    warnEl.textContent = '⚠ ' + result.warnings.join(' | ');
  } else {
    document.getElementById('resultWarnings').style.display = 'none';
  }

  buildLegend(result.symbols);
  document.getElementById('viewerPanel').classList.add('visible');
  document.getElementById('energyPanel').classList.add('visible');
  document.getElementById('chatPanel').classList.add('visible');

  const scrubber = document.getElementById('scrubber');
  scrubber.max = Math.max(0, result.frames.length - 1);
  scrubber.value = 0;

  initViewer();
  drawEnergyProfile(result);
  startPlayback();
}

function initViewer() {
  const el = document.getElementById('viewer');
  el.innerHTML = '';
  viewer = $3Dmol.createViewer(el, {
    backgroundColor: '#020206',
    antialias: !IS_MOBILE,
    preserveDrawingBuffer: true, // REQUIRED for canvas.captureStream(), MP4/WebM & GIF export!
  });
}

function buildXYZ(positions, symbols) {
  let xyz = `${positions.length}\n\n`;
  for (let i = 0; i < positions.length; i++) {
    xyz += `${symbols[i]} ${positions[i][0].toFixed(4)} ${positions[i][1].toFixed(4)} ${positions[i][2].toFixed(4)}\n`;
  }
  return xyz;
}

function addDashedCylinder(p1, p2, radius, color, opacity, segments) {
  const dx = p2.x - p1.x;
  const dy = p2.y - p1.y;
  const dz = p2.z - p1.z;
  const step = 1.0 / (segments * 2 - 1);
  for (let s = 0; s < segments; s++) {
    const t0 = s * 2 * step;
    const t1 = Math.min(1.0, t0 + step * 1.05);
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

  viewer.removeAllModels();
  viewer.removeAllShapes();

  const xyz = buildXYZ(positions, symbols);
  viewer.addModel(xyz, 'xyz');
  viewer.setStyle({}, { sphere: { radius: 0 } });

  const sphereRes = IS_MOBILE ? 10 : 18;
  symbols.forEach((sym, i) => {
    viewer.setStyle(
      { index: i },
      {
        sphere: {
          radius: ATOM_RADII[sym] || 0.38,
          color: ELEMENT_COLORS[sym] || ELEMENT_COLORS.default,
          quality: sphereRes,
        },
      }
    );
  });

  if (bondsV2 && bondsV2.length) {
    const dashCount = IS_MOBILE ? 4 : 7;
    bondsV2.forEach((b) => {
      const p1 = { x: positions[b.i][0], y: positions[b.i][1], z: positions[b.i][2] };
      const p2 = { x: positions[b.j][0], y: positions[b.j][1], z: positions[b.j][2] };

      if (b.status === 'solid') {
        const order = Math.max(1, Math.round(b.order));
        const baseR = order === 1 ? 0.11 : order === 2 ? 0.085 : 0.068;
        const color = '#5e8f85';
        if (order === 1) {
          viewer.addCylinder({ start: p1, end: p2, radius: baseR, color, fromCap: 1, toCap: 1 });
        } else {
          const offsets = order === 2 ? [-0.085, 0.085] : [-0.11, 0, 0.11];
          const dx = p2.x - p1.x;
          const dy = p2.y - p1.y;
          const len = Math.hypot(dx, dy) || 1;
          offsets.forEach((off) => {
            const ox = (-dy / len) * off;
            const oy = (dx / len) * off;
            viewer.addCylinder({
              start: { x: p1.x + ox, y: p1.y + oy, z: p1.z },
              end: { x: p2.x + ox, y: p2.y + oy, z: p2.z },
              radius: baseR,
              color,
              fromCap: 1,
              toCap: 1,
            });
          });
        }
      } else {
        // Dual-threshold partial / forming-breaking bond -> dashed translucent cylinder!
        const partialColor =
          b.kind === 'breaking' ? '#ff6b6b' : b.kind === 'forming' ? '#00f5c4' : '#ffb347';
        const opacity = Math.max(0.28, Math.min(0.92, b.strength || 0.55));
        const rad = Math.max(0.055, 0.095 * (b.strength || 0.6));
        addDashedCylinder(p1, p2, rad, partialColor, opacity, dashCount);
      }
    });
  } else {
    bondsLegacy.forEach(([i, j]) => {
      const p1 = { x: positions[i][0], y: positions[i][1], z: positions[i][2] };
      const p2 = { x: positions[j][0], y: positions[j][1], z: positions[j][2] };
      viewer.addCylinder({ start: p1, end: p2, radius: 0.11, color: '#5e8f85', fromCap: 1, toCap: 1 });
    });
  }

  if (!cameraInitialized) {
    viewer.zoomTo();
    cameraInitialized = true;
  }
  viewer.render();

  const tsTag = safeIdx === activeResult.ts_frame_index ? ' · TS' : '';
  document.getElementById('frameCounter').textContent = `${safeIdx + 1}/${frames.length}${tsTag}`;
  document.getElementById('scrubber').value = safeIdx;
  highlightEnergyCursor(safeIdx);
}

// ── rAF Playback Loop with Mobile 30 FPS Cap ──────────────────────────────────
function startPlayback() {
  isPlaying = true;
  document.getElementById('playBtn').textContent = '⏸';
  lastAnimTick = 0;
  if (rafId) cancelAnimationFrame(rafId);

  const loop = (ts) => {
    if (!isPlaying || !activeResult) return;
    const minInterval = Math.max(currentFrameDelayMs, MIN_RENDER_INTERVAL_MS);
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
    document.getElementById('playBtn').textContent = '▶';
  } else {
    startPlayback();
  }
}

function scrubTo(val) {
  isPlaying = false;
  if (rafId) cancelAnimationFrame(rafId);
  document.getElementById('playBtn').textContent = '▶';
  frameIndex = parseInt(val, 10) || 0;
  renderFrame(frameIndex);
}

function updateSpeed(val) {
  document.getElementById('speedLabel').textContent = val;
  currentFrameDelayMs = Math.round(900 / (parseInt(val, 10) + 1));
}

function buildLegend(symbols) {
  const unique = [...new Set(symbols)].sort();
  const legend = document.getElementById('legend');
  legend.innerHTML = '<span class="panel-label">Elements</span>';
  unique.forEach((sym) => {
    const item = document.createElement('span');
    item.className = 'legend-item';
    item.innerHTML = `<span class="legend-dot" style="background:${ELEMENT_COLORS[sym] || ELEMENT_COLORS.default}"></span>${sym}`;
    legend.appendChild(item);
  });
  legend.innerHTML += `
    <span class="legend-item" style="margin-left:auto"><span class="legend-dash"></span>Forming (1.15–1.40 R)</span>
    <span class="legend-item"><span class="legend-dash breaking"></span>Breaking (1.15–1.40 R)</span>
  `;
}

// ── Energy Profile Canvas (Gas vs. Solvated kcal/mol) ─────────────────────────
function drawEnergyProfile(result) {
  const canvas = document.getElementById('energyCanvas');
  const dpr = window.devicePixelRatio || 1;
  const W = Math.max(300, canvas.parentElement.clientWidth - 44);
  const H = 190;
  canvas.width = W * dpr;
  canvas.height = H * dpr;
  canvas.style.width = `${W}px`;
  canvas.style.height = `${H}px`;

  const ctx = canvas.getContext('2d');
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, W, H);

  const gas = result.energies_gas_kcal || [];
  const solv = result.energies_solvated_kcal || gas;
  const all = gas.concat(solv);
  const minE = Math.min(...all);
  const maxE = Math.max(...all);
  const span = maxE - minE || 1;
  const pad = { top: 24, right: 18, bottom: 26, left: 58 };
  const pw = W - pad.left - pad.right;
  const ph = H - pad.top - pad.bottom;

  const ex = (i) => pad.left + (i / Math.max(gas.length - 1, 1)) * pw;
  const ey = (e) => pad.top + ph - ((e - minE) / span) * ph;

  // Baseline zero axis
  if (minE < 0 && maxE > 0) {
    ctx.strokeStyle = 'rgba(255,255,255,0.08)';
    ctx.beginPath();
    ctx.moveTo(pad.left, ey(0));
    ctx.lineTo(W - pad.right, ey(0));
    ctx.stroke();
  }

  // Gas curve (dashed slate)
  if (gas.length > 1) {
    ctx.beginPath();
    ctx.setLineDash([5, 4]);
    gas.forEach((e, i) => (i === 0 ? ctx.moveTo(ex(i), ey(e)) : ctx.lineTo(ex(i), ey(e))));
    ctx.strokeStyle = '#7b8aa8';
    ctx.lineWidth = 1.6;
    ctx.stroke();
    ctx.setLineDash([]);
  }

  // Solvated curve (solid accent)
  if (solv.length > 1) {
    ctx.beginPath();
    solv.forEach((e, i) => (i === 0 ? ctx.moveTo(ex(i), ey(e)) : ctx.lineTo(ex(i), ey(e))));
    ctx.strokeStyle = '#00f5c4';
    ctx.lineWidth = 2.4;
    ctx.stroke();
  }

  // TS marker (only draw saddle-point marker when NOT barrierless!)
  if (!result.is_barrierless) {
    const tsIdx = Math.min(Math.max(result.ts_frame_index || 0, 0), solv.length - 1);
    ctx.beginPath();
    ctx.arc(ex(tsIdx), ey(solv[tsIdx]), 5, 0, Math.PI * 2);
    ctx.fillStyle = '#ff4d6d';
    ctx.fill();
  }

  ctx.fillStyle = '#78809a';
  ctx.font = '10px "Space Mono", monospace';
  ctx.textAlign = 'right';
  ctx.fillText(`${maxE.toFixed(1)}`, pad.left - 8, pad.top + 4);
  ctx.fillText(`${minE.toFixed(1)}`, pad.left - 8, pad.top + ph);
  ctx.textAlign = 'left';
  ctx.fillText('kcal/mol', 4, pad.top - 8);

  const labelSuffix = result.is_barrierless ? ' · Barrierless (No TS)' : '';
  document.getElementById('barrierSummary').textContent =
    `Ea = ${result.barrier_kcal.toFixed(2)} kcal/mol (${result.barrier_ev.toFixed(3)} eV) · ΔE = ${result.reaction_energy_kcal >= 0 ? '+' : ''}${result.reaction_energy_kcal.toFixed(2)} kcal/mol${labelSuffix}`;

  canvas.onclick = (evt) => {
    const rect = canvas.getBoundingClientRect();
    const x = evt.clientX - rect.left;
    const t = Math.max(0, Math.min(1, (x - pad.left) / pw));
    scrubTo(Math.round(t * (result.frames.length - 1)));
  };
}

function highlightEnergyCursor(idx) {
  if (!activeResult) return;
  drawEnergyProfile(activeResult);
  const canvas = document.getElementById('energyCanvas');
  const dpr = window.devicePixelRatio || 1;
  const W = canvas.width / dpr;
  const H = canvas.height / dpr;
  const pad = { top: 24, right: 18, bottom: 26, left: 58 };
  const pw = W - pad.left - pad.right;
  const ph = H - pad.top - pad.bottom;
  const x = pad.left + (idx / Math.max(activeResult.frames.length - 1, 1)) * pw;
  const ctx = canvas.getContext('2d');
  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.strokeStyle = 'rgba(255,255,255,0.28)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(x, pad.top);
  ctx.lineTo(x, pad.top + ph);
  ctx.stroke();
  ctx.restore();
}

// ── Client-Side One-Click Exports (.webm/.mp4, .gif, .csv, .xyz) ──────────────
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

function exportXYZ() {
  if (!activeResult) return;
  const lines = [];
  const syms = activeResult.symbols;
  activeResult.frames.forEach((frame, idx) => {
    const eGas = activeResult.energies_gas_kcal[idx] ?? 0;
    const eSolv = activeResult.energies_solvated_kcal[idx] ?? eGas;
    const tsTag = idx === activeResult.ts_frame_index ? ' TS' : '';
    lines.push(`${syms.length}`);
    lines.push(`frame=${idx}${tsTag} E_gas_kcal=${eGas.toFixed(3)} E_solv_kcal=${eSolv.toFixed(3)} solvent=${activeResult.solvent}`);
    frame.forEach(([x, y, z], a) => {
      lines.push(`${syms[a]} ${x.toFixed(5)} ${y.toFixed(5)} ${z.toFixed(5)}`);
    });
  });
  triggerDownload(new Blob([lines.join('\n') + '\n'], { type: 'chemical/x-xyz' }), 'bondbreak_irc.xyz');
  document.getElementById('exportStatus').textContent = 'Exported bondbreak_irc.xyz';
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
    const isTs = i === activeResult.ts_frame_index ? 1 : 0;
    rows.push(`${i},${rc},${arc},${eGas},${eSolv},${eEv},${isTs}`);
  }
  triggerDownload(new Blob([rows.join('\n') + '\n'], { type: 'text/csv' }), 'bondbreak_energies.csv');
  document.getElementById('exportStatus').textContent = 'Exported bondbreak_energies.csv';
}

function getViewerCanvas() {
  return document.querySelector('#viewer canvas');
}

async function exportVideo() {
  if (!activeResult) return;
  const canvas = getViewerCanvas();
  if (!canvas || !canvas.captureStream || typeof MediaRecorder === 'undefined') {
    document.getElementById('exportStatus').textContent = 'MediaRecorder/captureStream unsupported in this browser.';
    return;
  }

  const expStatus = document.getElementById('exportStatus');
  const candidates = [
    { mime: 'video/mp4;codecs=avc1', ext: 'mp4' },
    { mime: 'video/mp4', ext: 'mp4' },
    { mime: 'video/webm;codecs=vp9', ext: 'webm' },
    { mime: 'video/webm;codecs=vp8', ext: 'webm' },
    { mime: 'video/webm', ext: 'webm' },
  ];
  const chosen = candidates.find((c) => MediaRecorder.isTypeSupported(c.mime)) || { mime: '', ext: 'webm' };

  expStatus.textContent = `Recording trajectory (${chosen.ext.toUpperCase()})...`;
  const wasPlaying = isPlaying;
  isPlaying = false;
  if (rafId) cancelAnimationFrame(rafId);

  const stream = canvas.captureStream(IS_MOBILE ? 24 : 30);
  const recorder = new MediaRecorder(stream, chosen.mime ? { mimeType: chosen.mime } : undefined);
  const chunks = [];
  recorder.ondataavailable = (e) => { if (e.data && e.data.size) chunks.push(e.data); };

  const done = new Promise((res) => {
    recorder.onstop = () => res();
  });

  recorder.start();
  for (let i = 0; i < activeResult.frames.length; i++) {
    renderFrame(i);
    await new Promise((r) => setTimeout(r, 70));
  }
  recorder.stop();
  await done;

  const blob = new Blob(chunks, { type: chosen.mime || 'video/webm' });
  triggerDownload(blob, `bondbreak_reaction.${chosen.ext}`);
  expStatus.textContent = `Exported bondbreak_reaction.${chosen.ext}`;
  if (wasPlaying) startPlayback();
}

async function exportGIF() {
  if (!activeResult || !window.BondBreakGIF) return;
  const srcCanvas = getViewerCanvas();
  if (!srcCanvas) return;

  const expStatus = document.getElementById('exportStatus');
  expStatus.textContent = 'Encoding GIF89a in browser...';
  const wasPlaying = isPlaying;
  isPlaying = false;
  if (rafId) cancelAnimationFrame(rafId);

  const w = IS_MOBILE ? 260 : 380;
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
  expStatus.textContent = `Exported bondbreak_reaction.gif (${framesRGBA.length} frames)`;
  if (wasPlaying) startPlayback();
}

// ── Groq Chat Q&A ─────────────────────────────────────────────────────────────
async function askGroq() {
  const input = document.getElementById('chatInput');
  const q = input.value.trim();
  if (!q) return;
  input.value = '';
  appendChat(q, 'user');
  chatHistory.push({ role: 'user', content: q });

  const ctx = activeResult
    ? `Reaction: ${activeResult.reaction_name}. Step: ${activeResult.step_name}. Solvent: ${activeResult.solvent} (${activeResult.solvation_mode}). Lane: ${activeResult.lane_used}. Barrier: ${activeResult.barrier_kcal} kcal/mol. Imaginary freq: ${activeResult.frequency_report?.primary_imaginary_cm1} cm^-1. Endpoints verified: ${activeResult.endpoint_check?.verified}.`
    : '';

  try {
    const res = await fetch(`${API_BASE}/api/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ messages: chatHistory, context: ctx }),
    });
    const data = await res.json();
    appendChat(data.reply || data.error || 'No response', 'ai');
    if (data.reply) chatHistory.push({ role: 'assistant', content: data.reply });
  } catch (e) {
    appendChat(`Connection error: ${e.message}`, 'ai');
  }
}

function appendChat(text, cls) {
  const msgs = document.getElementById('chatMessages');
  const div = document.createElement('div');
  div.className = `chat-msg ${cls}`;
  div.textContent = text;
  msgs.appendChild(div);
  msgs.scrollTop = msgs.scrollHeight;
}

function escapeHtml(str) {
  return String(str || '').replace(/[&<>"']/g, (m) => (
    { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[m]
  ));
}
