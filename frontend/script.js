/**
 * script.js — ScanSure AI Frontend Logic
 * Handles: file upload, drag & drop, API call, result rendering, Chart.js
 */

// ── Config ────────────────────────────────────────────────────────────────
const API_URL = 'http://localhost:8000/predict';

// Class metadata: color, emoji, fill class, explanation
const CLASS_META = {
  glioma: {
    color:   '#ff1744',
    fill:    'fill-red',
    text:    'text-red',
    emoji:   '🔴',
    glow:    '#ff1744',
    title:   'Glioma Detected',
    label:   'Tumor Detected',
    exp:     '🔬',
    expTitle:'What is Glioma?',
    expText: 'Glioma is a type of tumor that originates in the glial cells of the brain or spinal cord. It ranges from slow-growing low-grade tumors to aggressive glioblastomas. Symptoms may include headaches, seizures, and cognitive changes. Immediate consultation with a neurologist or oncologist is strongly recommended.',
  },
  meningioma: {
    color:   '#ff9100',
    fill:    'fill-orange',
    text:    'text-orange',
    emoji:   '🟠',
    glow:    '#ff9100',
    title:   'Meningioma Detected',
    label:   'Tumor Detected',
    exp:     '🧬',
    expTitle:'What is Meningioma?',
    expText: 'Meningioma arises from the meninges — the membranes surrounding the brain and spinal cord. Most meningiomas are benign and slow-growing. Many are discovered incidentally and may not require immediate treatment. Regular MRI monitoring is typically recommended. Please consult a neurosurgeon for a full evaluation.',
  },
  notumor: {
    color:   '#00e676',
    fill:    'fill-green',
    text:    'text-green',
    emoji:   '✅',
    glow:    '#00e676',
    title:   'No Tumor Detected',
    label:   'No Tumor Detected',
    exp:     '💚',
    expTitle:'Result: Clear',
    expText: 'The AI model did not detect signs of a brain tumor in this MRI scan. However, this is an AI-based screening tool and should not replace a professional medical diagnosis. If you are experiencing neurological symptoms, please consult a qualified physician for a comprehensive evaluation.',
  },
  pituitary: {
    color:   '#d500f9',
    fill:    'fill-purple',
    text:    'text-purple',
    emoji:   '🟣',
    glow:    '#d500f9',
    title:   'Pituitary Tumor Detected',
    label:   'Tumor Detected',
    exp:     '🧠',
    expTitle:'What is a Pituitary Tumor?',
    expText: 'Pituitary adenomas are growths in the pituitary gland at the base of the brain. Most are benign and grow slowly. They can affect hormone production and may cause vision problems, headaches, or hormonal imbalances. Treatment options include medication, surgery, or radiation therapy. Consult an endocrinologist or neurosurgeon.',
  },
};

// Fallback for simple "Tumor / No Tumor" API responses
const SIMPLE_META = {
  tumor: {
    color: '#ff1744', fill: 'fill-red', text: 'text-red',
    emoji: '🔴', glow: '#ff1744',
    title: 'Tumor Detected', label: 'Tumor Detected',
    exp: '🔬', expTitle: 'Tumor Detected',
    expText: 'The AI model has detected signs of a brain tumor in this MRI scan. This result is based on a trained deep learning model. Please consult a qualified neurologist or oncologist immediately for a professional diagnosis and treatment plan.',
  },
  notumor: {
    color: '#00e676', fill: 'fill-green', text: 'text-green',
    emoji: '✅', glow: '#00e676',
    title: 'No Tumor Detected', label: 'No Tumor Detected',
    exp: '💚', expTitle: 'Result: Clear',
    expText: 'The AI model did not detect signs of a brain tumor in this MRI scan. This is an AI-based screening tool and should not replace a professional medical diagnosis. If you are experiencing neurological symptoms, please consult a qualified physician.',
  },
};

// ── State ─────────────────────────────────────────────────────────────────
let selectedFile = null;
let donutChart   = null;

// ── DOM refs ──────────────────────────────────────────────────────────────
const dropZone      = document.getElementById('dropZone');
const fileInput     = document.getElementById('fileInput');
const dropContent   = document.getElementById('dropContent');
const previewContent= document.getElementById('previewContent');
const previewImg    = document.getElementById('previewImg');
const fileNameEl    = document.getElementById('fileName');
const fileSizeEl    = document.getElementById('fileSize');
const analyzeBtn    = document.getElementById('analyzeBtn');
const btnSpinner    = document.getElementById('btnSpinner');
const btnLabel      = document.getElementById('btnLabel');
const errorCard     = document.getElementById('errorCard');
const errorMsg      = document.getElementById('errorMsg');
const resultSection = document.getElementById('result');

// ── Drag & Drop ───────────────────────────────────────────────────────────

dropZone.addEventListener('dragover', (e) => {
  e.preventDefault();
  dropZone.classList.add('drag-over');
});

dropZone.addEventListener('dragleave', () => {
  dropZone.classList.remove('drag-over');
});

dropZone.addEventListener('drop', (e) => {
  e.preventDefault();
  dropZone.classList.remove('drag-over');
  const file = e.dataTransfer.files[0];
  if (file) loadFile(file);
});

dropZone.addEventListener('click', (e) => {
  // Only trigger if clicking the drop zone itself (not child buttons)
  if (e.target === dropZone || e.target.closest('.drop-content')) {
    fileInput.click();
  }
});

fileInput.addEventListener('change', (e) => {
  if (e.target.files[0]) loadFile(e.target.files[0]);
});

/**
 * Load a file: validate, preview, update UI.
 * @param {File} file
 */
function loadFile(file) {
  // Validate type
  const allowed = ['image/jpeg','image/png','image/bmp','image/tiff','image/webp','image/x-tiff'];
  if (!allowed.includes(file.type) && !file.name.match(/\.(jpg|jpeg|png|bmp|tiff?|webp)$/i)) {
    showError('Invalid file type. Please upload a JPEG, PNG, BMP, TIFF, or WebP image.');
    return;
  }

  selectedFile = file;
  hideError();
  hideResult();

  // Show preview
  const reader = new FileReader();
  reader.onload = (ev) => {
    previewImg.src = ev.target.result;
    fileNameEl.textContent = file.name;
    fileSizeEl.textContent = formatBytes(file.size);
    dropContent.style.display    = 'none';
    previewContent.style.display = 'flex';
  };
  reader.readAsDataURL(file);
}

/** Remove selected file and reset upload UI */
function clearFile() {
  selectedFile = null;
  fileInput.value = '';
  previewImg.src = '';
  dropContent.style.display    = 'flex';
  previewContent.style.display = 'none';
  hideError();
  hideResult();
}

/** Reset to initial state (called by "New Scan" button) */
function newScan() {
  clearFile();
  document.getElementById('upload').scrollIntoView({ behavior: 'smooth' });
}

// ── API Call ──────────────────────────────────────────────────────────────

/**
 * Send the selected image to the API and render results.
 */
async function analyze() {
  if (!selectedFile) {
    showError('Please select an MRI image before analyzing.');
    return;
  }

  setLoading(true);
  hideError();
  hideResult();

  try {
    const formData = new FormData();
    formData.append('file', selectedFile);

    const response = await fetch(API_URL, {
      method: 'POST',
      body: formData,
    });

    if (!response.ok) {
      const err = await response.json().catch(() => ({}));
      throw new Error(err.detail || `Server error (HTTP ${response.status})`);
    }

    const data = await response.json();
    renderResult(data);

  } catch (err) {
    if (err.message.includes('fetch') || err.message.includes('Failed')) {
      showError('Cannot reach the API server. Make sure it is running on http://localhost:8000');
    } else {
      showError(err.message);
    }
  } finally {
    setLoading(false);
  }
}

// ── Result Rendering ──────────────────────────────────────────────────────

/**
 * Render the full result section from API response.
 * Supports both:
 *   - Simple: { prediction: "Tumor"|"No Tumor", confidence: 0.95 }
 *   - Multi-class: { prediction: "glioma", confidence: 0.95, probabilities: {...} }
 * @param {Object} data
 */
function renderResult(data) {
  const rawPred = (data.prediction || '').toLowerCase().replace(/\s+/g, '');
  const conf    = parseFloat(data.confidence) || 0;
  const probs   = data.probabilities || null;

  // Resolve metadata
  let meta;
  if (CLASS_META[rawPred]) {
    meta = CLASS_META[rawPred];
  } else if (rawPred.includes('notumor') || rawPred === 'notumor' || rawPred === 'no tumor') {
    meta = SIMPLE_META.notumor;
  } else {
    meta = SIMPLE_META.tumor;
  }

  // ── Verdict card ──
  document.getElementById('verdictGlow').style.background = meta.glow;
  document.getElementById('verdictEmoji').textContent     = meta.emoji;
  document.getElementById('verdictLabel').textContent     = 'Prediction';
  document.getElementById('verdictName').textContent      = meta.title;
  document.getElementById('verdictName').className        = 'verdict-name ' + meta.text;
  document.getElementById('verdictConfText').textContent  = `Confidence: ${(conf * 100).toFixed(1)}%`;

  // ── Donut chart ──
  renderDonut(conf, meta.color);

  // ── Probability bars ──
  const barsWrap = document.getElementById('barsWrap');
  barsWrap.innerHTML = '';

  if (probs && typeof probs === 'object') {
    // Multi-class bars
    const order = ['glioma', 'meningioma', 'notumor', 'pituitary'];
    const colors = {
      glioma: '#ff1744', meningioma: '#ff9100',
      notumor: '#00e676', pituitary: '#d500f9',
    };
    order.forEach((cls) => {
      const pct = ((probs[cls] || 0) * 100).toFixed(1);
      barsWrap.innerHTML += buildBar(cls, pct, colors[cls]);
    });
  } else {
    // Simple two-bar display
    const confPct    = (conf * 100).toFixed(1);
    const otherPct   = (100 - conf * 100).toFixed(1);
    const otherLabel = meta === SIMPLE_META.notumor ? 'tumor' : 'no tumor';
    barsWrap.innerHTML  = buildBar(meta.label.toLowerCase(), confPct, meta.color);
    barsWrap.innerHTML += buildBar(otherLabel, otherPct, '#546e7a');
  }

  // Trigger bar animations after DOM paint
  requestAnimationFrame(() => {
    document.querySelectorAll('.bar-fill').forEach((el) => {
      el.style.width = el.dataset.width + '%';
    });
  });

  // ── Explanation ──
  document.getElementById('expIcon').textContent  = meta.exp;
  document.getElementById('expTitle').textContent = meta.expTitle;
  document.getElementById('expText').textContent  = meta.expText;
  document.getElementById('explanationCard').style.borderLeftColor = meta.color;

  // ── Show section ──
  resultSection.style.display = 'block';
  resultSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

/**
 * Build an animated probability bar row HTML string.
 * @param {string} label
 * @param {number|string} pct
 * @param {string} color  hex color
 * @returns {string} HTML
 */
function buildBar(label, pct, color) {
  return `
    <div class="bar-row">
      <div class="bar-label">${label}</div>
      <div class="bar-track">
        <div class="bar-fill" data-width="${pct}"
             style="background:${color}; width:0%"></div>
      </div>
      <div class="bar-pct">${pct}%</div>
    </div>`;
}

/**
 * Render or update the donut (doughnut) chart.
 * @param {number} conf  0–1
 * @param {string} color hex
 */
function renderDonut(conf, color) {
  const pct = Math.round(conf * 100);
  document.getElementById('donutPct').textContent = pct + '%';

  const ctx = document.getElementById('donutChart').getContext('2d');

  if (donutChart) donutChart.destroy();

  donutChart = new Chart(ctx, {
    type: 'doughnut',
    data: {
      datasets: [{
        data: [pct, 100 - pct],
        backgroundColor: [color, 'rgba(255,255,255,0.05)'],
        borderWidth: 0,
        hoverOffset: 0,
      }],
    },
    options: {
      cutout: '78%',
      animation: { animateRotate: true, duration: 900 },
      plugins: { legend: { display: false }, tooltip: { enabled: false } },
      responsive: false,
    },
  });
}

// ── UI Helpers ────────────────────────────────────────────────────────────

/** Toggle loading state on the analyze button */
function setLoading(isLoading) {
  analyzeBtn.disabled          = isLoading;
  btnSpinner.style.display     = isLoading ? 'block' : 'none';
  btnLabel.textContent         = isLoading ? 'Analyzing…' : '🔍 Analyze MRI';
}

/** Show an error message */
function showError(msg) {
  errorMsg.textContent      = msg;
  errorCard.style.display   = 'flex';
}

/** Hide the error card */
function hideError() {
  errorCard.style.display = 'none';
}

/** Hide the result section */
function hideResult() {
  resultSection.style.display = 'none';
}

/** Format bytes to human-readable string */
function formatBytes(bytes) {
  if (bytes < 1024)       return bytes + ' B';
  if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
  return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
}

// ── Navbar scroll effect ──────────────────────────────────────────────────
window.addEventListener('scroll', () => {
  const nav = document.querySelector('.navbar');
  nav.style.background = window.scrollY > 40
    ? 'rgba(8,12,20,0.97)'
    : 'rgba(8,12,20,0.85)';
});

// ── Intersection observer: animate about cards on scroll ─────────────────
const observer = new IntersectionObserver((entries) => {
  entries.forEach((entry) => {
    if (entry.isIntersecting) {
      entry.target.style.animation = 'fade-in-up .6s ease both';
      observer.unobserve(entry.target);
    }
  });
}, { threshold: 0.15 });

document.querySelectorAll('.about-card').forEach((card) => observer.observe(card));
