/**
 * Emotion Detector — Frontend
 */

const API_BASE = window.ENV_API_BASE || 'http://localhost:5000';

// Emotion → emoji + color
const EMOTION_MAP = {
  distress:  { emoji: '💔', color: '#f87171' },
  happy:     { emoji: '😊', color: '#facc15' },
  joy:       { emoji: '😄', color: '#fbbf24' },
  sad:       { emoji: '😢', color: '#60a5fa' },
  angry:     { emoji: '😠', color: '#f87171' },
  fear:      { emoji: '😨', color: '#a78bfa' },
  surprise:  { emoji: '😲', color: '#34d399' },
  disgust:   { emoji: '🤢', color: '#4ade80' },
  neutral:   { emoji: '😐', color: '#94a3b8' },
  love:      { emoji: '🥰', color: '#fb7185' },
  excitement:{ emoji: '🤩', color: '#f59e0b' },
  anxiety:   { emoji: '😰', color: '#818cf8' },
  boredom:   { emoji: '😑', color: '#64748b' },
  unknown:   { emoji: '🤔', color: '#94a3b8' },
};

// ── Particles ────────────────────────────────────────────────────────────────
(function spawnParticles() {
  const container = document.getElementById('particles');
  for (let i = 0; i < 35; i++) {
    const p = document.createElement('div');
    p.className = 'particle';
    p.style.cssText = `
      left: ${Math.random() * 100}%;
      width: ${1 + Math.random() * 3}px;
      height: ${1 + Math.random() * 3}px;
      animation-duration: ${6 + Math.random() * 14}s;
      animation-delay: ${-Math.random() * 14}s;
      opacity: ${0.2 + Math.random() * 0.5};
    `;
    container.appendChild(p);
  }
})();

// ── State ────────────────────────────────────────────────────────────────────
let stream = null;

// ── Tab switching ─────────────────────────────────────────────────────────────
function switchTab(tab) {
  const facePanel = document.getElementById('face-panel');
  const textPanel = document.getElementById('text-panel');
  const tabBar    = document.querySelector('.tab-bar');

  if (tab === 'face') {
    facePanel.classList.add('active');
    facePanel.hidden = false;
    textPanel.classList.remove('active');
    textPanel.hidden = true;
    document.getElementById('tab-face').classList.add('active');
    document.getElementById('tab-text').classList.remove('active');
    tabBar.classList.remove('text-active');
  } else {
    textPanel.classList.add('active');
    textPanel.hidden = false;
    facePanel.classList.remove('active');
    facePanel.hidden = true;
    document.getElementById('tab-text').classList.add('active');
    document.getElementById('tab-face').classList.remove('active');
    tabBar.classList.add('text-active');
  }
}

// ── Camera ────────────────────────────────────────────────────────────────────
async function startCamera() {
  clearFaceResult();
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user' }, audio: false });
    const video = document.getElementById('video');
    video.srcObject = stream;
    document.getElementById('cam-idle').classList.add('hidden');
    document.getElementById('btn-start').disabled   = true;
    document.getElementById('btn-capture').disabled = false;
    document.getElementById('btn-stop').disabled    = false;
  } catch (err) {
    showError('face-error', `Camera access denied: ${err.message}`);
  }
}

function stopCamera() {
  if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
  const video = document.getElementById('video');
  video.srcObject = null;
  document.getElementById('cam-idle').classList.remove('hidden');
  document.getElementById('btn-start').disabled   = false;
  document.getElementById('btn-capture').disabled = true;
  document.getElementById('btn-stop').disabled    = true;
  clearFaceResult();
}

// ── Capture & Detect ──────────────────────────────────────────────────────────
async function captureAndDetect() {
  const video  = document.getElementById('video');
  const canvas = document.getElementById('canvas');
  canvas.width  = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext('2d').drawImage(video, 0, 0);

  // Show scan animation
  const scanOverlay = document.getElementById('scan-overlay');
  scanOverlay.classList.add('active');

  canvas.toBlob(async (blob) => {
    if (!blob) { showError('face-error', 'Failed to capture image.'); scanOverlay.classList.remove('active'); return; }

    clearFaceResult();
    showLoader('face-loader');

    const formData = new FormData();
    formData.append('image', blob, 'capture.jpg');

    try {
      const res  = await fetch(`${API_BASE}/detect-face`, { method: 'POST', body: formData });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Detection failed');
      showFaceResult(data);
    } catch (err) {
      showError('face-error', err.message);
    } finally {
      hideLoader('face-loader');
      scanOverlay.classList.remove('active');
    }
  }, 'image/jpeg', 0.92);
}

// ── Text Analysis ─────────────────────────────────────────────────────────────
async function analyzeText() {
  const text = document.getElementById('emotion-text').value.trim();
  if (!text) { showError('text-error', 'Please enter some text to analyze.'); return; }

  clearTextResult();
  showLoader('text-loader');

  try {
    const res  = await fetch(`${API_BASE}/detect-text`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Analysis failed');
    showTextResult(data);
  } catch (err) {
    showError('text-error', err.message);
  } finally {
    hideLoader('text-loader');
  }
}

// ── Result renderers ──────────────────────────────────────────────────────────
function showFaceResult({ emotion, confidence, all_emotions }) {
  const info = getEmotionInfo(emotion);

  document.getElementById('face-emoji').textContent = info.emoji;
  document.getElementById('face-label').textContent = capitalize(emotion);
  setConfBar('face', confidence);

  // All emotions mini bars
  if (all_emotions) {
    const container = document.getElementById('face-all-emotions');
    container.innerHTML = '';
    const sorted = Object.entries(all_emotions).sort((a, b) => b[1] - a[1]);
    sorted.forEach(([emo, score], i) => {
      const pct = Math.round(score * 100);
      const color = (getEmotionInfo(emo)).color;
      const bar = document.createElement('div');
      bar.className = 'emo-bar';
      bar.style.animationDelay = `${i * 0.05}s`;
      bar.innerHTML = `
        <div class="emo-bar-top">
          <span>${capitalize(emo)}</span>
          <span>${pct}%</span>
        </div>
        <div class="emo-bar-track">
          <div class="emo-bar-fill" style="width:0%; background:${color};" data-target="${pct}"></div>
        </div>`;
      container.appendChild(bar);
    });
    // Animate fills
    requestAnimationFrame(() => {
      container.querySelectorAll('.emo-bar-fill').forEach(el => {
        el.style.width = el.dataset.target + '%';
      });
    });
  }

  document.getElementById('face-result').hidden = false;
  hideError('face-error');
}

function showTextResult({ emotion, confidence, polarity, subjectivity, crisis }) {
  // Crisis / distress — show a special support card
  if (crisis) {
    showCrisisCard();
    return;
  }

  const info = getEmotionInfo(emotion);

  document.getElementById('text-emoji').textContent = info.emoji;
  document.getElementById('text-label').textContent = capitalize(emotion);
  setConfBar('text', confidence);

  // Sentiment chips
  const row = document.getElementById('sentiment-row');
  row.innerHTML = '';
  if (polarity != null) {
    row.innerHTML += sentimentChip('Polarity', polarity.toFixed(2), polarity >= 0 ? '#34d399' : '#f87171');
    row.innerHTML += sentimentChip('Subjectivity', subjectivity.toFixed(2), '#a78bfa');
    const mood = polarity > 0.1 ? 'Positive 😊' : polarity < -0.1 ? 'Negative 😞' : 'Neutral 😐';
    row.innerHTML += sentimentChip('Mood', mood, '#60a5fa');
  }

  document.getElementById('text-result').hidden = false;
  hideError('text-error');
}

function showCrisisCard() {
  // Remove any existing crisis card first
  const existing = document.getElementById('crisis-card');
  if (existing) existing.remove();

  const card = document.createElement('div');
  card.id = 'crisis-card';
  card.innerHTML = `
    <div class="crisis-icon">💙</div>
    <div class="crisis-body">
      <div class="crisis-title">We noticed something important</div>
      <p class="crisis-msg">
        It sounds like you may be going through a really difficult time.
        You are not alone — please reach out to someone who can help right now.
      </p>
      <div class="crisis-links">
        <a href="https://www.befrienders.org" target="_blank" rel="noopener" class="crisis-btn">
          🌍 Befrienders Worldwide
        </a>
        <a href="tel:988" class="crisis-btn crisis-btn-call">
          📞 Call / Text 988 (US)
        </a>
      </div>
      <p class="crisis-note">
        International helplines: <a href="https://findahelpline.com" target="_blank" rel="noopener">findahelpline.com</a>
      </p>
    </div>`;

  // Insert after the analyze button
  const analyzeBtn = document.querySelector('.btn-analyze');
  analyzeBtn.insertAdjacentElement('afterend', card);
}

function sentimentChip(label, value, color) {
  return `<div class="sentiment-chip">
    <span>${label}:</span>
    <span class="chip-val" style="color:${color}">${value}</span>
  </div>`;
}

function setConfBar(prefix, confidence) {
  if (confidence == null) return;
  const pct = Math.round(confidence * 100);
  document.getElementById(`${prefix}-conf-pct`).textContent = `${pct}%`;
  requestAnimationFrame(() => {
    document.getElementById(`${prefix}-conf-fill`).style.width = `${pct}%`;
  });
}

// ── Helpers ───────────────────────────────────────────────────────────────────
function getEmotionInfo(emotion) {
  return EMOTION_MAP[(emotion || '').toLowerCase()] || EMOTION_MAP.unknown;
}

function capitalize(str) {
  return str ? str.charAt(0).toUpperCase() + str.slice(1) : '';
}

function showError(id, msg) {
  const el = document.getElementById(id);
  el.textContent = `⚠️  ${msg}`;
  el.hidden = false;
}

function hideError(id) { document.getElementById(id).hidden = true; }
function showLoader(id) { document.getElementById(id).hidden = false; }
function hideLoader(id) { document.getElementById(id).hidden = true; }

function clearFaceResult() {
  document.getElementById('face-result').hidden = true;
  document.getElementById('face-conf-fill').style.width = '0%';
  hideError('face-error');
}

function clearTextResult() {
  document.getElementById('text-result').hidden = true;
  document.getElementById('text-conf-fill').style.width = '0%';
  hideError('text-error');
  const crisis = document.getElementById('crisis-card');
  if (crisis) crisis.remove();
}

function setExample(text) {
  document.getElementById('emotion-text').value = text;
  document.getElementById('char-count').textContent = `${text.length} / 1000`;
}

// ── Char counter ──────────────────────────────────────────────────────────────
document.getElementById('emotion-text').addEventListener('input', function () {
  document.getElementById('char-count').textContent = `${this.value.length} / 1000`;
});

// ── Ctrl+Enter shortcut ───────────────────────────────────────────────────────
document.getElementById('emotion-text').addEventListener('keydown', function (e) {
  if (e.key === 'Enter' && e.ctrlKey) analyzeText();
});
