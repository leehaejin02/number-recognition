const canvas  = document.getElementById("canvas");
const ctx     = canvas.getContext("2d");
const SIZE    = canvas.width;   // 280

// ── Drawing state ──────────────────────────────────────────────────────────────

let drawing = false;
const BRUSH = 14;   // radius in px

ctx.fillStyle = "#000";
ctx.fillRect(0, 0, SIZE, SIZE);

function getPos(e) {
  const r = canvas.getBoundingClientRect();
  if (e.touches) {
    return { x: e.touches[0].clientX - r.left, y: e.touches[0].clientY - r.top };
  }
  return { x: e.clientX - r.left, y: e.clientY - r.top };
}

function paint(e) {
  const { x, y } = getPos(e);
  ctx.beginPath();
  ctx.arc(x, y, BRUSH, 0, Math.PI * 2);
  ctx.fillStyle = "#fff";
  ctx.fill();
}

canvas.addEventListener("mousedown",  e => { drawing = true;  paint(e); });
canvas.addEventListener("mousemove",  e => { if (drawing) paint(e); });
canvas.addEventListener("mouseup",    e => { if (drawing) { drawing = false; predict(); } });
canvas.addEventListener("mouseleave", e => { if (drawing) { drawing = false; predict(); } });

canvas.addEventListener("touchstart",  e => { e.preventDefault(); drawing = true;  paint(e); }, { passive: false });
canvas.addEventListener("touchmove",   e => { e.preventDefault(); if (drawing) paint(e); },     { passive: false });
canvas.addEventListener("touchend",    e => { drawing = false; predict(); });

// ── Buttons ────────────────────────────────────────────────────────────────────

document.getElementById("btn-clear").addEventListener("click", () => {
  ctx.fillStyle = "#000";
  ctx.fillRect(0, 0, SIZE, SIZE);
  document.getElementById("predicted-digit").textContent = "?";
  document.getElementById("confidence-text").textContent = "";
  document.getElementById("status").textContent = "캔버스를 지웠습니다. 숫자를 그려보세요!";
  resetBars();
});

document.getElementById("btn-predict").addEventListener("click", predict);

// ── Predict ────────────────────────────────────────────────────────────────────

async function predict() {
  const b64 = canvas.toDataURL("image/png");

  try {
    const res  = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image: b64 }),
    });
    const data = await res.json();

    document.getElementById("predicted-digit").textContent = data.digit;
    document.getElementById("confidence-text").textContent =
      `신뢰도 ${(data.confidence * 100).toFixed(1)}%`;
    document.getElementById("status").textContent =
      `예측: ${data.digit}  (신뢰도 ${(data.confidence * 100).toFixed(1)}%)`;

    updateBars(data.probabilities, data.digit);
  } catch (err) {
    document.getElementById("status").textContent = "예측 중 오류가 발생했습니다.";
  }
}

// ── Probability bars ───────────────────────────────────────────────────────────

function resetBars() {
  document.querySelectorAll(".bar-fill").forEach(b => {
    b.style.width = "0%";
    b.classList.remove("winner");
  });
  document.querySelectorAll(".pct-lbl").forEach(l => l.textContent = "0%");
}

function updateBars(probs, winner) {
  probs.forEach((p, i) => {
    const pct = (p * 100).toFixed(1);
    const fill = document.getElementById(`bar-fill-${i}`);
    const lbl  = document.getElementById(`bar-pct-${i}`);
    fill.style.width = pct + "%";
    fill.classList.toggle("winner", i === winner);
    lbl.textContent  = pct + "%";
  });
}
