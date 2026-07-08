let args = {};
let points = [];
let zoom = 1;

const toolbarHeight = 42;
const viewport = document.getElementById("viewport");
const stage = document.getElementById("stage");
const photo = document.getElementById("photo");
const overlay = document.getElementById("overlay");
const ctx = overlay.getContext("2d");
const statusEl = document.getElementById("status");
const zoomLabel = document.getElementById("zoomLabel");

function setFrameHeight() {
  Streamlit.setFrameHeight((args.viewportHeight || 760) + toolbarHeight + 4);
}

function fitZoom() {
  const availableW = Math.max(1, viewport.clientWidth - 24);
  const availableH = Math.max(1, (args.viewportHeight || 760) - 24);
  zoom = Math.min(availableW / args.imageWidth, availableH / args.imageHeight, 1);
  if (!Number.isFinite(zoom) || zoom <= 0) zoom = 1;
  applyZoom();
}

function applyZoom() {
  const w = Math.max(1, Math.round(args.imageWidth * zoom));
  const h = Math.max(1, Math.round(args.imageHeight * zoom));
  stage.style.width = `${w}px`;
  stage.style.height = `${h}px`;
  photo.style.width = `${w}px`;
  photo.style.height = `${h}px`;
  overlay.style.width = `${w}px`;
  overlay.style.height = `${h}px`;
  overlay.width = w;
  overlay.height = h;
  zoomLabel.textContent = `${Math.round(zoom * 100)}%`;
  draw();
}

function draw() {
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  if (points.length > 1) {
    ctx.beginPath();
    ctx.moveTo(points[0].x * zoom, points[0].y * zoom);
    for (let i = 1; i < points.length; i += 1) {
      ctx.lineTo(points[i].x * zoom, points[i].y * zoom);
    }
    if (points.length === 4) ctx.closePath();
    ctx.strokeStyle = "#00ff00";
    ctx.lineWidth = 3;
    ctx.stroke();
  }
  points.forEach((point, index) => {
    const x = point.x * zoom;
    const y = point.y * zoom;
    ctx.beginPath();
    ctx.arc(x, y, 8, 0, Math.PI * 2);
    ctx.fillStyle = "#ff3030";
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = "#ffffff";
    ctx.stroke();
    ctx.font = "bold 16px sans-serif";
    ctx.lineWidth = 3;
    ctx.strokeText(String(index + 1), x + 11, y - 11);
    ctx.fillStyle = "#ffffff";
    ctx.fillText(String(index + 1), x + 11, y - 11);
  });
  const labels = ["top-left", "top-right", "bottom-right", "bottom-left"];
  statusEl.textContent = points.length < 4
    ? `${points.length}/4 selected. Next: ${labels[points.length]}`
    : `${points.length}/4 selected. Ready to apply.`;
}

function sendValue() {
  Streamlit.setComponentValue({
    points,
    complete: points.length === 4,
    count: points.length,
  });
}

overlay.addEventListener("click", (event) => {
  if (points.length >= 4) return;
  const rect = overlay.getBoundingClientRect();
  const x = (event.clientX - rect.left) / zoom;
  const y = (event.clientY - rect.top) / zoom;
  points.push({
    x: Math.max(0, Math.min(args.imageWidth - 1, x)),
    y: Math.max(0, Math.min(args.imageHeight - 1, y)),
  });
  draw();
  sendValue();
});

document.getElementById("fit").addEventListener("click", () => {
  fitZoom();
});

document.getElementById("zoomIn").addEventListener("click", () => {
  zoom = Math.min(4, zoom * 1.25);
  applyZoom();
});

document.getElementById("zoomOut").addEventListener("click", () => {
  zoom = Math.max(0.08, zoom / 1.25);
  applyZoom();
});

document.getElementById("undo").addEventListener("click", () => {
  points.pop();
  draw();
  sendValue();
});

document.getElementById("clear").addEventListener("click", () => {
  points = [];
  draw();
  sendValue();
});

function onRender(event) {
  const nextArgs = event.detail.args;
  const imageChanged = args.imageId !== nextArgs.imageId;
  args = nextArgs;
  viewport.style.height = `${args.viewportHeight || 760}px`;
  photo.src = args.imageData;
  photo.onload = () => {
    if (imageChanged) {
      points = Array.isArray(args.initialPoints) ? args.initialPoints : [];
      fitZoom();
    } else {
      applyZoom();
    }
    setFrameHeight();
    sendValue();
  };
}

Streamlit.events.addEventListener(Streamlit.RENDER_EVENT, onRender);
Streamlit.setComponentReady();
