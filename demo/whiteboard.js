function prepareDrawing(context, width, height) {
  const { data } = context.getImageData(0, 0, width, height);
  let left = width;
  let top = height;
  let right = -1;
  let bottom = -1;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      if (data[(y * width + x) * 4] >= 250) continue;
      left = Math.min(left, x);
      top = Math.min(top, y);
      right = Math.max(right, x);
      bottom = Math.max(bottom, y);
    }
  }
  if (right < 0) return [];

  const inkWidth = right - left + 1;
  const inkHeight = bottom - top + 1;
  // Match the 4:3 dataset canvas and leave white space around the glyph.
  // Two scales chosen on the validation split reduce sensitivity to glyph size.
  const canvasAspect = 4 / 3;
  const scales = [0.40, 0.44];
  return scales.map((scale) => {
    const frameHeight = Math.ceil(Math.max(inkWidth / canvasAspect, inkHeight) / scale);
    const frameWidth = Math.ceil(frameHeight * canvasAspect);
    const offsetX = Math.floor((frameWidth - inkWidth) / 2);
    const offsetY = Math.floor((frameHeight - inkHeight) / 2);
    const pixels = new Float32Array(frameWidth * frameHeight).fill(1);
    for (let y = 0; y < inkHeight; y++) {
      for (let x = 0; x < inkWidth; x++) {
        const source = ((top + y) * width + left + x) * 4;
        pixels[(offsetY + y) * frameWidth + offsetX + x] = data[source] / 255;
      }
    }
    return { pixels, width: frameWidth, height: frameHeight };
  });
}

export function createWhiteboard(canvas, onChange) {
  const context = canvas.getContext("2d", { alpha: false, willReadFrequently: true });
  const { width, height } = canvas;
  context.fillStyle = "#fff";
  context.fillRect(0, 0, width, height);
  context.strokeStyle = "#000";
  context.fillStyle = "#000";
  context.lineWidth = 9;
  context.lineCap = "round";
  context.lineJoin = "round";

  let pointer = null;
  let lastPoint;
  let hasInk = false;
  let disabled = false;

  function point(event) {
    const rect = canvas.getBoundingClientRect();
    return {
      x: (event.clientX - rect.left) * width / rect.width,
      y: (event.clientY - rect.top) * height / rect.height,
    };
  }

  canvas.addEventListener("pointerdown", (event) => {
    if (disabled || pointer !== null || event.button !== 0) return;
    pointer = event.pointerId;
    canvas.setPointerCapture(pointer);
    lastPoint = point(event);
    context.beginPath();
    context.arc(lastPoint.x, lastPoint.y, context.lineWidth / 2, 0, Math.PI * 2);
    context.fill();
    hasInk = true;
    onChange(hasInk);
  });

  canvas.addEventListener("pointermove", (event) => {
    if (event.pointerId !== pointer) return;
    const next = point(event);
    context.beginPath();
    context.moveTo(lastPoint.x, lastPoint.y);
    context.lineTo(next.x, next.y);
    context.stroke();
    lastPoint = next;
  });

  for (const type of ["pointerup", "pointercancel", "lostpointercapture"]) {
    canvas.addEventListener(type, (event) => {
      if (event.pointerId === pointer) pointer = null;
    });
  }

  return {
    setDisabled(value) {
      disabled = value;
      canvas.setAttribute("aria-disabled", String(value));
      if (value && pointer !== null) {
        if (canvas.hasPointerCapture(pointer)) canvas.releasePointerCapture(pointer);
        pointer = null;
      }
    },
    clear() {
      context.save();
      context.fillStyle = "#fff";
      context.fillRect(0, 0, width, height);
      context.restore();
      hasInk = false;
      onChange(hasInk);
    },
    read() {
      return hasInk ? prepareDrawing(context, width, height) : [];
    },
  };
}
