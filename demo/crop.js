const clamp = (value, min, max) => Math.min(max, Math.max(min, value));

function move(area, dx, dy) {
  return {
    ...area,
    x: clamp(area.x + dx, 0, 1 - area.width),
    y: clamp(area.y + dy, 0, 1 - area.height),
  };
}

export function createCropSelector(stage, box, onChange) {
  let area = null;
  let drag = null;

  function draw(region) {
    box.hidden = !region;
    if (!region) return;
    box.style.left = region.x * 100 + "%";
    box.style.top = region.y * 100 + "%";
    box.style.width = region.width * 100 + "%";
    box.style.height = region.height * 100 + "%";
  }

  function update(region) {
    area = region;
    draw(area);
    onChange(area);
  }

  function point(event) {
    const bounds = stage.getBoundingClientRect();
    return {
      x: clamp((event.clientX - bounds.left) / bounds.width, 0, 1),
      y: clamp((event.clientY - bounds.top) / bounds.height, 0, 1),
    };
  }

  function draggedArea(event) {
    const end = point(event);
    const dx = end.x - drag.start.x;
    const dy = end.y - drag.start.y;
    if (drag.original) return move(drag.original, dx, dy);
    return {
      x: Math.min(drag.start.x, end.x),
      y: Math.min(drag.start.y, end.y),
      width: Math.abs(dx),
      height: Math.abs(dy),
    };
  }

  function isDisabled() {
    return stage.getAttribute("aria-disabled") === "true";
  }

  stage.addEventListener("pointerdown", (event) => {
    if (event.button !== 0 || drag || isDisabled()) return;
    stage.focus({ preventScroll: true });
    stage.setPointerCapture(event.pointerId);
    drag = {
      id: event.pointerId,
      start: point(event),
      original: event.target === box ? area : null,
    };
  });

  stage.addEventListener("pointermove", (event) => {
    if (event.pointerId === drag?.id) draw(draggedArea(event));
  });

  stage.addEventListener("pointerup", (event) => {
    if (event.pointerId !== drag?.id) return;
    const region = draggedArea(event);
    const bounds = stage.getBoundingClientRect();
    const end = point(event);
    const distance = Math.hypot(
      (end.x - drag.start.x) * bounds.width,
      (end.y - drag.start.y) * bounds.height,
    );
    drag = null;
    if (distance >= 4 && region.width * bounds.width >= 4 && region.height * bounds.height >= 4) {
      update(region);
    } else {
      draw(area);
    }
  });

  for (const type of ["pointercancel", "lostpointercapture"]) {
    stage.addEventListener(type, (event) => {
      if (event.pointerId !== drag?.id) return;
      drag = null;
      draw(area);
    });
  }

  stage.addEventListener("keydown", (event) => {
    if (isDisabled() || drag) return;
    const step = 0.03;
    const offsets = {
      ArrowLeft: [-step, 0], ArrowRight: [step, 0],
      ArrowUp: [0, -step], ArrowDown: [0, step],
    };
    if (!Object.hasOwn(offsets, event.key)) return;
    event.preventDefault();
    const [dx, dy] = offsets[event.key];
    const region = area ?? { x: 0.25, y: 0.25, width: 0.5, height: 0.5 };
    update(event.shiftKey ? {
      ...region,
      width: clamp(region.width + dx, Math.min(step, 1 - region.x), 1 - region.x),
      height: clamp(region.height + dy, Math.min(step, 1 - region.y), 1 - region.y),
    } : move(region, dx, dy));
  });

  return {
    clear() {
      if (drag && stage.hasPointerCapture(drag.id)) stage.releasePointerCapture(drag.id);
      drag = null;
      area = null;
      draw(null);
    },
  };
}

export function cropBounds(area, width, height) {
  const x = Math.min(width - 1, Math.round(area.x * width));
  const y = Math.min(height - 1, Math.round(area.y * height));
  const right = clamp(Math.round((area.x + area.width) * width), x + 1, width);
  const bottom = clamp(Math.round((area.y + area.height) * height), y + 1, height);
  return { x, y, width: right - x, height: bottom - y };
}
