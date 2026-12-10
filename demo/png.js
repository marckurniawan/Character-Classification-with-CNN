import { Buffer } from "buffer";
import { PNG } from "pngjs/browser.js";

const PNG_SIGNATURE = "89504e470d0a1a0a";

// pngjs clears transparent pixels for grayscale and RGB tRNS chunks.
// TensorFlow discards alpha and keeps the original color samples.
function ignoreTransparency(png) {
  if (png[25] === 3) return png;

  for (let offset = 8; offset + 12 <= png.length;) {
    const end = offset + png.readUInt32BE(offset) + 12;
    if (end > png.length) break;
    const type = png.toString("ascii", offset + 4, offset + 8);
    if (type === "tRNS") {
      return Buffer.concat([png.subarray(0, offset), png.subarray(end)]);
    }
    if (type === "IDAT") break;
    offset = end;
  }
  return png;
}

export function hasPngSignature(bytes) {
  return Buffer.from(bytes).toString("hex", 0, 8) === PNG_SIGNATURE;
}

export function decodeGrayscale(bytes) {
  const png = Buffer.from(bytes);
  if (png.length < 33 || !hasPngSignature(bytes)) {
    throw new Error("Invalid PNG signature.");
  }

  const { data, depth, width, height, colorType } = PNG.sync.read(
    ignoreTransparency(png),
    { skipRescale: true },
  );
  const pixels = new Float32Array(width * height);
  // libpng uses 15-bit fixed point for the BT.601 coefficients.
  const red = Math.floor(0.299 * 32768);
  const green = Math.floor(0.587 * 32768);
  const blue = 32768 - red - green;
  const rounding = depth === 16 ? 16384 : 0;
  const shift = depth === 16 ? 8 : 0;
  const max = depth < 8 && colorType !== 3 ? (1 << depth) - 1 : 255;

  for (let i = 0; i < pixels.length; i++) {
    const offset = i * 4;
    const gray = (red * data[offset] + green * data[offset + 1]
      + blue * data[offset + 2] + rounding) >> 15;
    pixels[i] = (gray >> shift) / max;
  }

  return { pixels, width, height };
}
