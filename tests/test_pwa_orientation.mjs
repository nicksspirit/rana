import assert from "node:assert/strict";
import test from "node:test";
import { detectReceiptRotation } from "../rana/static/orientation.js";

function receiptImage(turns, printed = true) {
  const width = 160, height = 320;
  const w = turns % 2 ? height : width;
  const h = turns % 2 ? width : height;
  const data = new Uint8ClampedArray(w * h * 4).fill(255);
  if (printed) {
    for (let baseline = 30; baseline < 300; baseline += 23) {
      for (let x0 = 14; x0 < 142; x0 += 8) {
        // Block glyphs of varying heights, all sharing a baseline.
        const glyphHeight = x0 % 3 === 0 ? 11 : 7;
        for (let y = baseline - glyphHeight + 1; y <= baseline; y++) {
          for (let x = x0; x < x0 + 5; x++) {
            const [rx, ry] = [[x, y], [height - 1 - y, x], [width - 1 - x, height - 1 - y], [y, width - 1 - x]][turns];
            const offset = (ry * w + rx) * 4;
            data.fill(0, offset, offset + 3);
          }
        }
      }
    }
  }
  return { width: w, height: h, data };
}

for (const [input, correction] of [[0, 0], [1, 3], [2, 2], [3, 1]]) {
  test(`receipt rotated ${input * 90}° gets a ${correction * 90}° clockwise correction`, () => {
    // Arrange
    const image = receiptImage(input);

    // Act
    const turns = detectReceiptRotation(image);

    // Assert
    assert.equal(turns, correction);
  });
}

test("an image without text stays as-is", () => {
  // Arrange
  const image = receiptImage(1, false);

  // Act
  const turns = detectReceiptRotation(image);

  // Assert
  assert.equal(turns, 0);
});
