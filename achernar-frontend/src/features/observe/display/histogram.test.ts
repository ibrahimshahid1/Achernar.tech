import { expect, it } from "vitest";
import { histogram } from "./histogram";

it("keeps both clipped bins and computes linked luma from 8-bit RGB", () => {
  const { bins, count } = histogram(new Uint8ClampedArray([255, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255, 255]));
  expect(count).toBe(3);
  expect(bins.R[255]).toBe(2);
  expect(bins.G[0]).toBe(2);
  expect(bins.Luma.length).toBe(256);
  expect([bins.Luma[0], bins.Luma[54], bins.Luma[255]]).toEqual([1, 1, 1]);
});
