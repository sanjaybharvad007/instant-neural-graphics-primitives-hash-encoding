import assert from "node:assert/strict";
import { test } from "node:test";
import { caption, formatSeconds, leader, picturePath, secondsToSlider, sliderToSeconds, snapshotAt, timeRange, truthPath, validate } from "../src/logic.js";
import type { ViewerData } from "../src/types.js";

function data(): ViewerData {
  return {
    photo: "china",
    methods: {
      frequency: [{ step: 25, seconds: 0.5, psnr: 14 }, { step: 1000, seconds: 16, psnr: 19 }],
      hash: [{ step: 25, seconds: 2, psnr: 18 }, { step: 100, seconds: 8, psnr: 24 }, { step: 1000, seconds: 64, psnr: 31 }],
    },
    nerf: { hash: [{ step: 25, seconds: 5, psnr: 15 }, { step: 400, seconds: 90, psnr: 36 }] },
  };
}

test("snapshotAt returns the latest snapshot not after the given time", () => {
  const hash = data().methods.hash;
  assert.equal(snapshotAt(hash, 1.9), null);
  assert.equal(snapshotAt(hash, 2)?.step, 25);
  assert.equal(snapshotAt(hash, 7.99)?.step, 25);
  assert.equal(snapshotAt(hash, 8)?.step, 100);
  assert.equal(snapshotAt(hash, 1e9)?.step, 1000);
  assert.equal(snapshotAt([], 5), null);
});

test("timeRange spans the first and last snapshots of all methods", () => {
  assert.deepEqual(timeRange(data().methods), [0.5, 64]);
  assert.deepEqual(timeRange(data().nerf), [5, 90]);
  assert.throws(() => timeRange({}), /no snapshots/);
  assert.throws(() => timeRange({ a: [] }), /no snapshots/);
});

test("the slider is logarithmic in time and the mapping inverts", () => {
  const range: [number, number] = [0.5, 64];
  assert.equal(sliderToSeconds(0, range), 0.5);
  assert.ok(Math.abs(sliderToSeconds(1, range) - 64) < 1e-9);
  assert.ok(Math.abs(sliderToSeconds(0.5, range) - Math.sqrt(0.5 * 64)) < 1e-9);
  assert.equal(sliderToSeconds(-3, range), 0.5);
  for (const p of [0, 0.2, 0.77, 1]) assert.ok(Math.abs(secondsToSlider(sliderToSeconds(p, range), range) - p) < 1e-9);
  assert.equal(secondsToSlider(0.01, range), 0);
  assert.equal(secondsToSlider(1e6, range), 1);
});

test("leader is the method with the best picture so far", () => {
  const m = data().methods;
  assert.equal(leader(m, 0.1), null);
  assert.equal(leader(m, 1), "frequency");
  assert.equal(leader(m, 2), "hash");
  assert.equal(leader(m, 100), "hash");
});

test("paths and captions", () => {
  assert.equal(picturePath("china", "hash", 100), "pictures/china/hash_100.jpg");
  assert.equal(picturePath("nerf", "frequency", 25), "pictures/nerf/frequency_25.png");
  assert.equal(truthPath("china"), "pictures/china/truth.jpg");
  assert.equal(truthPath("nerf"), "pictures/nerf/truth.png");
  assert.equal(caption("hash", { step: 100, seconds: 8, psnr: 24.04 }), "Hash encoding: 24.0 dB (step 100)");
  assert.equal(caption("frequency_big", null), "Frequency encoding, large MLP: no snapshot yet");
  assert.equal(caption("wavelet", null), "wavelet: no snapshot yet");
  assert.equal(formatSeconds(0.52), "0.5 s");
  assert.equal(formatSeconds(63.6), "64 s");
});

test("validate accepts good data and names each problem", () => {
  assert.deepEqual(validate(data()), []);
  const bad = data();
  bad.photo = "";
  bad.methods.hash[1].seconds = 1;
  bad.methods.frequency = [];
  bad.nerf = {};
  bad.methods.identity = [{ step: 5, seconds: 0, psnr: 12 }];
  const problems = validate(bad).join("\n");
  for (const expected of ["no photo name", "methods/hash: snapshots out of order at 1", "methods/frequency: no snapshots", "nerf: no methods", "methods/identity: a snapshot has a bad time"]) {
    assert.ok(problems.includes(expected), `missing: ${expected}\n${problems}`);
  }
});
