import test from 'node:test';
import assert from 'node:assert/strict';
import { FrameRateTracker } from './frameRateTracker';

test('FrameRateTracker initializes with null FPS before first sampling window completes', () => {
  const tracker = new FrameRateTracker({ windowMs: 500, idleTimeoutMs: 800 });
  assert.equal(tracker.getFps(100), null);
  tracker.recordFrame(100);
  assert.equal(tracker.getFps(150), null);
});

test('FrameRateTracker computes stable 60 FPS across 500ms window', () => {
  const tracker = new FrameRateTracker({ windowMs: 500, idleTimeoutMs: 800 });
  const start = 1000;
  tracker.recordFrame(start);

  // Simulate 30 frames at 16.67ms (60 FPS) over 500ms
  for (let i = 1; i <= 30; i++) {
    tracker.recordFrame(start + i * (500 / 30));
  }

  const fps = tracker.getFps(start + 500);
  assert.ok(fps !== null, 'FPS should be populated after window completes');
  assert.ok(fps >= 59 && fps <= 61, `FPS should be close to 60, got ${fps}`);
});

test('FrameRateTracker detects idle status when render stops and sets FPS to 0', () => {
  const tracker = new FrameRateTracker({ windowMs: 500, idleTimeoutMs: 800 });
  let time = 1000;
  tracker.recordFrame(time);

  // 15 frames over 500ms = 30 FPS
  for (let i = 1; i <= 15; i++) {
    time += 500 / 15;
    tracker.recordFrame(time);
  }
  assert.equal(tracker.getFps(time), 30);

  // Jump past idle timeout (800ms) with no frames rendered
  time += 900;
  assert.equal(tracker.checkIdle(time), true);
  assert.equal(tracker.getFps(time), 0);
});

test('FrameRateTracker throttles notification requests to prevent high-frequency updates', () => {
  const tracker = new FrameRateTracker({ windowMs: 200, idleTimeoutMs: 500 });
  let time = 1000;
  tracker.recordFrame(time);

  for (let i = 1; i <= 12; i++) {
    time += 200 / 12;
    tracker.recordFrame(time);
  }
  // Window completed, new FPS computed (60 FPS)
  assert.equal(tracker.shouldNotify(time, 400), true);
  tracker.markNotified(time);

  // Immediately checking again within minInterval should not notify
  assert.equal(tracker.shouldNotify(time + 100, 400), false);

  // After 400ms without FPS change, should not notify
  assert.equal(tracker.shouldNotify(time + 450, 400), false);

  // When FPS changes after next window, should notify
  for (let i = 1; i <= 6; i++) {
    time += 200 / 6;
    tracker.recordFrame(time);
  }
  assert.equal(tracker.shouldNotify(time + 500, 400), true);
});
