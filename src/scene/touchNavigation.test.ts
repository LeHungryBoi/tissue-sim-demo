import test from 'node:test';
import assert from 'node:assert/strict';
import { TouchNavigationTracker } from './touchNavigation';

test('1-finger drag orbits camera and short tap fires tap callback without triggering orbit', () => {
  const tracker = new TouchNavigationTracker();

  tracker.pointerDown(1, 200, 300);
  const smallMove = tracker.pointerMove(1, 203, 302);
  assert.equal(smallMove.orbitDeltaX, 3);
  assert.equal(smallMove.orbitDeltaY, 2);
  assert.equal(tracker.isNavigating(), false);

  const tapUp = tracker.pointerUp(1, 203, 302);
  assert.deepEqual(tapUp.tap, { x: 203, y: 302 });

  // Long drag orbits and does NOT fire tap
  tracker.pointerDown(2, 100, 100);
  const dragMove = tracker.pointerMove(2, 145, 130);
  assert.equal(dragMove.orbitDeltaX, 45);
  assert.equal(dragMove.orbitDeltaY, 30);
  assert.equal(dragMove.panDeltaX, 0);
  assert.equal(dragMove.pinchZoomDeltaPx, 0);
  assert.equal(tracker.isNavigating(), true);

  const dragUp = tracker.pointerUp(2, 145, 130);
  assert.equal(dragUp.tap, undefined);
});

test('2-finger pan suppresses pinch zoom inside dead zone and zooms smoothly once past dead zone', () => {
  const tracker = new TouchNavigationTracker({ minPinchDeadZonePx: 18, relativePinchDeadZone: 0.08 });

  // Initial finger span = 150px (dead zone = max(18, 150*0.08) = 18px)
  tracker.pointerDown(10, 100, 200);
  tracker.pointerDown(11, 250, 200);

  // Pan (+30, +25) in realistic increments with +10px total span drift (within 18px dead zone)
  const steps: Array<[number, number, number, number]> = [
    [110, 208, 263, 208],
    [120, 216, 276, 216],
    [130, 225, 290, 225],
  ];
  let totalPanX = 0;
  let totalPanY = 0;
  for (const [x0, y0, x1, y1] of steps) {
    const u0 = tracker.pointerMove(10, x0, y0);
    const u1 = tracker.pointerMove(11, x1, y1);
    totalPanX += u0.panDeltaX + u1.panDeltaX;
    totalPanY += u0.panDeltaY + u1.panDeltaY;
    assert.equal(u0.pinchActive, false);
    assert.equal(u1.pinchActive, false);
    assert.equal(u0.pinchZoomDeltaPx, 0);
    assert.equal(u1.pinchZoomDeltaPx, 0);
  }
  assert.ok(Math.abs(totalPanX - 35) < 1e-6);
  assert.ok(Math.abs(totalPanY - 25) < 1e-6);

  // Spread fingers another +14px -> total spread from anchor = +24px > 18px dead zone
  const pinchSpread = tracker.pointerMove(11, 304, 225);
  assert.equal(pinchSpread.pinchActive, true);
  // Excess beyond 18px threshold is +6px (smooth entry, no 24px jump)
  assert.ok(
    Math.abs(pinchSpread.pinchZoomDeltaPx - 6) < 1e-6,
    `Expected smooth excess zoom delta ~6px past 18px dead zone, got ${pinchSpread.pinchZoomDeltaPx}`,
  );

  // Pinch fingers inward by -12px (zoom out)
  const pinchSqueeze = tracker.pointerMove(11, 292, 225);
  assert.equal(pinchSqueeze.pinchActive, true);
  assert.ok(Math.abs(pinchSqueeze.pinchZoomDeltaPx - -12) < 1e-6);
});

test('lifting one finger from a 2-finger gesture suppresses 1-finger orbit until all touches lift', () => {
  const tracker = new TouchNavigationTracker();

  tracker.pointerDown(1, 100, 200);
  tracker.pointerDown(2, 220, 200);
  tracker.pointerMove(1, 120, 220);

  // Release finger 2 while finger 1 stays down and moves
  tracker.pointerUp(2, 220, 200);
  assert.equal(tracker.activeTouchCount, 1);

  const guardedMove = tracker.pointerMove(1, 160, 250);
  assert.equal(guardedMove.orbitDeltaX, 0);
  assert.equal(guardedMove.orbitDeltaY, 0);

  // Release finger 1 -> now clean state, next single touch can orbit again
  const finalUp = tracker.pointerUp(1, 160, 250);
  assert.equal(finalUp.tap, undefined);
  assert.equal(tracker.activeTouchCount, 0);

  tracker.pointerDown(3, 100, 100);
  const freshOrbit = tracker.pointerMove(3, 115, 110);
  assert.equal(freshOrbit.orbitDeltaX, 15);
  assert.equal(freshOrbit.orbitDeltaY, 10);
});
