import { describe, expect, it } from 'vitest';
import { computeLapDelta, interpolateDelta, interpolateTelemetry } from './telemetry';

describe('telemetry helpers', () => {
  it('computes exact cumulative lap-time delta for constant-speed traces', () => {
    // 180 km/h = 50 m/s (20 s over 1000 m), 144 km/h = 40 m/s (25 s over 1000 m) => A is 5.0 s faster (-5.0 s).
    const fast = [
      { distance_m: 0, speed_kph: 180, throttle_pct: 100, brake: false },
      { distance_m: 1000, speed_kph: 180, throttle_pct: 100, brake: false },
    ];
    const slow = [
      { distance_m: 0, speed_kph: 144, throttle_pct: 80, brake: false },
      { distance_m: 1000, speed_kph: 144, throttle_pct: 80, brake: false },
    ];
    const delta = computeLapDelta(fast, slow, 20);
    expect(delta.length).toBe(21);
    expect(delta[0].delta_s).toBeCloseTo(0, 6);
    expect(delta[delta.length - 1].delta_s).toBeCloseTo(-5.0, 5);
  });

  it('interpolates intermediate speed and throttle cleanly', () => {
    const sample = interpolateTelemetry(
      [
        { distance_m: 100, speed_kph: 200, throttle_pct: 50, brake: false },
        { distance_m: 300, speed_kph: 300, throttle_pct: 100, brake: true },
      ],
      200,
    );
    expect(sample).toEqual({ distance_m: 200, speed_kph: 250, throttle_pct: 75, brake: true });
  });

  it('interpolates lap delta linearly and clamps cleanly at boundaries', () => {
    const points = [
      { distance_m: 100, delta_s: 0.0 },
      { distance_m: 300, delta_s: -0.4 },
      { distance_m: 700, delta_s: 0.4 },
    ];
    expect(interpolateDelta([], 200)).toBeNull();
    expect(interpolateDelta(points, 50)).toEqual({ distance_m: 100, delta_s: 0.0 });
    expect(interpolateDelta(points, 800)).toEqual({ distance_m: 700, delta_s: 0.4 });
    const mid = interpolateDelta(points, 200);
    expect(mid?.distance_m).toBe(200);
    expect(mid?.delta_s).toBeCloseTo(-0.2, 6);
    const quarter = interpolateDelta(points, 400);
    expect(quarter?.distance_m).toBe(400);
    expect(quarter?.delta_s).toBeCloseTo(-0.2, 6);
  });
});
