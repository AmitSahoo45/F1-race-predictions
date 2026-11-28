import type { TelemetryPoint } from '@/generated/telemetry';

export type DeltaPoint = {
  distance_m: number;
  delta_s: number;
};

const MIN_SPEED_KPH = 20;

export function interpolateTelemetry(trace: TelemetryPoint[], distance: number): TelemetryPoint | null {
  if (!trace.length) return null;
  if (distance <= trace[0].distance_m) return trace[0];
  const last = trace[trace.length - 1];
  if (distance >= last.distance_m) return last;
  let lo = 0;
  let hi = trace.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (trace[mid].distance_m <= distance) lo = mid;
    else hi = mid;
  }
  const p0 = trace[lo];
  const p1 = trace[hi];
  const span = p1.distance_m - p0.distance_m;
  const t = span > 0 ? (distance - p0.distance_m) / span : 0;
  return {
    distance_m: distance,
    speed_kph: p0.speed_kph + (p1.speed_kph - p0.speed_kph) * t,
    throttle_pct: p0.throttle_pct + (p1.throttle_pct - p0.throttle_pct) * t,
    brake: t < 0.5 ? p0.brake : p1.brake,
  };
}

export function interpolateDelta(deltaPoints: DeltaPoint[], distance: number): DeltaPoint | null {
  if (!deltaPoints.length) return null;
  if (distance <= deltaPoints[0].distance_m) return deltaPoints[0];
  const last = deltaPoints[deltaPoints.length - 1];
  if (distance >= last.distance_m) return last;
  let lo = 0;
  let hi = deltaPoints.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (deltaPoints[mid].distance_m <= distance) lo = mid;
    else hi = mid;
  }
  const p0 = deltaPoints[lo];
  const p1 = deltaPoints[hi];
  const span = p1.distance_m - p0.distance_m;
  const t = span > 0 ? (distance - p0.distance_m) / span : 0;
  return {
    distance_m: distance,
    delta_s: p0.delta_s + (p1.delta_s - p0.delta_s) * t,
  };
}

/**
 * Integrate cumulative lap-time difference (driver A minus driver B, in seconds)
 * across their overlapping lap distance. Negative means driver A is ahead.
 */
export function computeLapDelta(traceA: TelemetryPoint[], traceB: TelemetryPoint[], steps = 120): DeltaPoint[] {
  if (traceA.length < 2 || traceB.length < 2) return [];
  const sortedA = [...traceA].sort((u, v) => u.distance_m - v.distance_m);
  const sortedB = [...traceB].sort((u, v) => u.distance_m - v.distance_m);
  const start = Math.max(sortedA[0].distance_m, sortedB[0].distance_m);
  const end = Math.min(sortedA[sortedA.length - 1].distance_m, sortedB[sortedB.length - 1].distance_m);
  if (!(end > start)) return [];
  const count = Math.max(2, steps);
  const points: DeltaPoint[] = [];
  let cumulative = 0;
  let prevRate = 0;
  let prevDist = start;
  for (let index = 0; index <= count; index++) {
    const distance = start + ((end - start) * index) / count;
    const sampleA = interpolateTelemetry(sortedA, distance);
    const sampleB = interpolateTelemetry(sortedB, distance);
    if (!sampleA || !sampleB) continue;
    const vA = Math.max(sampleA.speed_kph, MIN_SPEED_KPH) / 3.6;
    const vB = Math.max(sampleB.speed_kph, MIN_SPEED_KPH) / 3.6;
    const rate = 1 / vA - 1 / vB;
    if (index > 0) {
      cumulative += 0.5 * (prevRate + rate) * (distance - prevDist);
    }
    points.push({ distance_m: distance, delta_s: cumulative });
    prevRate = rate;
    prevDist = distance;
  }
  return points;
}
