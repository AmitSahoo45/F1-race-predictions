'use client';

import { useEffect, useMemo, useRef, useState } from 'react';
import type { TelemetryPoint } from '@/generated/telemetry';
import { computeLapDelta, interpolateDelta, interpolateTelemetry } from '@/lib/telemetry';

type Channel = 'speed' | 'throttle' | 'brake' | 'delta';

const PAD = { left: 64, right: 14, top: 14, bottom: 26 };

function formatDistance(metres: number, maxDistance: number): string {
  if (maxDistance >= 1000) return `${(metres / 1000).toFixed(1)} km`;
  return `${Math.round(metres)} m`;
}

export default function TelemetryCanvas({
  eventId,
  a,
  b,
  aName,
  bName,
}: {
  eventId: string;
  a: string;
  b: string;
  aName: string;
  bName: string;
}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [traces, setTraces] = useState<[TelemetryPoint[], TelemetryPoint[]] | null>(null);
  const [error, setError] = useState(false);
  const [channel, setChannel] = useState<Channel>('speed');
  const [hoverDistance, setHoverDistance] = useState<number | null>(null);
  const [redrawKey, setRedrawKey] = useState(0);

  useEffect(() => {
    setTraces(null);
    setError(false);
    setHoverDistance(null);
    const controller = new AbortController();
    const base = process.env.NEXT_PUBLIC_BASE_PATH ?? '';
    Promise.all(
      [a, b].map(async (id) => {
        const response = await fetch(`${base}/telemetry/${eventId}-${id}.json`, { signal: controller.signal });
        if (!response.ok) throw new Error(`Trace unavailable: ${id}`);
        return response.json() as Promise<TelemetryPoint[]>;
      }),
    )
      .then((result) => {
        if (!controller.signal.aborted) {
          setTraces(result as [TelemetryPoint[], TelemetryPoint[]]);
          setError(false);
        }
      })
      .catch(() => {
        if (!controller.signal.aborted) setError(true);
      });
    return () => controller.abort();
  }, [eventId, a, b]);

  useEffect(() => {
    const observer = new MutationObserver(() => setRedrawKey((count) => count + 1));
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    const element = canvas.current;
    if (!element || typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver(() => setRedrawKey((count) => count + 1));
    observer.observe(element);
    return () => observer.disconnect();
  }, [traces]);

  const sortedTraces = useMemo<[TelemetryPoint[], TelemetryPoint[]] | null>(() => {
    if (!traces) return null;
    return [
      [...traces[0]].sort((u, v) => u.distance_m - v.distance_m),
      [...traces[1]].sort((u, v) => u.distance_m - v.distance_m),
    ];
  }, [traces]);

  const deltaPoints = useMemo(() => {
    if (!sortedTraces) return [];
    return computeLapDelta(sortedTraces[0], sortedTraces[1]);
  }, [sortedTraces]);

  const bounds = useMemo(() => {
    if (!sortedTraces) return { minDistance: 0, maxDistance: 1 };
    const all = sortedTraces.flat();
    if (!all.length) return { minDistance: 0, maxDistance: 1 };
    return {
      minDistance: Math.min(...all.map((p) => p.distance_m)),
      maxDistance: Math.max(...all.map((p) => p.distance_m)),
    };
  }, [sortedTraces]);

  useEffect(() => {
    if (!sortedTraces || !canvas.current) return;
    const element = canvas.current;
    const scale = window.devicePixelRatio || 1;
    const width = element.clientWidth;
    const height = element.clientHeight;
    if (width <= 0 || height <= 0) return;
    element.width = Math.round(width * scale);
    element.height = Math.round(height * scale);
    const ctx = element.getContext('2d');
    if (!ctx) return;
    ctx.scale(scale, scale);
    ctx.clearRect(0, 0, width, height);

    const styles = getComputedStyle(document.documentElement);
    const colorA = styles.getPropertyValue('--trace-a').trim() || '#d5ff4f';
    const colorB = styles.getPropertyValue('--trace-b').trim() || '#a98cff';
    const lineRgb = styles.getPropertyValue('--line').trim() || '66 73 63';
    const mutedRgb = styles.getPropertyValue('--muted').trim() || '155 163 150';
    const inkRgb = styles.getPropertyValue('--ink').trim() || '242 244 237';
    const gridColor = `rgb(${lineRgb})`;
    const mutedColor = `rgb(${mutedRgb})`;
    const inkColor = `rgb(${inkRgb})`;

    const plotW = Math.max(10, width - PAD.left - PAD.right);
    const plotH = Math.max(10, height - PAD.top - PAD.bottom);
    const { minDistance, maxDistance } = bounds;
    const distSpan = maxDistance - minDistance || 1;
    const toX = (distance: number) => PAD.left + ((distance - minDistance) / distSpan) * plotW;

    const all = sortedTraces.flat();
    if (!all.length) return;

    let minValue = 0;
    let maxValue = 1;
    let yTicks: { value: number; label: string }[] = [];
    if (channel === 'speed') {
      const speeds = all.map((p) => p.speed_kph);
      minValue = Math.floor(Math.min(...speeds) / 20) * 20;
      maxValue = Math.ceil(Math.max(...speeds) / 20) * 20;
      if (maxValue <= minValue) maxValue = minValue + 20;
      const mid = (minValue + maxValue) / 2;
      yTicks = [
        { value: maxValue, label: `${Math.round(maxValue)} km/h` },
        { value: mid, label: `${Math.round(mid)} km/h` },
        { value: minValue, label: `${Math.round(minValue)} km/h` },
      ];
    } else if (channel === 'throttle') {
      minValue = 0;
      maxValue = 100;
      yTicks = [
        { value: 100, label: '100%' },
        { value: 50, label: '50%' },
        { value: 0, label: '0%' },
      ];
    } else if (channel === 'brake') {
      minValue = 0;
      maxValue = 1;
      yTicks = [
        { value: 1, label: 'ON' },
        { value: 0, label: 'OFF' },
      ];
    } else {
      const maxAbs = Math.max(0.2, ...deltaPoints.map((p) => Math.abs(p.delta_s)));
      const bound = Math.ceil(maxAbs * 10) / 10;
      minValue = -bound;
      maxValue = bound;
      yTicks = [
        { value: bound, label: `+${bound.toFixed(1)}s` },
        { value: 0, label: '0.0s' },
        { value: -bound, label: `-${bound.toFixed(1)}s` },
      ];
    }
    const valSpan = maxValue - minValue || 1;
    const toY = (val: number) => PAD.top + plotH - ((val - minValue) / valSpan) * plotH;

    // Horizontal grid & Y-axis labels
    ctx.font = '10px "IBM Plex Mono", monospace';
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'right';
    for (const tick of yTicks) {
      const y = toY(tick.value);
      ctx.strokeStyle = gridColor;
      ctx.lineWidth = channel === 'delta' && tick.value === 0 ? 1.2 : 0.8;
      ctx.setLineDash(channel === 'delta' && tick.value === 0 ? [4, 4] : []);
      ctx.beginPath();
      ctx.moveTo(PAD.left, y);
      ctx.lineTo(PAD.left + plotW, y);
      ctx.stroke();
      ctx.fillStyle = mutedColor;
      ctx.fillText(tick.label, PAD.left - 8, y);
    }
    ctx.setLineDash([]);

    // X-axis distance ticks
    ctx.textBaseline = 'top';
    ctx.textAlign = 'center';
    const xTickCount = width < 420 ? 3 : 5;
    for (let i = 0; i < xTickCount; i++) {
      const fraction = i / (xTickCount - 1);
      const dist = minDistance + distSpan * fraction;
      const x = toX(dist);
      ctx.fillStyle = mutedColor;
      ctx.textAlign = i === 0 ? 'left' : i === xTickCount - 1 ? 'right' : 'center';
      ctx.fillText(formatDistance(dist, maxDistance), x, height - PAD.bottom + 8);
    }

    // Plot curves
    if (channel === 'delta') {
      if (deltaPoints.length >= 2) {
        ctx.beginPath();
        ctx.strokeStyle = colorA;
        ctx.lineWidth = 2.2;
        deltaPoints.forEach((point, idx) => {
          const x = toX(point.distance_m);
          const y = toY(point.delta_s);
          if (idx === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.stroke();
      }
    } else {
      const pick = (point: TelemetryPoint) =>
        channel === 'speed' ? point.speed_kph : channel === 'throttle' ? point.throttle_pct : Number(point.brake);
      sortedTraces.forEach((trace, index) => {
        if (!trace.length) return;
        ctx.beginPath();
        ctx.strokeStyle = index === 0 ? colorA : colorB;
        ctx.lineWidth = 2;
        trace.forEach((point, pointIndex) => {
          const x = toX(point.distance_m);
          const y = toY(pick(point));
          if (pointIndex === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.stroke();
      });
    }

    // Interactive hover crosshair & markers
    if (hoverDistance !== null && hoverDistance >= minDistance && hoverDistance <= maxDistance) {
      const hx = toX(hoverDistance);
      ctx.strokeStyle = inkColor;
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(hx, PAD.top);
      ctx.lineTo(hx, PAD.top + plotH);
      ctx.stroke();
      ctx.setLineDash([]);
      if (channel === 'delta') {
        const sample = interpolateDelta(deltaPoints, hoverDistance);
        if (sample) {
          ctx.fillStyle = colorA;
          ctx.beginPath();
          ctx.arc(toX(sample.distance_m), toY(sample.delta_s), 4, 0, Math.PI * 2);
          ctx.fill();
        }
      } else {
        const pick = (point: TelemetryPoint) =>
          channel === 'speed' ? point.speed_kph : channel === 'throttle' ? point.throttle_pct : Number(point.brake);
        sortedTraces.forEach((trace, idx) => {
          const sample = interpolateTelemetry(trace, hoverDistance);
          if (!sample) return;
          ctx.fillStyle = idx === 0 ? colorA : colorB;
          ctx.beginPath();
          ctx.arc(hx, toY(pick(sample)), 4, 0, Math.PI * 2);
          ctx.fill();
        });
      }
    }
  }, [sortedTraces, deltaPoints, bounds, channel, hoverDistance, redrawKey]);

  const hoverSummary = useMemo(() => {
    if (!sortedTraces || hoverDistance === null) return null;
    const sampleA = interpolateTelemetry(sortedTraces[0], hoverDistance);
    const sampleB = interpolateTelemetry(sortedTraces[1], hoverDistance);
    if (!sampleA || !sampleB) return null;
    const distLabel = `${Math.round(hoverDistance)} m`;
    if (channel === 'speed') {
      const diff = sampleA.speed_kph - sampleB.speed_kph;
      return `${distLabel} · ${aName} ${Math.round(sampleA.speed_kph)} km/h · ${bName} ${Math.round(sampleB.speed_kph)} km/h · Δ ${diff >= 0 ? '+' : ''}${diff.toFixed(0)} km/h`;
    }
    if (channel === 'throttle') {
      return `${distLabel} · ${aName} ${Math.round(sampleA.throttle_pct)}% · ${bName} ${Math.round(sampleB.throttle_pct)}%`;
    }
    if (channel === 'brake') {
      return `${distLabel} · ${aName} ${sampleA.brake ? 'ON' : 'OFF'} · ${bName} ${sampleB.brake ? 'ON' : 'OFF'}`;
    }
    const deltaSample = interpolateDelta(deltaPoints, hoverDistance);
    if (!deltaSample) return `${distLabel} · Delta unavailable`;
    const sign = deltaSample.delta_s >= 0 ? '+' : '';
    const leader = deltaSample.delta_s < 0 ? `${aName} ahead` : deltaSample.delta_s > 0 ? `${bName} ahead` : 'Level';
    return `${distLabel} · ${aName} vs ${bName}: ${sign}${deltaSample.delta_s.toFixed(3)} s (${leader})`;
  }, [sortedTraces, deltaPoints, hoverDistance, channel, aName, bName]);

  function updateHoverFromPointer(event: React.PointerEvent<HTMLCanvasElement>) {
    const rect = event.currentTarget.getBoundingClientRect();
    const plotW = Math.max(10, rect.width - PAD.left - PAD.right);
    const x = event.clientX - rect.left;
    const fraction = Math.min(1, Math.max(0, (x - PAD.left) / plotW));
    setHoverDistance(bounds.minDistance + fraction * (bounds.maxDistance - bounds.minDistance));
  }

  if (error) return <p className="empty-state">Telemetry traces could not be loaded.</p>;
  if (!sortedTraces) return <p role="status" className="empty-state">Loading public trace summary…</p>;
  if (!sortedTraces[0].length || !sortedTraces[1].length) return <p className="empty-state">No telemetry trace is available for this pair.</p>;

  const deltaRange = deltaPoints.length >= 2
    ? { start: deltaPoints[0].distance_m, end: deltaPoints[deltaPoints.length - 1].distance_m }
    : null;

  const channelCaption: Record<Channel, string> = {
    speed: 'Speed (km/h) / distance',
    throttle: 'Throttle (%) / distance',
    brake: 'Brake on/off / distance',
    delta: `Estimated time delta (${aName} − ${bName}, s) / distance`,
  };

  return (
    <div className="telemetry-chart">
      <div className="telemetry-toolbar">
        <div className="chart-legend">
          <span className="legend-a">{aName}</span>
          {channel !== 'delta' && <span className="legend-b">{bName}</span>}
          <span>{channelCaption[channel]}</span>
        </div>
        <div className="channel-controls" role="group" aria-label="Telemetry channel">
          {(['speed', 'throttle', 'brake', 'delta'] as const).map((option) => (
            <button key={option} type="button" aria-pressed={channel === option} onClick={() => setChannel(option)}>
              {option[0].toUpperCase() + option.slice(1)}
            </button>
          ))}
        </div>
      </div>
      <div className="telemetry-readout" aria-live="polite">
        {hoverSummary ?? 'Hover or tap across the trace to inspect lap distance values.'}
      </div>
      <canvas
        ref={canvas}
        role="img"
        aria-label={`${channel} traces for ${aName} and ${bName} across lap distance`}
        onPointerDown={updateHoverFromPointer}
        onPointerMove={updateHoverFromPointer}
        onPointerLeave={(event) => {
          if (event.pointerType !== 'touch') setHoverDistance(null);
        }}
      />
      <details>
        <summary>View telemetry data table</summary>
        <div className="table-scroll">
          <table>
            <caption>Selected public speed, throttle and braking samples</caption>
            <thead>
              <tr>
                <th scope="col">Driver</th>
                <th scope="col">Distance</th>
                <th scope="col">Speed</th>
                <th scope="col">Throttle</th>
                <th scope="col">Brake</th>
                <th scope="col" title={`Estimated time delta (${aName} − ${bName})`}>Delta (s)</th>
              </tr>
            </thead>
            <tbody>
              {sortedTraces.flatMap((trace, i) =>
                trace
                  .filter((_, index) => index % Math.max(1, Math.ceil(trace.length / 24)) === 0)
                  .map((point, rowIndex) => {
                    const deltaSample = deltaRange && point.distance_m >= deltaRange.start && point.distance_m <= deltaRange.end
                      ? interpolateDelta(deltaPoints, point.distance_m)
                      : null;
                    const deltaText = deltaSample
                      ? `${deltaSample.delta_s >= 0 ? '+' : ''}${deltaSample.delta_s.toFixed(3)} s`
                      : '—';
                    return (
                      <tr key={`${i}-${rowIndex}-${point.distance_m}`}>
                        <th scope="row">{i === 0 ? aName : bName}</th>
                        <td>{Math.round(point.distance_m)} m</td>
                        <td>{Math.round(point.speed_kph)} km/h</td>
                        <td>{Math.round(point.throttle_pct)}%</td>
                        <td>{point.brake ? 'Yes' : 'No'}</td>
                        <td>{deltaText}</td>
                      </tr>
                    );
                  }),
              )}
            </tbody>
          </table>
        </div>
      </details>
    </div>
  );
}
