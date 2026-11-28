import { scaleLinear } from 'd3-scale';
import type { TargetTrend } from '@/lib/data';

export function RoundTrendChart({ trend }: { trend: TargetTrend }) {
  const { target, points } = trend;
  const allMae = points.flatMap((point) => [point.baselineMae, point.learnedMae]).filter((v): v is number => v !== null);
  const maxMae = Math.max(4, Math.ceil((Math.max(...allMae, 4) + 0.4) * 2) / 2);
  const width = 620;
  const height = 240;
  const x = scaleLinear().domain([0, Math.max(1, points.length - 1)]).range([46, width - 18]);
  const y = scaleLinear().domain([0, maxMae]).range([height - 34, 18]);

  const toPath = (pick: (point: TargetTrend['points'][number]) => number | null) =>
    points
      .map((point, index) => {
        const value = pick(point);
        if (value === null) return null;
        return `${x(index).toFixed(1)},${y(value).toFixed(1)}`;
      })
      .filter((segment): segment is string => segment !== null)
      .map((coord, idx) => `${idx === 0 ? 'M' : 'L'}${coord}`)
      .join(' ');

  const baselinePath = toPath((point) => point.baselineMae);
  const learnedPath = toPath((point) => point.learnedMae);
  const splitIndex = points.findIndex((point, index) => index > 0 && point.season !== points[index - 1].season);
  const yTicks = [0, maxMae / 3, (2 * maxMae) / 3, maxMae];
  const xStep = Math.max(1, Math.ceil(points.length / 7));

  return (
    <div className="trend-card">
      <figure className="trend-plot">
        <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-labelledby={`trend-title-${target} trend-desc-${target}`}>
          <title id={`trend-title-${target}`}>{`Held-out round-by-round ${target} Position MAE`}</title>
          <desc id={`trend-desc-${target}`}>
            Position mean absolute error across evaluated 2025 and 2026 rounds for the learned CatBoost model and reference baseline. Lower values are better. Exact round scores follow in the data table.
          </desc>
          {yTicks.map((tick) => (
            <g key={tick}>
              <line x1={46} x2={width - 18} y1={y(tick)} y2={y(tick)} stroke="rgb(var(--line))" strokeWidth=".7" />
              <text x="38" y={y(tick) + 4} textAnchor="end" fill="rgb(var(--muted))" fontSize="10">
                {tick.toFixed(1)}
              </text>
            </g>
          ))}
          {splitIndex > 0 && (
            <g>
              <line
                x1={(x(splitIndex - 1) + x(splitIndex)) / 2}
                x2={(x(splitIndex - 1) + x(splitIndex)) / 2}
                y1={14}
                y2={height - 34}
                stroke="rgb(var(--line))"
                strokeWidth="1"
                strokeDasharray="4 4"
              />
              <text x={(x(splitIndex - 1) + x(splitIndex)) / 2 + 6} y="24" fill="rgb(var(--muted))" fontSize="10">
                {points[splitIndex].season}
              </text>
            </g>
          )}
          {points.map((point, index) =>
            index % xStep === 0 || index === points.length - 1 ? (
              <text key={point.eventId} x={x(index)} y={height - 12} textAnchor="middle" fill="rgb(var(--muted))" fontSize="10">
                {point.eventId}
              </text>
            ) : null,
          )}
          {baselinePath && (
            <path d={baselinePath} fill="none" stroke="var(--trace-b)" strokeWidth="1.8" strokeDasharray="5 4" />
          )}
          {learnedPath && <path d={learnedPath} fill="none" stroke="var(--trace-a)" strokeWidth="2.2" />}
          {points.map((point, index) =>
            point.learnedMae !== null ? (
              <circle key={`l-${point.eventId}`} cx={x(index)} cy={y(point.learnedMae)} r="3" fill="var(--trace-a)">
                <title>{`${point.eventId}: CatBoost MAE ${point.learnedMae.toFixed(2)}${point.baselineMae !== null ? `, Baseline MAE ${point.baselineMae.toFixed(2)}` : ''}`}</title>
              </circle>
            ) : null,
          )}
        </svg>
        <figcaption>
          <span>{target} / Position MAE (lower is better)</span>
          <span className="trend-legend">
            <span className="legend-a">CatBoost</span>
            <span className="legend-b">Baseline</span>
          </span>
        </figcaption>
      </figure>
      <details className="detail-disclosure">
        <summary>View {target} round-by-round scores</summary>
        <div className="table-scroll">
          <table>
            <caption>Evaluated held-out {target} rounds (2025–2026)</caption>
            <thead>
              <tr>
                <th>Event</th>
                <th>CatBoost MAE</th>
                <th>Baseline MAE</th>
                <th>CatBoost Loss</th>
                <th>Baseline Loss</th>
              </tr>
            </thead>
            <tbody>
              {points.map((point) => (
                <tr key={point.eventId}>
                  <th>{point.eventId}</th>
                  <td>{point.learnedMae === null ? '—' : point.learnedMae.toFixed(2)}</td>
                  <td>{point.baselineMae === null ? '—' : point.baselineMae.toFixed(2)}</td>
                  <td>{point.learnedLoss === null ? '—' : point.learnedLoss.toFixed(3)}</td>
                  <td>{point.baselineLoss === null ? '—' : point.baselineLoss.toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </div>
  );
}
