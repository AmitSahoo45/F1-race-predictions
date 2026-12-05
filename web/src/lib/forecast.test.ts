import { describe, expect, it } from 'vitest';
import { calculateEventScores, deriveCalendarStatus, deriveForecastState, formatFrequency, formatLapTime, formatProbability, readComparison, writeComparison } from './forecast';

describe('forecast lifecycle', () => {
  const now = Date.parse('2026-09-26T10:00:00Z');
  const cutoff = '2026-09-26T11:00:00Z';

  it('shows the remaining countdown before an unissued cutoff', () => {
    expect(deriveForecastState({ state: 'scheduled', cutoff_at: cutoff, reason: null }, false, now))
      .toEqual({ label: 'Scheduled', detail: 'Forecast cutoff in 1h 00m', tone: 'neutral' });
  });

  it('marks a passed cutoff with no artifact as unavailable', () => {
    expect(deriveForecastState({ state: 'scheduled', cutoff_at: cutoff, reason: null }, false, Date.parse('2026-09-26T11:01:00Z')).label)
      .toBe('Not issued');
  });

  it('distinguishes an issued forecast awaiting its result from a reconciled one', () => {
    const target = { state: 'issued', cutoff_at: cutoff, reason: null };
    expect(deriveForecastState(target, false, now).label).toBe('Awaiting result');
    expect(deriveForecastState(target, true, now).label).toBe('Reconciled');
  });

  it('labels a frozen forecast issued before the target session begins', () => {
    const target = { state: 'issued', cutoff_at: cutoff, reason: null };
    expect(deriveForecastState(target, false, now, 'issued', '2026-09-26T12:00:00Z').label).toBe('Issued');
    expect(deriveForecastState(target, false, Date.parse('2026-09-26T12:01:00Z'), 'issued', '2026-09-26T12:00:00Z').label).toBe('Awaiting result');
  });

  it('keeps historical reconstruction distinct even after results exist', () => {
    expect(deriveForecastState({ state: 'reconstructed', cutoff_at: cutoff, reason: null }, true, now).label)
      .toBe('Reconstructed');
  });

  it('labels synthetic demonstration artifacts without implying a historical backtest', () => {
    expect(deriveForecastState({ state: 'reconstructed', cutoff_at: cutoff, reason: null }, false, now, 'demonstration').label)
      .toBe('Demonstration');
  });
});

describe('clock-aware calendar status', () => {
  const qualCutoff = '2026-11-28T17:30:00Z';
  const qualStart = '2026-11-28T18:00:00Z';
  const raceCutoff = '2026-11-29T15:30:00Z';
  const raceStart = '2026-11-29T16:00:00Z';

  it('transitions scheduled weekends to Not issued once all target cutoffs pass', () => {
    const targets = [
      { target: 'qualifying' as const, state: 'scheduled', cutoff_at: qualCutoff, sessionStart: qualStart, hasActuals: false },
      { target: 'race' as const, state: 'scheduled', cutoff_at: raceCutoff, sessionStart: raceStart, hasActuals: false },
    ];
    expect(deriveCalendarStatus(targets, null, null)).toBe('Scheduled');
    expect(deriveCalendarStatus(targets, null, Date.parse('2026-11-28T17:00:00Z'))).toBe('Scheduled');
    expect(deriveCalendarStatus(targets, null, Date.parse('2026-11-28T18:05:00Z'))).toBe('Scheduled');
    expect(deriveCalendarStatus(targets, null, Date.parse('2026-11-29T15:31:00Z'))).toBe('Not issued');
  });

  it('progresses issued forecasts from Issued to Awaiting result to Issued · P1', () => {
    const issuedPending = [
      { target: 'qualifying' as const, state: 'issued', cutoff_at: qualCutoff, sessionStart: qualStart, forecastKind: 'issued', hasActuals: false },
      { target: 'race' as const, state: 'scheduled', cutoff_at: raceCutoff, sessionStart: raceStart, hasActuals: false },
    ];
    expect(deriveCalendarStatus(issuedPending, null, null)).toBe('Issued');
    expect(deriveCalendarStatus(issuedPending, null, Date.parse('2026-11-28T17:45:00Z'))).toBe('Issued');
    expect(deriveCalendarStatus(issuedPending, null, Date.parse('2026-11-28T18:05:00Z'))).toBe('Awaiting result');

    const qualDoneRaceIssued = [
      { target: 'qualifying' as const, state: 'issued', cutoff_at: qualCutoff, sessionStart: qualStart, forecastKind: 'issued', hasActuals: true },
      { target: 'race' as const, state: 'issued', cutoff_at: raceCutoff, sessionStart: raceStart, forecastKind: 'issued', hasActuals: false },
    ];
    expect(deriveCalendarStatus(qualDoneRaceIssued, 'VER', Date.parse('2026-11-29T15:45:00Z'))).toBe('Issued');
    expect(deriveCalendarStatus(qualDoneRaceIssued, 'VER', Date.parse('2026-11-29T16:15:00Z'))).toBe('Awaiting result');

    const reconciled = [
      { target: 'qualifying' as const, state: 'issued', cutoff_at: qualCutoff, sessionStart: qualStart, forecastKind: 'issued', hasActuals: true },
      { target: 'race' as const, state: 'issued', cutoff_at: raceCutoff, sessionStart: raceStart, forecastKind: 'issued', hasActuals: true },
    ];
    expect(deriveCalendarStatus(reconciled, 'VER', Date.parse('2026-11-29T19:00:00Z'))).toBe('Issued · P1 VER');
    expect(deriveCalendarStatus(reconciled, null, Date.parse('2026-11-29T19:00:00Z'))).toBe('Reconciled');

    const qualOnlyIssued = [
      { target: 'qualifying' as const, state: 'issued', cutoff_at: qualCutoff, sessionStart: qualStart, forecastKind: 'issued', hasActuals: true },
      { target: 'race' as const, state: 'unavailable', cutoff_at: raceCutoff, sessionStart: raceStart, hasActuals: true },
    ];
    expect(deriveCalendarStatus(qualOnlyIssued, 'ANT', Date.parse('2026-11-29T19:00:00Z'))).toBe('Q issued · P1 ANT');
    expect(deriveCalendarStatus(qualOnlyIssued, null, Date.parse('2026-11-29T19:00:00Z'))).toBe('Q issued');
  });

  it('keeps reconstructed, unavailable, demonstration and empty weekends distinct', () => {
    const reconstructed = [
      { target: 'qualifying' as const, state: 'reconstructed', cutoff_at: qualCutoff, forecastKind: 'reconstructed', hasActuals: true },
      { target: 'race' as const, state: 'unavailable', cutoff_at: raceCutoff, hasActuals: true },
    ];
    const unavailable = [
      { target: 'qualifying' as const, state: 'unavailable', cutoff_at: qualCutoff, hasActuals: true },
      { target: 'race' as const, state: 'unavailable', cutoff_at: raceCutoff, hasActuals: true },
    ];
    const demonstration = [
      { target: 'qualifying' as const, state: 'reconstructed', cutoff_at: qualCutoff, forecastKind: 'demonstration', hasActuals: false },
      { target: 'race' as const, state: 'unavailable', cutoff_at: raceCutoff, hasActuals: false },
    ];
    expect(deriveCalendarStatus(reconstructed, 'VER', Date.parse('2026-12-01T00:00:00Z'))).toBe('Reconstructed · P1 VER');
    expect(deriveCalendarStatus(reconstructed, null, Date.parse('2026-12-01T00:00:00Z'))).toBe('Reconstructed');
    expect(deriveCalendarStatus(unavailable, 'VER', Date.parse('2026-12-01T00:00:00Z'))).toBe('Not issued · P1 VER');
    expect(deriveCalendarStatus(unavailable, null, Date.parse('2026-12-01T00:00:00Z'))).toBe('Not issued');
    expect(deriveCalendarStatus(demonstration, null, null)).toBe('Demonstration');
    expect(deriveCalendarStatus([], null, null)).toBe('Explore');
  });
});

describe('public number formatting', () => {
  it('does not imply absolute certainty from rounded probabilities', () => {
    expect(formatProbability(0.004)).toBe('<1%');
    expect(formatProbability(0.996)).toBe('>99%');
    expect(formatProbability(0.246)).toBe('25%');
  });

  it('phrases probabilities as natural frequencies of simulated sessions', () => {
    expect(formatFrequency(0.004, 'race')).toBe('fewer than 1 in 100 simulated races');
    expect(formatFrequency(0.04, 'qualifying')).toBe('about 1 in 25 simulated qualifying sessions');
    expect(formatFrequency(0.099, 'race')).toBe('about 1 in 10 simulated races');
    expect(formatFrequency(0.246, 'race')).toBe('about 1 in 4 simulated races');
    expect(formatFrequency(0.6, 'race')).toBe('about 6 in 10 simulated races');
    expect(formatFrequency(0.94, 'race')).toBe('about 9 in 10 simulated races');
    expect(formatFrequency(0.97, 'race')).toBe('more than 9 in 10 simulated races');
    expect(formatFrequency(0.996, 'qualifying')).toBe('more than 99 in 100 simulated qualifying sessions');
  });

  it('formats lap times as minutes, seconds and milliseconds', () => {
    expect(formatLapTime(92.3456)).toBe('1:32.346');
    expect(formatLapTime(59.9996)).toBe('1:00.000');
    expect(formatLapTime(65.04)).toBe('1:05.040');
    expect(formatLapTime(54.321)).toBe('0:54.321');
  });
});

describe('shareable driver comparison', () => {
  const entrants = ['VER', 'NOR', 'LEC'];
  it('accepts two distinct known drivers and preserves other query parameters', () => {
    expect(readComparison('?target=race&a=VER&b=NOR', entrants)).toEqual(['VER', 'NOR']);
    expect(writeComparison('?target=race&a=VER&b=NOR', ['LEC', 'NOR'])).toBe('target=race&a=LEC&b=NOR');
  });
  it('rejects an unknown or repeated driver pair', () => {
    expect(readComparison('?a=VER&b=VER', entrants)).toBeNull();
    expect(readComparison('?a=VER&b=HAM', entrants)).toBeNull();
  });
});

describe('complete event reconciliation', () => {
  const predictions = [
    { driver_id: 'a', expected_position: 1.2, win_probability: .8, podium_probability: 1, top10_probability: 1 },
    { driver_id: 'b', expected_position: 2.1, win_probability: .15, podium_probability: 1, top10_probability: 1 },
    { driver_id: 'c', expected_position: 2.7, win_probability: .05, podium_probability: 1, top10_probability: 1 },
  ];
  it('scores all matched classified positions, including a retired driver with a result position', () => {
    const actuals = [
      { driver_id: 'a', position: 1, status: 'classified' },
      { driver_id: 'b', position: 3, status: 'retired' },
      { driver_id: 'c', position: 2, status: 'classified' },
    ];
    const scores = calculateEventScores(predictions, actuals);
    expect(scores?.count).toBe(3);
    expect(scores?.positionMae).toBeCloseTo(.6);
    expect(scores?.winBrier).toBeCloseTo(0.021666666666666667);
    expect(scores?.podiumBrier).toBe(0);
    expect(scores?.top10Brier).toBe(0);
  });
  it('withholds full-event scores when a driver is DNS or a classification is duplicated', () => {
    expect(calculateEventScores(predictions, [
      { driver_id: 'a', position: 1, status: 'classified' },
      { driver_id: 'b', position: null, status: 'DNS' },
      { driver_id: 'c', position: 2, status: 'classified' },
    ])).toBeNull();
    expect(calculateEventScores(predictions, [
      { driver_id: 'a', position: 1, status: 'classified' },
      { driver_id: 'b', position: 1, status: 'classified' },
      { driver_id: 'c', position: 2, status: 'classified' },
    ])).toBeNull();
    expect(calculateEventScores(predictions, [
      { driver_id: 'a', position: 1, status: 'classified' },
      { driver_id: 'b', position: 3, status: 'DNS' },
      { driver_id: 'c', position: 2, status: 'classified' },
    ])).toBeNull();
    expect(calculateEventScores(predictions, [
      { driver_id: 'a', position: 1, status: 'Finished' },
      { driver_id: 'b', position: 3, status: 'Disqualified' },
      { driver_id: 'c', position: 2, status: 'Finished' },
    ])).toBeNull();
    expect(calculateEventScores(predictions, [
      { driver_id: 'a', position: 1, status: 'Finished' },
      { driver_id: 'b', position: 3, status: 'Did not start' },
      { driver_id: 'c', position: 2, status: 'Finished' },
    ])).toBeNull();
    expect(calculateEventScores(predictions, [
      { driver_id: 'a', position: 1, status: 'Finished' },
      { driver_id: 'b', position: 3, status: 'Withdrew' },
      { driver_id: 'c', position: 2, status: 'Finished' },
    ])).toBeNull();
  });
});
