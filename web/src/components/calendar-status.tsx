'use client';

import { useEffect, useState } from 'react';
import { deriveCalendarStatus, type CalendarTargetSummary } from '@/lib/forecast';

export function CalendarStatus({
  targets,
  winnerCode,
}: {
  targets: CalendarTargetSummary[];
  winnerCode: string | null;
}) {
  const [now, setNow] = useState<number | null>(null);
  const needsClock = targets.some(
    (target) => target.forecastKind !== 'demonstration' && (target.state === 'scheduled' || (target.state === 'issued' && !target.hasActuals)),
  );
  useEffect(() => {
    if (!needsClock) return;
    setNow(Date.now());
    const interval = window.setInterval(() => setNow(Date.now()), 60_000);
    return () => window.clearInterval(interval);
  }, [needsClock]);
  const label = deriveCalendarStatus(targets, winnerCode, now);
  return <span className="calendar-status">{label} <span aria-hidden="true">↗</span></span>;
}
