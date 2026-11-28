import type { Metadata } from 'next';
import Link from 'next/link';
import { CalendarStatus } from '@/components/calendar-status';
import { TimeLabel } from '@/components/time-label';
import { getSiteData } from '@/lib/data';
import type { CalendarTargetSummary } from '@/lib/forecast';

export function generateStaticParams() {
  return [...new Set(getSiteData().events.map((event) => event.season))].map((season) => ({ season: String(season) }));
}

export function generateMetadata({ params }: { params: Promise<{ season: string }> }): Promise<Metadata> {
  return params.then(({ season }) => ({ title: `${season} Calendar` }));
}

export default async function SeasonPage({ params }: { params: Promise<{ season: string }> }) {
  const { season } = await params;
  const site = getSiteData();
  const seasons = [...new Set(site.events.map((event) => event.season))].sort((a, b) => b - a);
  const events = site.events.filter((event) => String(event.season) === season).sort((a, b) => a.round - b.round);
  const analysesByEvent = new Map(site.analyses.map((analysis) => [analysis.event_id, analysis]));
  const forecastsById = new Map(site.forecasts.map((forecast) => [forecast.id, forecast]));
  return <main id="main" className="frame page-main"><div className="page-eyebrow">SEASON ARCHIVE / {season}</div><h1 className="page-title">The calendar<span className="accent-dot">.</span></h1><p className="page-lead">Choose a weekend to see qualifying and race forecast availability, session chronology, and the evidence behind each prediction.</p>
    <nav className="season-nav" aria-label="Season archive">{seasons.map((year) => <Link key={year} href={`/${year}/`} aria-current={String(year) === season ? 'page' : undefined}>{year}</Link>)}</nav>
    <div className="calendar-head" aria-hidden="true"><span>ROUND</span><span>WEEKEND</span><span>RACE START</span><span>STATUS</span></div>
    <ol className="calendar-list">{events.map((event) => {
      const race = event.sessions.find((session) => session.kind === 'R');
      const analysis = analysesByEvent.get(event.id);
      const raceWinner = analysis?.actuals.find((item) => item.target === 'race' && item.position === 1);
      const qualWinner = analysis?.actuals.find((item) => item.target === 'qualifying' && item.position === 1);
      const winnerActual = raceWinner ?? qualWinner;
      const winnerCode = winnerActual ? (event.entrants.find((driver) => driver.id === winnerActual.driver_id)?.code ?? null) : null;
      const targets: CalendarTargetSummary[] = event.targets.map((target) => {
        const session = event.sessions.find((item) => item.id === target.session_id);
        const forecastKind = target.forecast_id ? forecastsById.get(target.forecast_id)?.kind : undefined;
        const hasActuals = Boolean(analysis?.actuals.some((item) => item.target === target.target));
        return {
          target: target.target,
          state: target.state,
          cutoff_at: target.cutoff_at,
          ...(session?.start ? { sessionStart: session.start } : {}),
          ...(forecastKind ? { forecastKind } : {}),
          hasActuals,
        };
      });
      return <li key={event.id}><Link className="calendar-row" href={`/${event.season}/${event.id}/`}><span className="round-num">{String(event.round).padStart(2, '0')}</span><span className="calendar-name"><strong>{event.name}</strong><small>{event.circuit} / {event.country}</small></span><span className="calendar-date">{race ? <TimeLabel iso={race.start} trackZone={event.timezone} /> : 'TBC'}</span><CalendarStatus targets={targets} winnerCode={winnerCode} /></Link></li>;
    })}</ol>
    {events.length === 0 ? <p className="empty-state">No events have been published for this season.</p> : null}
  </main>;
}
