import Link from 'next/link';
import { LandingMotion } from '@/components/landing-motion';
import { LandingWeekend } from '@/components/landing-weekend';
import { getSiteData } from '@/lib/data';
import { selectCircuitOutline, type CircuitOutline } from '@/lib/circuit-outline';
import { selectLandingEvent } from '@/lib/landing-event';

export default function Home() {
  const data = getSiteData();
  const latestSeason = data.events.length ? Math.max(...data.events.map((event) => event.season)) : 0;
  const landingSource = data.events.filter((event) => event.season === latestSeason);
  const landingEvents = (landingSource.length ? landingSource : data.events).map(
    ({ id, season, name, circuit, country, timezone, sessions }) => ({ id, season, name, circuit, country, timezone, sessions }),
  );
  const initialOutlines: Record<string, CircuitOutline> = {};
  for (const candidate of [
    selectLandingEvent(landingEvents, null).event,
    selectLandingEvent(landingEvents, Date.now()).event,
  ]) {
    if (!candidate || initialOutlines[candidate.id]) continue;
    const fullEvent = data.events.find((event) => event.id === candidate.id);
    const outline = fullEvent ? selectCircuitOutline(fullEvent, data.events, data.analyses) : undefined;
    if (outline) initialOutlines[candidate.id] = outline;
  }
  return <main id="main"><LandingMotion />
    <LandingWeekend events={landingEvents} initialOutlines={initialOutlines} />
    <section className="manifesto frame scroll-reveal" aria-labelledby="manifesto-title"><div className="section-kicker"><span>THE APPROACH</span><span>02 / 03</span></div><h2 id="manifesto-title">A forecast should show its work.</h2><div className="manifesto-columns"><p>Explore the full predicted order, position ranges, and probability distributions. Every forecast carries its cutoff, model version, and input coverage.</p><p>Historical reconstructions, issued forecasts, and demonstrations are marked separately. Missing inputs appear as an explanation, never a silent gap.</p></div><Link className="text-link" href="/methodology/">Read the methodology <span aria-hidden="true">↗</span></Link></section>
    <section className="closing frame scroll-reveal"><div className="section-kicker"><span>THE EVIDENCE</span><span>03 / 03</span></div><h2>Every prediction<br />meets the result.</h2><p>Model performance is reported only after evaluated events are available.</p><Link className="action-primary" href="/performance/">View performance <span aria-hidden="true">↗</span></Link></section>
  </main>;
}
