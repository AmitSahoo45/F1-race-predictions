'use client';

import { useEffect } from 'react';

export function LandingMotion() {
  useEffect(() => {
    let active = true;
    let context: { revert: () => void } | undefined;
    const begin = async () => {
      if (!active) return;
      const [{ default: gsap }, { ScrollTrigger }] = await Promise.all([import('gsap'), import('gsap/ScrollTrigger')]);
      if (!active) return;
      gsap.registerPlugin(ScrollTrigger);
      context = gsap.context(() => {
        const media = gsap.matchMedia();
        media.add('(prefers-reduced-motion: no-preference)', () => {
          const sections = gsap.utils.toArray<HTMLElement>('.scroll-reveal');
          sections.forEach((section) => {
            if (section.getBoundingClientRect().top < window.innerHeight * 0.92) return;
            gsap.fromTo(
              section,
              { y: 28, opacity: 0 },
              {
                y: 0,
                opacity: 1,
                duration: 0.7,
                ease: 'power2.out',
                scrollTrigger: { trigger: section, start: 'top 88%', once: true },
              },
            );
          });
        });
        return () => media.revert();
      }, document.querySelector('main#main') ?? document.body);
    };
    if (window.scrollY > 0) void begin();
    else window.addEventListener('scroll', begin, { once: true, passive: true });
    return () => { active = false; window.removeEventListener('scroll', begin); context?.revert(); };
  }, []);
  return null;
}
