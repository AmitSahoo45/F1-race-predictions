import 'server-only';
import { existsSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import Ajv2020 from 'ajv/dist/2020.js';
import addFormats from 'ajv-formats';
import type { SiteData } from '@/generated/site-data';

export type RoundTrendPoint = {
  eventId: string;
  season: number;
  round: number;
  baselineMae: number | null;
  learnedMae: number | null;
  baselineLoss: number | null;
  learnedLoss: number | null;
};

export type TargetTrend = {
  target: 'qualifying' | 'race';
  promoted: boolean;
  points: RoundTrendPoint[];
};

let cached: SiteData | undefined;
let cachedTrends: TargetTrend[] | undefined;

export function getSiteData(): SiteData {
  if (cached) return cached;
  const schemaPath = resolve(process.cwd(), '../schemas/site.schema.json');
  if (process.env.APEX_SITE_DATA_PATH && process.env.APEX_ALLOW_TEST_FIXTURE !== '1') throw new Error('Test fixture override requires APEX_ALLOW_TEST_FIXTURE=1');
  const dataPath = process.env.APEX_SITE_DATA_PATH ? resolve(process.cwd(), process.env.APEX_SITE_DATA_PATH) : resolve(process.cwd(), '../site-data/site.json');
  const schema = JSON.parse(readFileSync(schemaPath, 'utf8'));
  const site = JSON.parse(readFileSync(dataPath, 'utf8'));
  const ajv = new Ajv2020({ allErrors: true, strict: false });
  addFormats(ajv);
  const validate = ajv.compile<SiteData>(schema);
  if (!validate(site)) {
    throw new Error(`Invalid site-data/site.json: ${ajv.errorsText(validate.errors, { separator: '\n' })}`);
  }
  cached = site;
  return site;
}

type RawReportEvent = {
  event_id: string;
  season: number;
  period: string;
  full_order: boolean;
  baseline?: { position_mae?: number; normalized_nll?: number } | null;
  learned?: { position_mae?: number; normalized_nll?: number } | null;
};

export function getEvaluationTrends(): TargetTrend[] {
  if (cachedTrends) return cachedTrends;
  const site = getSiteData();
  if (site.evaluation.status !== 'evaluated' || process.env.APEX_SITE_DATA_PATH) {
    cachedTrends = [];
    return cachedTrends;
  }
  const results: TargetTrend[] = [];
  for (const target of ['qualifying', 'race'] as const) {
    const reportPath = resolve(process.cwd(), `../site-data/evaluation-reports/${target}.json`);
    if (!existsSync(reportPath)) continue;
    const raw = JSON.parse(readFileSync(reportPath, 'utf8')) as {
      promotion_passed?: boolean;
      events?: RawReportEvent[];
    };
    const points: RoundTrendPoint[] = [];
    for (const item of raw.events ?? []) {
      if (item.period !== 'locked_2025' && item.period !== 'separate_2026') continue;
      if (!item.full_order || (!item.baseline && !item.learned)) continue;
      const round = Number(item.event_id.split('-')[1] ?? 0);
      points.push({
        eventId: item.event_id,
        season: item.season,
        round,
        baselineMae: typeof item.baseline?.position_mae === 'number' ? item.baseline.position_mae : null,
        learnedMae: typeof item.learned?.position_mae === 'number' ? item.learned.position_mae : null,
        baselineLoss: typeof item.baseline?.normalized_nll === 'number' ? item.baseline.normalized_nll : null,
        learnedLoss: typeof item.learned?.normalized_nll === 'number' ? item.learned.normalized_nll : null,
      });
    }
    points.sort((a, b) => a.season - b.season || a.round - b.round);
    if (points.length >= 2) {
      results.push({ target, promoted: Boolean(raw.promotion_passed), points });
    }
  }
  cachedTrends = results;
  return results;
}
