import express from 'express';
import path from 'path';
import fs from 'fs';
import { fileURLToPath } from 'url';
import { GoogleGenAI, Modality } from '@google/genai';
import dotenv from 'dotenv';
import { buildRealtorSummaryPrompt } from './prompt_templates/realtorSummaryPrompt';

dotenv.config();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = 3000;
const TTS_MODEL = 'gemini-3.8-flash-tts';
const ALLOWED_VOICES = new Set(['Puck', 'Charon', 'Kore', 'Fenrir', 'Zephyr']);
const MAX_TTS_TEXT_LENGTH = 1500;
const ALLOWED_PROPERTY_TYPES = new Set([
  'Single Family', 'Townhome', 'Condominium', 'Victorian', 'Modern Loft', 'Home',
]);
const ALLOWED_HOTSPOT_CATEGORIES = new Set([
  'Home Base', 'Top School', 'Transit Link', 'Artisan Hub', 'Nature & Park', 'Dining & Vibe', 'Hotspot',
  'home', 'school', 'transit', 'cafe', 'park', 'grocery', 'dining', 'gym',
]);
const ALLOWED_REALTOR_NAMES = new Set([
  'Mariana Vance', 'Alistair Sterling', 'Camille Delacroix', 'Chloe Davenport',
  'Claire Montgomery', 'David Chen', 'Derek Lindstrom', 'Eleanor Bennett',
  'Elena Rostova', 'Julian Montgomery', 'Julian Vance', 'Kenji Takahashi',
  'Luciana Prado', 'Marcelo Siqueira', 'Marcus Lindqvist', 'Marcus Sterling',
  'Maya Chen', 'Sarah Chen, CRS', 'Travis Sterling', 'Wyatt Sterling',
]);
const ALLOWED_REALTOR_AGENCIES = new Set([
  'Compass Real Estate', 'Austin Urban Real Estate Group', 'Brown Harris Stevens Brooklyn',
  'Compass San Francisco', 'Compass West Village', 'Daniel Féau Marais & Rive Gauche',
  'Douglas Elliman', 'Knight Frank Mayfair & Notting Hill', 'Metropolitan Luxury Properties',
  'Moreland Properties Austin', 'Prado & Associados Imóveis Nobres', 'Savills East London',
  'Siqueira Prime Realty SP', 'Sotheby’s International Realty NYC',
  'Sotheby’s International Realty SF', 'Tokyo Mori Living & Global',
  'Vanguard Properties', 'Windermere Real Estate Seattle',
]);
const DYNAMIC_AGENCY_SUFFIX = ' Relocation Specialists';
const DYNAMIC_AGENCY_RE = /^[\p{L}\p{M}0-9 .,'’&-]{1,80} Relocation Specialists$/u;
const PRICE_STR_RE = /^[\p{Sc}A-Z0-9,.\s/+-]{1,40}$/iu;

const BLOCKED_BODY_KEYS = new Set([
  '__proto__', 'constructor', 'prototype',
  'httpOptions', 'http_options', 'abortSignal', 'abort_signal',
  'cachedContent', 'cached_content', 'fileSearch', 'file_search',
  'fileSearchStoreNames', 'file_search_store_names', 'corpora',
  'previous_interaction_id', 'previousInteractionId',
  'environment', 'environment_id', 'environmentId',
  'fileData', 'file_data',
]);

function stripHttpOptions(value: unknown): void {
  if (!value || typeof value !== 'object') return;
  if (Array.isArray(value)) {
    for (const item of value) stripHttpOptions(item);
    return;
  }
  const obj = value as Record<string, unknown>;
  for (const key of Object.keys(obj)) {
    if (BLOCKED_BODY_KEYS.has(key)) {
      delete obj[key];
    } else {
      stripHttpOptions(obj[key]);
    }
  }
}

function isProductionRuntime(): boolean {
  if (process.env.VITE_DEV === 'true' && process.env.NODE_ENV === 'development') {
    return false;
  }
  return Boolean(
    process.env.K_SERVICE ||
    process.env.APP_URL ||
    process.env.NODE_ENV === 'production'
  );
}

class ValidationError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ValidationError';
  }
}

function isPlainObject(val: unknown): val is Record<string, unknown> {
  return Boolean(val) && typeof val === 'object' && !Array.isArray(val);
}

function sanitizeOptionalString(val: unknown, maxLen: number, fieldName: string): string | undefined {
  if (val === undefined || val === null) return undefined;
  if (typeof val !== 'string') {
    throw new ValidationError(`${fieldName} must be a string`);
  }
  if (/[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]/.test(val)) {
    throw new ValidationError(`${fieldName} contains invalid control characters`);
  }
  const cleaned = val.replace(/\s+/g, ' ').replace(/[<>]/g, '').trim();
  if (cleaned.length > maxLen) {
    throw new ValidationError(`${fieldName} must be at most ${maxLen} characters`);
  }
  return cleaned || undefined;
}

function sanitizeRequiredString(val: unknown, maxLen: number, fieldName: string): string {
  const cleaned = sanitizeOptionalString(val, maxLen, fieldName);
  if (!cleaned) {
    throw new ValidationError(`${fieldName} is required`);
  }
  return cleaned;
}

const MAX_COMMUTE_MINUTES = 10080;

function sanitizeClampedOptionalNumber(
  val: unknown,
  min: number,
  max: number,
  fieldName: string,
  rejectBelowMin = true
): number | undefined {
  if (val === undefined || val === null) return undefined;
  if (typeof val !== 'number' || !Number.isFinite(val)) {
    throw new ValidationError(`${fieldName} must be a finite number`);
  }
  if (rejectBelowMin && val < min) {
    throw new ValidationError(`${fieldName} must be at least ${min}`);
  }
  return Math.max(min, Math.min(max, val));
}

function sanitizeOptionalNumber(val: unknown, min: number, max: number, fieldName: string): number | undefined {
  if (val === undefined || val === null) return undefined;
  if (typeof val !== 'number' || !Number.isFinite(val) || val < min || val > max) {
    throw new ValidationError(`${fieldName} must be a finite number between ${min} and ${max}`);
  }
  return val;
}

function validateVoice(voiceName: unknown, fallback: string): string {
  if (voiceName === undefined || voiceName === null || voiceName === '') {
    return fallback;
  }
  if (typeof voiceName !== 'string' || !ALLOWED_VOICES.has(voiceName)) {
    throw new ValidationError('Unsupported voiceName');
  }
  return voiceName;
}

function sanitizeTtsInputText(raw: unknown): string {
  if (typeof raw !== 'string') {
    throw new ValidationError('Text prompt is required for TTS');
  }
  if (/[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]/.test(raw)) {
    throw new ValidationError('Text prompt contains invalid control characters');
  }
  if (raw.trim().length > MAX_TTS_TEXT_LENGTH) {
    throw new ValidationError(`Text prompt must be at most ${MAX_TTS_TEXT_LENGTH} characters`);
  }
  // Strip URLs, inline angle-bracket vocal/HTML tags, and bracketed stage directives.
  const cleaned = raw
    .replace(/https?:\/\/\S+/gi, '')
    .replace(/<[^>]{0,200}>/g, ' ')
    .replace(/\[[^\]]{0,200}\]/g, ' ')
    .replace(/[<>]/g, '')
    .replace(/\s+/g, ' ')
    .trim();
  if (!cleaned) {
    throw new ValidationError('Text prompt is required for TTS');
  }
  return cleaned;
}

function validateRealtorSummaryPayload(body: unknown) {
  if (!isPlainObject(body)) {
    throw new ValidationError('Request body must be a JSON object');
  }
  const rawCandidate = body.candidate;
  if (!isPlainObject(rawCandidate)) {
    throw new ValidationError('Candidate home data is required and must be an object');
  }
  const rawBuyer = body.buyerContext;
  if (rawBuyer !== undefined && rawBuyer !== null && !isPlainObject(rawBuyer)) {
    throw new ValidationError('buyerContext must be an object');
  }

  const title = sanitizeRequiredString(rawCandidate.title, 160, 'candidate.title');
  const address = sanitizeOptionalString(rawCandidate.address, 240, 'candidate.address');
  const neighborhood = sanitizeOptionalString(rawCandidate.neighborhood, 160, 'candidate.neighborhood');

  const rawPropType = sanitizeOptionalString(rawCandidate.propertyType, 80, 'candidate.propertyType');
  if (rawPropType !== undefined && !ALLOWED_PROPERTY_TYPES.has(rawPropType)) {
    throw new ValidationError('candidate.propertyType is not allowed');
  }

  let price: string | number | undefined;
  if (rawCandidate.price !== undefined && rawCandidate.price !== null) {
    if (typeof rawCandidate.price === 'number') {
      price = sanitizeOptionalNumber(rawCandidate.price, 0, 1_000_000_000_000, 'candidate.price');
    } else if (typeof rawCandidate.price === 'string') {
      const p = sanitizeOptionalString(rawCandidate.price, 40, 'candidate.price');
      if (p !== undefined && !PRICE_STR_RE.test(p)) {
        throw new ValidationError('candidate.price has invalid format');
      }
      price = p;
    } else {
      throw new ValidationError('candidate.price must be a number or string');
    }
  }

  const beds = sanitizeOptionalNumber(rawCandidate.beds, 0, 50, 'candidate.beds');
  const baths = sanitizeOptionalNumber(rawCandidate.baths, 0, 50, 'candidate.baths');
  const sqft = sanitizeOptionalNumber(rawCandidate.sqft, 0, 100_000, 'candidate.sqft');
  const vibeLabel = sanitizeOptionalString(rawCandidate.vibeLabel, 120, 'candidate.vibeLabel');
  const vibeNarrative = sanitizeOptionalString(rawCandidate.vibeNarrative, 1000, 'candidate.vibeNarrative');

  let vibeTags: string[] | undefined;
  if (rawCandidate.vibeTags !== undefined && rawCandidate.vibeTags !== null) {
    if (!Array.isArray(rawCandidate.vibeTags) || rawCandidate.vibeTags.length > 12) {
      throw new ValidationError('candidate.vibeTags must be an array of at most 12 strings');
    }
    vibeTags = rawCandidate.vibeTags
      .map((t, i) => sanitizeOptionalString(t, 60, `candidate.vibeTags[${i}]`))
      .filter((t): t is string => Boolean(t));
  }

  const rawRealtorName = sanitizeOptionalString(rawCandidate.realtorName, 80, 'candidate.realtorName');
  if (rawRealtorName !== undefined && !ALLOWED_REALTOR_NAMES.has(rawRealtorName)) {
    throw new ValidationError('candidate.realtorName is not allowed');
  }
  const realtorName = rawRealtorName || 'Mariana Vance';

  const rawRealtorAgency = sanitizeOptionalString(rawCandidate.realtorAgency, 200, 'candidate.realtorAgency');
  let realtorAgency = 'Compass Real Estate';
  if (rawRealtorAgency !== undefined) {
    if (ALLOWED_REALTOR_AGENCIES.has(rawRealtorAgency)) {
      realtorAgency = rawRealtorAgency;
    } else if (rawRealtorAgency.endsWith(DYNAMIC_AGENCY_SUFFIX)) {
      const rawCityPrefix = rawRealtorAgency.slice(0, -DYNAMIC_AGENCY_SUFFIX.length);
      const safeCityPrefix = rawCityPrefix
        .replace(/[^\p{L}\p{M}0-9 .,'’&-]+/gu, ' ')
        .replace(/\s+/g, ' ')
        .trim()
        .slice(0, 80)
        .trim();
      const normalized = `${safeCityPrefix}${DYNAMIC_AGENCY_SUFFIX}`;
      if (!safeCityPrefix || !DYNAMIC_AGENCY_RE.test(normalized)) {
        throw new ValidationError('candidate.realtorAgency is not allowed');
      }
      realtorAgency = normalized;
    } else {
      throw new ValidationError('candidate.realtorAgency is not allowed');
    }
  }

  const validatePartner = (raw: unknown, label: string) => {
    if (raw === undefined || raw === null) return undefined;
    if (!isPlainObject(raw)) {
      throw new ValidationError(`${label} must be an object`);
    }
    return {
      workplaceLabel: sanitizeOptionalString(raw.workplaceLabel, 120, `${label}.workplaceLabel`),
      destinationName: sanitizeOptionalString(raw.destinationName, 120, `${label}.destinationName`),
      driveMinutes: sanitizeClampedOptionalNumber(raw.driveMinutes, 0, MAX_COMMUTE_MINUTES, `${label}.driveMinutes`, true),
      transitMinutes: sanitizeClampedOptionalNumber(raw.transitMinutes, 0, MAX_COMMUTE_MINUTES, `${label}.transitMinutes`, true),
      deltaMinutesVsCurrent: sanitizeClampedOptionalNumber(raw.deltaMinutesVsCurrent, -MAX_COMMUTE_MINUTES, MAX_COMMUTE_MINUTES, `${label}.deltaMinutesVsCurrent`, false),
    };
  };

  let dualCommute;
  if (rawCandidate.dualCommute !== undefined && rawCandidate.dualCommute !== null) {
    if (!isPlainObject(rawCandidate.dualCommute)) {
      throw new ValidationError('candidate.dualCommute must be an object');
    }
    dualCommute = {
      partner1: validatePartner(rawCandidate.dualCommute.partner1, 'candidate.dualCommute.partner1'),
      partner2: validatePartner(rawCandidate.dualCommute.partner2, 'candidate.dualCommute.partner2'),
      summaryText: sanitizeOptionalString(rawCandidate.dualCommute.summaryText, 240, 'candidate.dualCommute.summaryText'),
      totalDailySavingsMinutes: sanitizeClampedOptionalNumber(rawCandidate.dualCommute.totalDailySavingsMinutes, 0, MAX_COMMUTE_MINUTES, 'candidate.dualCommute.totalDailySavingsMinutes', true),
    };
  }

  let hotspots;
  if (rawCandidate.hotspots !== undefined && rawCandidate.hotspots !== null) {
    if (!Array.isArray(rawCandidate.hotspots) || rawCandidate.hotspots.length > 6) {
      throw new ValidationError('candidate.hotspots must be an array of at most 6 items');
    }
    hotspots = rawCandidate.hotspots.map((h, i) => {
      if (!isPlainObject(h)) {
        throw new ValidationError(`candidate.hotspots[${i}] must be an object`);
      }
      const cat = sanitizeOptionalString(h.category, 60, `candidate.hotspots[${i}].category`);
      if (cat !== undefined && !ALLOWED_HOTSPOT_CATEGORIES.has(cat)) {
        throw new ValidationError(`candidate.hotspots[${i}].category is not allowed`);
      }
      return {
        title: sanitizeRequiredString(h.title, 120, `candidate.hotspots[${i}].title`),
        category: cat,
        walkMinutes: sanitizeClampedOptionalNumber(h.walkMinutes, 0, MAX_COMMUTE_MINUTES, `candidate.hotspots[${i}].walkMinutes`, true),
      };
    });
  }

  const buyerContext = isPlainObject(rawBuyer)
    ? {
        relocatingFrom: sanitizeOptionalString(rawBuyer.relocatingFrom, 160, 'buyerContext.relocatingFrom'),
        partner1Workplace: sanitizeOptionalString(rawBuyer.partner1Workplace, 120, 'buyerContext.partner1Workplace'),
        partner2Workplace: sanitizeOptionalString(rawBuyer.partner2Workplace, 120, 'buyerContext.partner2Workplace'),
      }
    : undefined;

  const selectedVoice = validateVoice(
    body.voiceName,
    realtorName.toLowerCase().includes('mariana') ? 'Kore' : 'Puck'
  );

  return {
    candidate: {
      title,
      address,
      neighborhood,
      propertyType: rawPropType,
      beds,
      baths,
      sqft,
      price,
      vibeLabel,
      vibeNarrative,
      vibeTags,
      realtorName,
      realtorAgency,
      dualCommute,
      hotspots,
    },
    buyerContext,
    realtorName,
    realtorAgency,
    selectedVoice,
  };
}

function isAllowedOrigin(req: express.Request): boolean {
  const origin = req.headers.origin;
  const secFetchSite = req.headers['sec-fetch-site'];
  if (!isProductionRuntime()) {
    if (!origin) return true;
    try {
      const u = new URL(origin);
      if (u.hostname === 'localhost' || u.hostname === '127.0.0.1') return true;
      const host = req.headers.host;
      if (host && u.host === host) return true;
    } catch {
      return false;
    }
  }
  if (!origin) {
    return secFetchSite === 'same-origin';
  }
  try {
    const u = new URL(origin);
    if (process.env.APP_URL) {
      try {
        if (u.origin === new URL(process.env.APP_URL).origin) return true;
      } catch {
        // Ignore malformed APP_URL
      }
    }
    if (u.protocol !== 'https:') return false;
    if (u.hostname === 'aistudio.google.com') return true;
    if (/^relocation-matcher-[a-z0-9-]+-853813963450\.[a-z0-9-]+\.run\.app$/.test(u.hostname)) return true;
    return false;
  } catch {
    return false;
  }
}

function createRateLimiter(maxRequests: number, windowMs: number, maxInFlight = 4, maxBuckets = 1000) {
  const buckets = new Map<string, number[]>();
  const inFlight = new Map<string, number>();
  return (req: express.Request, res: express.Response, next: express.NextFunction) => {
    const ip = req.ip || 'unknown';
    const currentInFlight = inFlight.get(ip) || 0;
    if (currentInFlight >= maxInFlight) {
      res.setHeader('Retry-After', '2');
      return res.status(429).json({ error: 'Too many concurrent requests. Please wait and try again.' });
    }
    const now = Date.now();
    const cutoff = now - windowMs;
    const existing = (buckets.get(ip) || []).filter((ts) => ts > cutoff);
    if (existing.length >= maxRequests) {
      const retryAfterSec = Math.max(1, Math.ceil((existing[0] + windowMs - now) / 1000));
      res.setHeader('Retry-After', String(retryAfterSec));
      return res.status(429).json({ error: 'Too many requests. Please try again shortly.' });
    }
    existing.push(now);
    buckets.delete(ip);
    buckets.set(ip, existing);
    while (buckets.size > maxBuckets) {
      const oldestKey = buckets.keys().next().value;
      if (oldestKey === undefined) break;
      buckets.delete(oldestKey);
    }
    inFlight.set(ip, currentInFlight + 1);
    let released = false;
    const release = () => {
      if (released) return;
      released = true;
      const cur = (inFlight.get(ip) || 1) - 1;
      if (cur <= 0) {
        inFlight.delete(ip);
      } else {
        inFlight.set(ip, cur);
      }
    };
    res.once('finish', release);
    res.once('close', release);
    next();
  };
}

// Function to obtain an initialized GoogleGenAI client strictly using GEMINI_API_KEY
function getGenAI(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY?.trim();
  if (!apiKey) {
    throw new Error('GEMINI_API_KEY is not configured in environment variables. Please provide GEMINI_API_KEY.');
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      apiVersion: 'v1beta',
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

function extractRetryAfter(err: any): string {
  const headers = err?.response?.headers || err?.headers;
  let raw: unknown;
  if (headers && typeof headers.get === 'function') {
    raw = headers.get('retry-after');
  } else if (headers && typeof headers === 'object') {
    raw = headers['retry-after'] ?? headers['Retry-After'];
  }
  if (typeof raw === 'string') {
    const trimmed = raw.trim();
    if (/^\d+$/.test(trimmed)) {
      const secs = Math.max(1, Math.min(3600, parseInt(trimmed, 10)));
      return String(secs);
    }
    const parsedDate = Date.parse(trimmed);
    if (Number.isFinite(parsedDate)) {
      const secs = Math.max(1, Math.min(3600, Math.ceil((parsedDate - Date.now()) / 1000)));
      return String(secs);
    }
  } else if (typeof raw === 'number' && Number.isFinite(raw)) {
    return String(Math.max(1, Math.min(3600, Math.ceil(raw))));
  }
  return '30';
}

/**
 * Parses Gemini SDK and API errors to return a friendly, structured response
 */
function parseGeminiError(err: any): { statusCode: number; message: string; retryAfter?: string } {
  const rawStatus =
    typeof err?.status === 'number'
      ? err.status
      : typeof err?.statusCode === 'number'
      ? err.statusCode
      : typeof err?.error?.code === 'number'
      ? err.error.code
      : undefined;
  const errMsg = typeof err?.message === 'string' ? err.message : JSON.stringify(err || '');
  if (
    rawStatus === 401 ||
    errMsg.includes('API_KEY_INVALID') ||
    errMsg.includes('API key not valid') ||
    (errMsg.includes('INVALID_ARGUMENT') && errMsg.includes('API key'))
  ) {
    return {
      statusCode: 401,
      message: 'GEMINI_API_KEY is invalid or expired. Please check your API key in Settings > Secrets.',
    };
  }
  if (
    rawStatus === 403 ||
    errMsg.includes('PERMISSION_DENIED') ||
    errMsg.includes('blocked') ||
    errMsg.includes('ACCESS_TOKEN_SCOPE_INSUFFICIENT')
  ) {
    return {
      statusCode: 401,
      message: 'GEMINI_API_KEY does not have access to the Gemini API. Please check your key in Settings > Secrets.',
    };
  }
  if (
    rawStatus === 429 ||
    errMsg.includes('RESOURCE_EXHAUSTED') ||
    errMsg.includes('Quota') ||
    errMsg.includes('429')
  ) {
    return {
      statusCode: 429,
      message: 'Gemini API quota exceeded. Please try again shortly.',
      retryAfter: extractRetryAfter(err),
    };
  }
  if (rawStatus === 400) {
    return {
      statusCode: 400,
      message: 'Invalid request sent to Gemini API.',
    };
  }
  if (rawStatus === 404) {
    return {
      statusCode: 404,
      message: 'Requested Gemini model or resource was not found.',
    };
  }
  if (rawStatus === 502 || rawStatus === 503 || rawStatus === 504) {
    return {
      statusCode: 500,
      message: 'Gemini service is temporarily unavailable. Please try again shortly.',
    };
  }
  return {
    statusCode: 500,
    message: err?.message || 'Gemini processing failed',
  };
}

/**
 * Wrap raw 16-bit linear PCM at 24kHz mono into a standard WAV audio container
 * Enforces 16-bit word alignment and RIFF chunk padding
 */
function pcmToWav(pcmBuffer: Buffer, sampleRate = 24000, numChannels = 1, bitsPerSample = 16): Buffer {
  const bytesPerSample = (bitsPerSample / 8) * numChannels;
  const alignedSize = pcmBuffer.length - (pcmBuffer.length % bytesPerSample);
  const cleanBuffer = alignedSize === pcmBuffer.length ? pcmBuffer : pcmBuffer.subarray(0, alignedSize);
  const dataSize = cleanBuffer.length;
  const paddingByte = dataSize % 2 !== 0 ? 1 : 0;
  const header = Buffer.alloc(44);

  header.write('RIFF', 0);
  header.writeUInt32LE(36 + dataSize + paddingByte, 4);
  header.write('WAVE', 8);
  header.write('fmt ', 12);
  header.writeUInt32LE(16, 16); // Subchunk1Size
  header.writeUInt16LE(1, 20); // AudioFormat: 1 (PCM)
  header.writeUInt16LE(numChannels, 22);
  header.writeUInt32LE(sampleRate, 24);
  header.writeUInt32LE(sampleRate * bytesPerSample, 28);
  header.writeUInt16LE(bytesPerSample, 32);
  header.writeUInt16LE(bitsPerSample, 34);
  header.write('data', 36);
  header.writeUInt32LE(dataSize, 40);

  return paddingByte > 0
    ? Buffer.concat([header, cleanBuffer, Buffer.from([0])])
    : Buffer.concat([header, cleanBuffer]);
}

async function startServer() {
  const app = express();
  app.set("trust proxy", 2);
  app.use(express.json({ limit: '64kb' }));
  app.use((req, _res, next) => {
    stripHttpOptions(req.body);
    next();
  });

  const geminiRateLimit = createRateLimiter(30, 60_000);
  const requireOrigin: express.RequestHandler = (req, res, next) => {
    if (!isAllowedOrigin(req)) {
      return res.status(401).json({ error: 'Origin not allowed' });
    }
    next();
  };

  // Health check endpoint
  app.get('/api/health', (req, res) => {
    res.json({ status: 'ok' });
  });

  // Client configuration endpoint for Maps API key
  app.get('/api/config', (req, res) => {
    res.json({
      googleMapsApiKey: process.env.VITE_GOOGLE_MAPS_API_KEY || '',
    });
  });

  // Gemini TTS Natural Voice Narration Endpoint
  app.post('/api/gemini/tts', requireOrigin, geminiRateLimit, async (req, res) => {
    try {
      if (!isPlainObject(req.body)) {
        return res.status(400).json({ error: 'Request body must be a JSON object' });
      }
      let trimmedText: string;
      let selectedVoice: string;
      try {
        trimmedText = sanitizeTtsInputText(req.body.text);
        selectedVoice = validateVoice(req.body.voiceName, 'Kore');
      } catch (err: any) {
        return res.status(400).json({ error: err?.message || 'Invalid TTS input' });
      }

      if (!process.env.GEMINI_API_KEY?.trim()) {
        return res.status(401).json({
          error: 'GEMINI_API_KEY is not configured in environment variables. Gemini TTS requires GEMINI_API_KEY.',
        });
      }

      const ai = getGenAI();

      const response = await ai.models.generateContent({
        model: TTS_MODEL,
        contents: [{ role: 'user', parts: [{ text: trimmedText }] }],
        config: {
          responseModalities: [Modality.AUDIO],
          speechConfig: {
            voiceConfig: {
              prebuiltVoiceConfig: { voiceName: selectedVoice },
            },
          },
        },
      });

      let base64Audio: string | undefined;
      let audioMime = 'audio/pcm;rate=24000';

      const parts = response.candidates?.[0]?.content?.parts || [];
      for (const part of parts) {
        if (part.inlineData?.data) {
          base64Audio = part.inlineData.data;
          if (part.inlineData.mimeType) {
            audioMime = part.inlineData.mimeType;
          }
          break;
        }
      }

      if (!base64Audio) {
        throw new Error('No audio content returned from Gemini TTS model');
      }

      const lowerMime = audioMime.toLowerCase();
      let finalAudioUrl: string;
      if (lowerMime.includes('wav') || lowerMime.includes('mp3') || lowerMime.includes('ogg')) {
        finalAudioUrl = `data:${audioMime};base64,${base64Audio}`;
      } else {
        const rawBuffer = Buffer.from(base64Audio, 'base64');
        const wavBuffer = rawBuffer.subarray(0, 4).toString('ascii') === 'RIFF'
          ? rawBuffer
          : pcmToWav(rawBuffer, 24000, 1, 16);
        finalAudioUrl = `data:audio/wav;base64,${wavBuffer.toString('base64')}`;
      }

      res.json({
        audio: finalAudioUrl,
        mimeType: 'audio/wav',
        voice: selectedVoice,
        provider: `Gemini TTS (${TTS_MODEL})`,
      });
    } catch (err: any) {
      const parsed = parseGeminiError(err);
      console.warn(`Gemini TTS notice (${parsed.statusCode}):`, parsed.message);
      if (parsed.statusCode === 429) {
        res.setHeader('Retry-After', parsed.retryAfter || '30');
      }
      res.status(parsed.statusCode).json({
        error: parsed.message,
      });
    }
  });

  // Gemini 3.8 + Gemini TTS: Personalized Realtor Summary & Voice Pitch Endpoint
  app.post('/api/gemini/realtor-summary-tts', requireOrigin, geminiRateLimit, async (req, res) => {
    let validated;
    try {
      validated = validateRealtorSummaryPayload(req.body);
    } catch (err: any) {
      return res.status(400).json({ error: err?.message || 'Invalid request payload' });
    }
    const { candidate, buyerContext, realtorName, realtorAgency, selectedVoice } = validated;

    if (!process.env.GEMINI_API_KEY?.trim()) {
      return res.status(401).json({
        error: 'GEMINI_API_KEY is not configured in environment variables. Gemini TTS and summary generation require GEMINI_API_KEY.',
      });
    }

    const { promptText, systemInstruction } = buildRealtorSummaryPrompt({
      candidate,
      buyerContext,
    });

    try {
      const ai = getGenAI();

      // Step 1: Ask Gemini 3.8 Flash to generate the conversational realtor summary script
      const summaryResponse = await ai.models.generateContent({
        model: 'gemini-3.8-flash',
        contents: promptText,
        config: {
          systemInstruction,
          temperature: 0.7,
        },
      });

      const finishReason = summaryResponse.candidates?.[0]?.finishReason;
      if (
        finishReason === 'SAFETY' ||
        finishReason === 'RECITATION' ||
        finishReason === 'BLOCKLIST' ||
        finishReason === 'PROHIBITED_CONTENT' ||
        finishReason === 'SPII'
      ) {
        return res.status(400).json({ error: 'Unable to generate summary for the provided listing details.' });
      }

      const rawScript = typeof summaryResponse.text === 'string' ? summaryResponse.text : '';
      const generatedScript = rawScript
        .replace(/\[([^\]]+)\]\((?:https?:\/\/|www\.)[^)]+\)/gi, '$1')
        .replace(/https?:\/\/\S+|www\.\S+/gi, '')
        .replace(/<[^>]*>/g, '')
        .replace(/\s+/g, ' ')
        .trim();
      if (!generatedScript) {
        throw new Error('Gemini did not return text for the realtor summary');
      }

      // Step 2: Pass the generated script to Gemini TTS
      const ttsResponse = await ai.models.generateContent({
        model: TTS_MODEL,
        contents: [{ parts: [{ text: generatedScript }] }],
        config: {
          responseModalities: [Modality.AUDIO],
          speechConfig: {
            voiceConfig: {
              prebuiltVoiceConfig: { voiceName: selectedVoice },
            },
          },
        },
      });

      let base64Audio: string | undefined;
      let audioMime = 'audio/pcm;rate=24000';

      const ttsParts = ttsResponse.candidates?.[0]?.content?.parts || [];
      for (const part of ttsParts) {
        if (part.inlineData?.data) {
          base64Audio = part.inlineData.data;
          if (part.inlineData.mimeType) {
            audioMime = part.inlineData.mimeType;
          }
          break;
        }
      }

      if (!base64Audio) {
        throw new Error('Gemini TTS did not return audio data');
      }

      const lowerMime = audioMime.toLowerCase();
      let finalAudioUrl: string;
      if (lowerMime.includes('wav') || lowerMime.includes('mp3') || lowerMime.includes('ogg')) {
        finalAudioUrl = `data:${audioMime};base64,${base64Audio}`;
      } else {
        const rawBuffer = Buffer.from(base64Audio, 'base64');
        const wavBuffer = rawBuffer.subarray(0, 4).toString('ascii') === 'RIFF'
          ? rawBuffer
          : pcmToWav(rawBuffer, 24000, 1, 16);
        finalAudioUrl = `data:audio/wav;base64,${wavBuffer.toString('base64')}`;
      }

      res.json({
        summaryScript: generatedScript,
        audio: finalAudioUrl,
        mimeType: 'audio/wav',
        voice: selectedVoice,
        realtorName,
        realtorAgency,
        modelUsedForScript: 'gemini-3.8-flash',
        modelUsedForTTS: TTS_MODEL,
        dataPassedToTTS: {
          text: generatedScript,
          voiceName: selectedVoice,
        },
        dataPassedToGemini38: {
          candidate,
          buyerContext,
        },
      });
    } catch (err: any) {
      const parsed = parseGeminiError(err);
      console.warn(`Gemini Realtor Summary TTS notice (${parsed.statusCode}):`, parsed.message);
      if (parsed.statusCode === 429) {
        res.setHeader('Retry-After', parsed.retryAfter || '30');
      }
      res.status(parsed.statusCode).json({
        error: parsed.message,
      });
    }
  });

  // Vite middleware in dev or static files in production
  if (!isProductionRuntime()) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(process.cwd(), 'dist');
    app.use(express.static(distPath, { index: false }));
    app.get('*', (req, res) => {
      try {
        let html = fs.readFileSync(path.join(distPath, 'index.html'), 'utf-8');
        const mapsApiKey = process.env.VITE_GOOGLE_MAPS_API_KEY || '';
        html = html.replace(
          '<head>',
          `<head>\n    <script>window.__GOOGLE_MAPS_API_KEY__ = ${JSON.stringify(mapsApiKey)};</script>`
        );
        res.setHeader('Content-Type', 'text/html');
        res.send(html);
      } catch {
        res.sendFile(path.join(distPath, 'index.html'));
      }
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Server running at http://localhost:${PORT}`);
  });
}

startServer();
