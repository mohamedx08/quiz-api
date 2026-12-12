// Quiz generation API for the study app.
// Receives a lecture / sheet (text or file) and returns ready-made quiz questions.
// Uses Google Gemini API (free tier) with a JSON response schema.
//
// Endpoints:
//   GET  /health          -> { ok: true }
//   POST /api/quiz        -> generate questions
//
// POST /api/quiz body (application/json):
//   {
//     "text": "lecture text",                 // one of text / file
//     "file": { "mime": "application/pdf", "base64": "..." },
//     "count": 10,
//     "lang": "ar" | "en",
//     "difficulty": "easy" | "medium" | "hard",
//     "title": "optional title"
//   }
// Header: x-api-key: <APP_KEY>  (only required when APP_KEY env var is set)

const http = require('http');

const PORT = process.env.PORT || 8080;
const GEMINI_API_KEY = process.env.GEMINI_API_KEY || '';
const MODEL = process.env.GEMINI_MODEL || 'gemini-3.5-flash-lite';

// Optional second provider: any OpenAI-compatible endpoint (Groq, Cerebras, OpenRouter...).
// Set AI_PROVIDER=openai plus OPENAI_BASE_URL / OPENAI_MODEL / OPENAI_API_KEY to use it.
const OPENAI_API_KEY = process.env.OPENAI_API_KEY || process.env.GROQ_API_KEY || '';
const OPENAI_BASE_URL = process.env.OPENAI_BASE_URL || 'https://api.groq.com/openai/v1';
const OPENAI_MODEL = process.env.OPENAI_MODEL || 'llama-3.3-70b-versatile';
const OPENAI_FALLBACK_MODEL = process.env.OPENAI_FALLBACK_MODEL || 'openai/gpt-oss-20b';
const CACHE_TTL_DAYS = 7;
const PROVIDER = process.env.AI_PROVIDER || (GEMINI_API_KEY ? 'gemini' : (OPENAI_API_KEY ? 'openai' : 'gemini'));

// Accounts + cross-device sync. Needs DATABASE_URL (Postgres). Endpoints answer 503 until it is set.
const DATABASE_URL = process.env.DATABASE_URL || '';
const TOKEN_SECRET = process.env.TOKEN_SECRET || 'set-TOKEN_SECRET-in-env';
const TOKEN_TTL_MS = 1000 * 60 * 60 * 24 * 180;
const APP_KEY = process.env.APP_KEY || '';
const MAX_BODY = 21 * 1024 * 1024;
const MAX_PDF_BYTES = 15 * 1024 * 1024;

const ALLOWED_MIME = new Set([
  'application/pdf',
  'text/plain',
  'image/png',
  'image/jpeg',
  'image/webp',
  'image/heic',
  'image/heif',
]);

function json(res, code, obj) {
  const body = JSON.stringify(obj);
  res.writeHead(code, {
    'content-type': 'application/json; charset=utf-8',
    'content-length': Buffer.byteLength(body),
    'access-control-allow-origin': '*',
    'access-control-allow-headers': 'content-type, x-api-key, authorization',
    'access-control-allow-methods': 'GET, POST, PUT, DELETE, OPTIONS',
  });
  res.end(body);
}

function readBody(req) {
  return new Promise((resolve, reject) => {
    let size = 0;
    const chunks = [];
    req.on('data', (c) => {
      size += c.length;
      if (size > MAX_BODY) {
        reject(new Error('body_too_large'));
        req.destroy();
        return;
      }
      chunks.push(c);
    });
    req.on('end', () => resolve(Buffer.concat(chunks).toString('utf8')));
    req.on('error', reject);
  });
}

function questionQualityRules(avoid) {
  const lines = [
    'EXAM SHAPE - this is the product, follow it exactly:',
    '- Every question is multiple choice with exactly 4 options and exactly one correct answer.',
    '- Every wrong option must be a mistake a real student makes, never filler. Build them from: two similar things swapped (for example a thermocouple vs a thermoresistance, or one structure vs the structure next to it), the correct relation with a wrong sign, unit or direction, a statement that is true but about a different quantity or structure, and the answer a student gets by skipping one step of the solution.',
    '- Never put one obvious answer between three throwaway options. If you cannot build three real confusions, choose a different question.',
    '- No question may be answerable from its own wording. Never write a stem that states the answer, contains the definition being tested, or rules out every option but one. The student must have to recall the lecture to answer.',
    '- Cover the lecture from start to end, including the small details and the side remarks, and give more questions to the parts the lecture stresses, repeats or works through. Do not spend the set on the first page.',
    '- No trivia (dates, people, page or chapter numbers) and nothing that cannot be answered from this lecture alone. If the lecture does not support a question, that question does not exist.',
    '- No two questions may test the same fact, even with different wording. If a question repeats an earlier one, replace it with a different fact from the lecture.',
    '- "explain" is the teaching part and must be complete: the correct answer in the first few words, then the worked steps that reach it (numbers substituted, not just named), defining each term before using it, with one concrete example, and a last line naming the traps this topic is examined with.',
    '- "why_wrong" is an array with exactly one entry per option in the same order as "options": the correct option gets an empty string, and every wrong option gets one line saying which confusion produced it and why it fails.',
  ];
  if (avoid && avoid.length) {
    lines.push('- These questions already exist for this student. Do not repeat any of them: test the same ideas with new numbers, new wording and new options:');
    lines.push(avoid.map((q, i) => (i + 1) + '. ' + q).join('\n'));
  }
  return lines;
}

function buildPrompt({ count, lang, difficulty, hasFile, topics, avoid }) {
  const langLine =
    lang === 'en'
      ? 'Write every question, option and explanation in English.'
      : lang === 'ar'
      ? 'Write every question, option and explanation in Arabic (Egyptian-friendly Modern Standard Arabic is fine). Keep technical terms in English where that is how they are taught.'
      : 'Write every question, option and explanation in the same language as the source material. If the source is in English, write in English; if it is in Arabic, write in Arabic. Never translate the source language.';
  return [
    'You are a study assistant that turns a lecture or problem sheet into exam-style multiple-choice questions.',
    hasFile
      ? 'The attached document or image is the lecture / sheet. Read it carefully, including formulas, diagrams, tables and worked examples.'
      : 'The lecture / sheet is given below as text.',
    'Create ' + count + ' multiple-choice questions that test real understanding, not trivia.',
    difficulty === 'easy'
      ? 'Difficulty: easy - recall and direct application.'
      : difficulty === 'hard'
      ? 'Difficulty: hard - multi-step problems, edge cases and tricky distractors.'
      : 'Difficulty: medium - understanding and application, like a normal university quiz.',
    'Balance the set: mix theory questions (definitions, concepts, which statement is correct, understanding of the principles) with computational ones that use the numbers, formulas and worked examples in the source.',
    '- If the source has no numbers or formulas, make every question conceptual instead of inventing calculations. Do not turn the quiz into pure arithmetic.',
    '- Keep each question self-contained and unambiguous.',
  ].concat(topicLevelRules(topics)).concat(questionQualityRules(avoid)).concat([
    langLine,
  ]).join('\n');
}

const LEVELS = ['easy', 'medium', 'hard'];

function normTopics(raw) {
  const list = Array.isArray(raw) ? raw : (typeof raw === 'string' ? raw.split(',') : []);
  const out = [];
  list.forEach((t) => {
    const str = String(t || '').trim().slice(0, 60);
    if (str && out.indexOf(str) < 0) out.push(str);
  });
  return out.slice(0, 12);
}

function arrangeOptions(options, answer, whyWrong, doShuffle) {
  const order = options.map((o, i) => i);
  if (doShuffle) {
    for (let i = order.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      const t = order[i];
      order[i] = order[j];
      order[j] = t;
    }
  }
  const out = order.map((i) => options[i]);
  const why = order.map((i) => (i === answer ? '' : String((whyWrong && whyWrong[i]) || '').trim()));
  const pos = order.indexOf(answer);
  return { options: out, answer: pos < 0 ? 0 : pos, why_wrong: why };
}

function topicLevelRules(topics) {
  const rules = [
    '- Every question carries "topic" (2-4 words naming the section or concept it tests, taken from the source, for example "Moments" or "Friction") and "level" (easy, medium or hard).',
  ];
  if (topics && topics.length) {
    rules.push('- The quiz must cover these topics: ' + topics.join(', ') + '. Write at least one question on each of them, and do not add a topic outside this list.');
  }
  return rules;
}

function buildCoverageSingle(textChars, questions, requestedCount, requestedTopics) {
  const byKey = new Map();
  const add = (name) => {
    const display = String(name || '').trim().slice(0, 60);
    if (!display) return null;
    const key = display.toLowerCase();
    if (!byKey.has(key)) byKey.set(key, { topic: display, asked: 0 });
    return byKey.get(key);
  };
  (Array.isArray(requestedTopics) ? requestedTopics : []).forEach(add);
  questions.forEach((q) => {
    const entry = add((q && q.topic) || 'General');
    if (entry) entry.asked += 1;
  });
  const chars = Math.max(0, Number(textChars) || 0);
  const topics = Array.from(byKey.values()).map((t) => ({
    topic: t.topic,
    asked: t.asked,
    material_chars: chars,
    thin: chars > 0 && chars < Math.max(1, t.asked) * 600,
  }));
  const notes = [];
  if (!chars) notes.push('The source was sent as a file, so per-topic material size is not measured.');
  topics.forEach((t) => {
    if (chars > 0 && t.asked === 0) notes.push('No question was written on "' + t.topic + '".');
    else if (t.thin) notes.push('"' + t.topic + '" had only ' + t.material_chars + ' characters of material for ' + t.asked + ' question(s).');
  });
  const returned = questions.length;
  if (returned < requestedCount) {
    notes.push('Asked for ' + requestedCount + ' questions and wrote ' + returned + '; the source did not support more without inventing material.');
  }
  return {
    topics: topics,
    missing: topics.filter((t) => t.asked === 0).map((t) => t.topic),
    requested: requestedCount,
    returned: returned,
    notes: notes,
  };
}

const WHY_STATS = { retries: 0, repaired: 0, gaps: 0 };

const WHY_FIX_SCHEMA = {
  type: 'object',
  properties: {
    fixes: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          id: { type: 'integer' },
          why_wrong: { type: 'array', items: { type: 'string' } },
        },
        required: ['id', 'why_wrong'],
      },
    },
  },
  required: ['fixes'],
};

function whyGaps(q) {
  const why = q.why_wrong || [];
  const out = [];
  q.options.forEach((o, i) => {
    if (i === q.answer) return;
    if (!String(why[i] || '').trim()) out.push(i);
  });
  return out;
}

// One extra call, only for the questions whose wrong options came back without a reason.
// Whatever is still empty afterwards is left empty on purpose: a made-up line teaches nothing.
async function repairWhyWrong(questions, sourceText) {
  const broken = questions.filter((q) => whyGaps(q).length > 0);
  if (!broken.length) return;
  WHY_STATS.retries += 1;
  const list = broken.map((q) => {
    const miss = whyGaps(q);
    return 'ID ' + q.id + '\nQuestion: ' + q.q + '\nOptions: '
      + q.options.map((o, i) => '(' + i + ') ' + o).join(' | ')
      + '\nCorrect option index: ' + q.answer
      + '\nMissing reasons for options: ' + miss.join(', ');
  }).join('\n\n');
  const prompt = [
    'Some multiple-choice questions are missing the reason a wrong option is wrong.',
    'For each question below, write "why_wrong": one entry per option, in the same order as the options.',
    'The correct option gets an empty string. Every wrong option gets one line naming the confusion that produces it and why it fails.',
    'Use only facts from the source. Never write a generic line like "this option is incorrect": if you cannot say which confusion it is, leave that entry empty.',
    '',
    list,
  ].join('\n');
  try {
    const gen = await generateQuiz(prompt, sourceText || '', [{ text: prompt }], WHY_FIX_SCHEMA);
    const fixes = gen.data && Array.isArray(gen.data.fixes) ? gen.data.fixes : [];
    fixes.forEach((fix) => {
      const target = questions.find((q) => q.id === Number(fix.id));
      if (!target || !Array.isArray(fix.why_wrong)) return;
      const why = target.why_wrong || target.options.map(() => '');
      target.options.forEach((o, i) => {
        if (i === target.answer) { why[i] = ''; return; }
        const next = String(fix.why_wrong[i] || '').trim();
        if (next && !String(why[i] || '').trim()) { why[i] = next; WHY_STATS.repaired += 1; }
      });
      target.why_wrong = why;
    });
  } catch (e) {
    // keep the empty entries rather than inventing text
  }
  questions.forEach((q) => { WHY_STATS.gaps += whyGaps(q).length; });
}

const RESPONSE_SCHEMA = {
  type: 'object',
  properties: {
    title: { type: 'string' },
    questions: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          q: { type: 'string' },
          options: { type: 'array', items: { type: 'string' } },
          answer: { type: 'integer' },
          explain: { type: 'string' },
          why_wrong: { type: 'array', items: { type: 'string' } },
          topic: { type: 'string' },
          level: { type: 'string', enum: ['easy', 'medium', 'hard'] },
        },
        required: ['q', 'options', 'answer', 'explain', 'why_wrong', 'topic', 'level'],
      },
    },
  },
  required: ['title', 'questions'],
};

// The sheet variant: each question says whether it came from the sheet or the AI,
// and may carry a small figure description the app draws itself.
const SHEET_SCHEMA = {
  type: 'object',
  properties: {
    questions: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          q: { type: 'string' },
          options: { type: 'array', items: { type: 'string' } },
          answer: { type: 'integer' },
          explain: { type: 'string' },
          why_wrong: { type: 'array', items: { type: 'string' } },
          topic: { type: 'string' },
          level: { type: 'string', enum: ['easy', 'medium', 'hard'] },
          source: { type: 'string', enum: ['sheet', 'ai'] },
          figure: {
            type: 'object',
            properties: {
              type: { type: 'string', enum: ['axes', 'flow', 'cycle', 'tree', 'layers', 'labeled', 'table'] },
              title: { type: 'string' },
              labels: { type: 'array', items: { type: 'string' } },
            },
          },
        },
        required: ['q', 'options', 'answer', 'explain', 'why_wrong', 'topic', 'level', 'source'],
      },
    },
  },
  required: ['questions'],
};


// Retry rate limits (429) after 3s and 8s, and provider overload (503/504) after 700ms and 1800ms.
async function withRetry(fn) {
  let lastErr;
  for (let attempt = 0; attempt <= 2; attempt++) {
    try {
      return await fn();
    } catch (e) {
      lastErr = e;
      const msg = String((e && e.message) || '');
      const isRateLimited = msg === 'provider_429' || msg === 'gemini_429';
      const isBusy = msg === 'gemini_503' || msg === 'gemini_504' || msg === 'provider_503' || msg === 'provider_504';
      if ((!isRateLimited && !isBusy) || attempt === 2) break;
      await new Promise((r) => setTimeout(r, isRateLimited ? [3000, 8000][attempt] : [700, 1800][attempt]));
    }
  }
  throw lastErr;
}

function isRateLimitError(e) {
  const msg = String((e && e.message) || '');
  return msg === 'provider_429' || msg === 'gemini_429';
}

// Some provider errors are transient: a JSON validation hiccup is worth one retry.
function isRetryableError(e) {
  if (isRateLimitError(e)) return true;
  const msg = String((e && e.message) || '');
  const detail = String((e && e.detail) || '');
  if (msg === 'provider_400' && detail.indexOf('json_validate_failed') >= 0) return true;
  return false;
}


// One JSON answer from Gemini, same shape as callOpenAIJson.
async function callGeminiJson(system, userPrompt, opts) {
  const options = opts || {};
  const timeoutMs = options.timeoutMs || 15000;
  const temperature = options.temperature == null ? 0.2 : options.temperature;
  const url = 'https://generativelanguage.googleapis.com/v1beta/models/' + encodeURIComponent(MODEL) + ':generateContent';
  const ac = new AbortController();
  const timer = setTimeout(() => ac.abort(), timeoutMs);
  try {
    const r = await fetch(url, {
      method: 'POST',
      headers: { 'content-type': 'application/json', 'x-goog-api-key': GEMINI_API_KEY },
      body: JSON.stringify({
        systemInstruction: { parts: [{ text: system }] },
        contents: [{ role: 'user', parts: [{ text: userPrompt }] }],
        generationConfig: {
          temperature: temperature,
          responseMimeType: 'application/json',
          maxOutputTokens: 2048,
        },
      }),
      signal: ac.signal,
    });
    const text = await r.text();
    if (!r.ok) {
      const err = new Error('gemini_' + r.status);
      err.detail = text.slice(0, 400);
      throw err;
    }
    const data = JSON.parse(text);
    const cand = (data.candidates || [])[0];
    const out = cand && cand.content && cand.content.parts ? cand.content.parts.map((x) => x.text || '').join('') : '';
    if (!out) throw new Error('empty_response');
    return JSON.parse(String(out).replace(/```json|```/g, '').trim());
  } finally {
    clearTimeout(timer);
  }
}

// Gemini first, Groq when Gemini is missing, rate limited or broken. Returns { data, via }.
async function callAIJson(system, userPrompt, opts) {
  if (GEMINI_API_KEY) {
    try {
      const data = await withRetry(() => callGeminiJson(system, userPrompt, opts));
      return { data: data, via: 'gemini' };
    } catch (e) {
      if (!OPENAI_API_KEY) throw e;
    }
  }
  const data = await callOpenAIJson(system, userPrompt, opts);
  return { data: data, via: 'groq' };
}

// One JSON answer from the model with a hard timeout, the same retry ladder and fallback model.
async function callOpenAIJson(system, userPrompt, opts) {
  const options = opts || {};
  const timeoutMs = options.timeoutMs || 15000;
  const temperature = options.temperature == null ? 0.2 : options.temperature;
  const attempts = [
    { model: OPENAI_MODEL, delay: 0 },
    { model: OPENAI_MODEL, delay: 3000 },
    { model: OPENAI_FALLBACK_MODEL, delay: 0 },
  ];
  let lastErr;
  for (const a of attempts) {
    if (a.delay) await new Promise((r) => setTimeout(r, a.delay));
    const ac = new AbortController();
    const timer = setTimeout(() => ac.abort(), timeoutMs);
    try {
      const r = await fetch(OPENAI_BASE_URL.replace(/\/$/, '') + '/chat/completions', {
        method: 'POST',
        headers: { 'content-type': 'application/json', authorization: 'Bearer ' + OPENAI_API_KEY },
        body: JSON.stringify({
          model: a.model,
          temperature: temperature,
          response_format: { type: 'json_object' },
          messages: [
            { role: 'system', content: system },
            { role: 'user', content: userPrompt },
          ],
        }),
        signal: ac.signal,
      });
      const text = await r.text();
      if (!r.ok) {
        const err = new Error('provider_' + r.status);
        err.detail = text.slice(0, 400);
        throw err;
      }
      const data = JSON.parse(text);
      const out = data && data.choices && data.choices[0] && data.choices[0].message ? data.choices[0].message.content : '';
      if (!out) throw new Error('empty_response');
      return JSON.parse(String(out).replace(/```json|```/g, '').trim());
    } catch (e) {
      lastErr = e;
      if (!isRetryableError(e)) throw e;
    } finally {
      clearTimeout(timer);
    }
  }
  throw lastErr;
}

// Simple per-user throttle for the AI routes: one call per user per window.
const aiHits = new Map();
function aiThrottle(userId, key, windowMs, max) {
  const k = key + ':' + userId;
  const now = Date.now();
  if (aiHits.size > 5000) aiHits.clear();
  const hits = (aiHits.get(k) || []).filter((t) => now - t < windowMs);
  if (hits.length >= max) {
    aiHits.set(k, hits);
    return Math.max(1, Math.ceil((windowMs - (now - hits[0])) / 1000));
  }
  hits.push(now);
  aiHits.set(k, hits);
  return 0;
}

// Try the primary model, then the fallback model when the primary is rate limited.
async function generateOpenAI(prompt, sourceText) {
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const attempts = [
    { model: OPENAI_MODEL, delay: 0 },
    { model: OPENAI_MODEL, delay: 3000 },
    { model: OPENAI_FALLBACK_MODEL, delay: 0 },
    { model: OPENAI_FALLBACK_MODEL, delay: 8000 },
  ];
  let lastErr;
  for (const a of attempts) {
    if (a.delay) await sleep(a.delay);
    try {
      return await callOpenAI(prompt, sourceText, a.model);
    } catch (e) {
      lastErr = e;
      if (!isRetryableError(e)) throw e;
    }
  }
  throw lastErr;
}

// Quiz generation: Gemini first, Groq when Gemini is missing or fails. Returns { data, via }.
async function generateQuiz(prompt, sourceText, parts, schemaOverride) {
  if (GEMINI_API_KEY) {
    try {
      const data = await withRetry(() => callGemini(parts, schemaOverride));
      return { data: data, via: 'gemini' };
    } catch (e) {
      if (!OPENAI_API_KEY) throw e;
    }
  }
  const data = await generateOpenAI(prompt, sourceText);
  return { data: data, via: 'groq' };
}

// ---------- quiz cache (7 days, shared across devices) ----------
const memoryCache = new Map();

function cacheKey(text, lang, count, difficulty) {
  const crypto = require('crypto');
  return crypto.createHash('sha256').update(lang + '|' + count + '|' + difficulty + '|' + text).digest('hex');
}

async function cacheGet(key) {
  try {
    if (DATABASE_URL) {
      await ensureSchema();
      const r = await db().query(
        "SELECT payload FROM quiz_cache WHERE key = $1 AND created_at > now() - interval '" + CACHE_TTL_DAYS + " days'",
        [key]
      );
      if (r.rows.length) return r.rows[0].payload;
      return null;
    }
    const hit = memoryCache.get(key);
    if (hit && Date.now() - hit.at < CACHE_TTL_DAYS * 86400000) return hit.payload;
    return null;
  } catch (e) {
    return null;
  }
}

async function cacheSet(key, payload) {
  try {
    if (DATABASE_URL) {
      await ensureSchema();
      await db().query(
        'INSERT INTO quiz_cache (key, payload) VALUES ($1, $2::jsonb) ON CONFLICT (key) DO UPDATE SET payload = $2::jsonb, created_at = now()',
        [key, JSON.stringify(payload)]
      );
      return;
    }
    memoryCache.set(key, { payload: payload, at: Date.now() });
  } catch (e) {
    // cache is best effort
  }
}

async function callGemini(parts, schemaOverride) {
  const url = 'https://generativelanguage.googleapis.com/v1beta/models/' + encodeURIComponent(MODEL) + ':generateContent';
  const payload = {
    contents: [{ role: 'user', parts: parts }],
    generationConfig: {
      temperature: 0.7,
      responseMimeType: 'application/json',
      responseSchema: schemaOverride || RESPONSE_SCHEMA,
      maxOutputTokens: 8192,
    },
  };
  const ac = new AbortController();
  const timer = setTimeout(() => ac.abort(), 120000);
  try {
    const r = await fetch(url, {
      method: 'POST',
      headers: { 'content-type': 'application/json', 'x-goog-api-key': GEMINI_API_KEY },
      body: JSON.stringify(payload),
      signal: ac.signal,
    });
    const text = await r.text();
    if (!r.ok) {
      const err = new Error('gemini_' + r.status);
      err.detail = text.slice(0, 800);
      throw err;
    }
    const data = JSON.parse(text);
    const cand = (data.candidates || [])[0];
    const out = cand && cand.content && cand.content.parts
      ? cand.content.parts.map((p) => p.text || '').join('')
      : '';
    if (!out) {
      const err = new Error('empty_response');
      err.detail = JSON.stringify(data).slice(0, 800);
      throw err;
    }
    const parsed = JSON.parse(out);
    if (!Array.isArray(parsed.questions)) throw new Error('bad_shape');
    return parsed;
  } finally {
    clearTimeout(timer);
  }
}

async function callOpenAI(prompt, sourceText, modelOverride) {
  const url = OPENAI_BASE_URL.replace(/\/$/, '') + '/chat/completions';
  const payload = {
    model: modelOverride || OPENAI_MODEL,
    temperature: 0.7,
    response_format: { type: 'json_object' },
    messages: [
      { role: 'system', content: 'You write quiz questions and reply with JSON only.' },
      { role: 'user', content: prompt + '\n\nReply with JSON: {"title": string, "questions": [{"q": string, "options": [4 strings], "answer": number, "explain": string, "why_wrong": [4 strings, empty string for the correct option], "topic": string, "level": "easy"|"medium"|"hard"}]}\n\n--- SOURCE START ---\n' + sourceText.slice(0, 60000) + '\n--- SOURCE END ---' },
    ],
  };
  const ac = new AbortController();
  const timer = setTimeout(() => ac.abort(), 120000);
  try {
    const r = await fetch(url, {
      method: 'POST',
      headers: { 'content-type': 'application/json', authorization: 'Bearer ' + OPENAI_API_KEY },
      body: JSON.stringify(payload),
      signal: ac.signal,
    });
    const text = await r.text();
    if (!r.ok) {
      const err = new Error('provider_' + r.status);
      err.detail = text.slice(0, 800);
      throw err;
    }
    const data = JSON.parse(text);
    const out = data.choices && data.choices[0] && data.choices[0].message ? data.choices[0].message.content : '';
    if (!out) {
      const err = new Error('empty_response');
      err.detail = JSON.stringify(data).slice(0, 800);
      throw err;
    }
    const parsed = JSON.parse(out);
    if (!Array.isArray(parsed.questions)) throw new Error('bad_shape');
    return parsed;
  } finally {
    clearTimeout(timer);
  }
}




// The Mistake Detector reads handwritten working from a photo, with the same key and model as /api/ask.
const VISION_LABELS = ['wrong_principle', 'wrong_component', 'missing_effect', 'wrong_sign_or_direction', 'unit_error', 'arithmetic_error', 'correct', 'unreadable'];
const VISION_PROMPT = 'You are looking at a photo of a student\'s handwritten working for a problem. '
  + 'Read the writing, then answer in exactly this shape, nothing else:\n'
  + 'STEPS: the steps you can read, quoted briefly, one per line\n'
  + 'VERDICT: right | wrong | unreadable\n'
  + 'LABEL: exactly one of ' + VISION_LABELS.join(', ') + '\n'
  + 'WHY: one short line, in plain words, that teaches the student what went wrong\n'
  + 'How to pick the label: wrong_principle = a wrong law or method (for example treating a two-force member as a general member); '
  + 'wrong_component = a force resolved or used along the wrong axis or angle; missing_effect = a load, a moment arm or a reaction left out; '
  + 'wrong_sign_or_direction = a sign or a direction is wrong; unit_error = a wrong or missing unit; '
  + 'arithmetic_error = the method is right and the arithmetic is wrong; correct = the working and the final answer are right; '
  + 'unreadable = the handwriting cannot be read.\n'
  + 'Rules: rounding differences under 1% are NOT mistakes, and a rounded intermediate value is correct working. '
  + 'A student who writes 0.327 instead of 0.3268 is not wrong. The order of factors in a multiplication is not a mistake either: '
  + '1/2(3x4) is the same as 1/2(4x3), and a dimension written in a different order is still correct. '
  + 'Only flag a real error: a wrong principle, a wrong component, a missing effect, a wrong sign or direction, a wrong unit, or wrong arithmetic. '
  + 'Decide silently first: do NOT think out loud, do NOT re-check inside the answer, and do not write any sentence outside the four lines. '
  + 'Answer in English.';
const VISION_MIMES = ['image/jpeg', 'image/png', 'image/webp', 'image/heic', 'image/heif'];
const VISION_MAX_BASE64 = 12 * 1024 * 1024;

const VISION_SHEET_PROMPT = 'You are marking a photo of a student\'s handwritten sheet of problems. '
  + 'For each question listed below, find his working and final answer in the photo and fill one object. '
  + 'wrote: quote briefly what he wrote for that question. verdict: right | wrong | unreadable. '
  + 'label: exactly one of ' + VISION_LABELS.join(', ') + '. '
  + 'why: one short line in plain words that teaches him what went wrong; empty when it is right. '
  + 'Rules: rounding differences under 1% are not mistakes, a rounded intermediate value is correct working, '
  + 'and the order of factors in a multiplication is not a mistake (1/2(3x4) is the same as 1/2(4x3)). '
  + 'Only flag a real error: a wrong principle, a wrong component, a missing effect, a wrong sign or direction, a wrong unit, or wrong arithmetic. '
  + 'If a question is not visible in the photo, set verdict unreadable and label unreadable. Answer in English.';
const VISION_SHEET_SCHEMA = {
  type: 'object',
  properties: {
    questions: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          number: { type: 'integer' },
          wrote: { type: 'string' },
          verdict: { type: 'string', enum: ['right', 'wrong', 'unreadable'] },
          label: { type: 'string', enum: VISION_LABELS },
          why: { type: 'string' },
        },
        required: ['number', 'verdict', 'label'],
      },
    },
  },
  required: ['questions'],
};

// One image call. Throws with .status/.detail on a provider error.
async function visionGenerate(img, mime, prompt, schema) {
  const ac = new AbortController();
  const timer = setTimeout(() => ac.abort(), 45000);
  try {
    const generationConfig = { temperature: 0, maxOutputTokens: schema ? 4096 : 1024 };
    if (schema) {
      generationConfig.responseMimeType = 'application/json';
      generationConfig.responseSchema = schema;
    }
    const r = await fetch('https://generativelanguage.googleapis.com/v1beta/models/'
      + encodeURIComponent(MODEL) + ':generateContent', {
      method: 'POST',
      headers: { 'content-type': 'application/json', 'x-goog-api-key': GEMINI_API_KEY },
      body: JSON.stringify({
        contents: [{ role: 'user', parts: [{ text: prompt }, { inline_data: { mime_type: mime, data: img } }] }],
        generationConfig: generationConfig,
      }),
      signal: ac.signal,
    });
    const raw = await r.text();
    if (!r.ok) {
      const err = new Error('gemini_' + r.status);
      err.status = r.status;
      err.detail = raw.slice(0, 2000);
      throw err;
    }
    const data = JSON.parse(raw);
    const cand = (data.candidates || [])[0];
    const text = cand && cand.content && cand.content.parts
      ? cand.content.parts.map((x) => x.text || '').join('')
      : '';
    return { text: text, finish: (cand && cand.finishReason) || null };
  } finally {
    clearTimeout(timer);
  }
}

function parseVisionText(text) {
  const verdictLine = (text.match(/^\s*VERDICT:\s*(right|wrong|unreadable)/im) || [])[1] || null;
  const labelRaw = (text.match(/^\s*LABEL:\s*([a-z_]+)/im) || [])[1] || null;
  const label = labelRaw && VISION_LABELS.indexOf(labelRaw) >= 0 ? labelRaw : null;
  const whyRaw = (text.match(/^\s*WHY:\s*(.+)$/im) || [])[1] || null;
  return {
    verdict: verdictLine ? verdictLine.toLowerCase() : (label ? (label === 'correct' ? 'right' : 'wrong') : null),
    label: label,
    why: whyRaw ? whyRaw.trim().slice(0, 400) : null,
  };
}

// A wrong verdict is only reported when a second look agrees. A false accusation is the failure that
// would make a student stop trusting the marking, so anything unclear comes back as needs_review.
function reconcileVerdict(first, second) {
  if (!first) return { verdict: 'needs_review', label: null, why: null, reviewed: false };
  if (first.verdict === 'right' || first.verdict === 'unreadable') {
    return { verdict: first.verdict, label: first.label, why: first.why, reviewed: false };
  }
  if (!second) return { verdict: 'needs_review', label: null, why: first.why, reviewed: true };
  if (second.verdict === 'right') return { verdict: 'needs_review', label: null, why: first.why, reviewed: true };
  if (second.verdict === 'wrong' && first.label && second.label && first.label === second.label) {
    return { verdict: 'wrong', label: first.label, why: first.why || second.why, reviewed: true };
  }
  return { verdict: 'needs_review', label: null, why: first.why || second.why, reviewed: true };
}

// ---------- the in-app chat ----------
const ASK_SYSTEM = 'You are Study Time, a study helper inside a student app. Answer briefly and clearly, in the same language as the question. Use short paragraphs or a few bullets. Never invent facts; if you are unsure, say so.';

// Simple per-IP guard so one device cannot hammer the AI endpoints.
const askHits = new Map();
function askThrottle(ip) {
  const now = Date.now();
  const windowMs = 60000;
  const max = 20;
  const key = String(ip || 'unknown');
  const arr = (askHits.get(key) || []).filter((t) => now - t < windowMs);
  if (arr.length >= max) return Math.ceil((windowMs - (now - arr[0])) / 1000);
  arr.push(now);
  askHits.set(key, arr);
  if (askHits.size > 5000) askHits.clear();
  return 0;
}

async function askOpenAI(question, history) {
  const messages = [{ role: 'system', content: ASK_SYSTEM }]
    .concat(history)
    .concat([{ role: 'user', content: question }]);
  const ac = new AbortController();
  const timer = setTimeout(() => ac.abort(), 30000);
  try {
    const r = await fetch(OPENAI_BASE_URL.replace(/\/$/, '') + '/chat/completions', {
      method: 'POST',
      headers: { 'content-type': 'application/json', authorization: 'Bearer ' + OPENAI_API_KEY },
      body: JSON.stringify({ model: OPENAI_MODEL, temperature: 0.4, messages: messages }),
      signal: ac.signal,
    });
    const text = await r.text();
    if (!r.ok) {
      const err = new Error('provider_' + r.status);
      err.detail = text.slice(0, 800);
      throw err;
    }
    const data = JSON.parse(text);
    const out = data.choices && data.choices[0] && data.choices[0].message ? data.choices[0].message.content : '';
    if (!out || !out.trim()) throw new Error('empty_response');
    return out.trim();
  } finally {
    clearTimeout(timer);
  }
}

async function askGemini(question, history) {
  const contents = history.map((m) => ({
    role: m.role === 'assistant' ? 'model' : 'user',
    parts: [{ text: m.content }],
  }));
  contents.push({ role: 'user', parts: [{ text: question }] });
  const ac = new AbortController();
  const timer = setTimeout(() => ac.abort(), 30000);
  try {
    const r = await fetch('https://generativelanguage.googleapis.com/v1beta/models/'
      + encodeURIComponent(MODEL) + ':generateContent', {
      method: 'POST',
      headers: { 'content-type': 'application/json', 'x-goog-api-key': GEMINI_API_KEY },
      body: JSON.stringify({
        systemInstruction: { parts: [{ text: ASK_SYSTEM }] },
        contents: contents,
        generationConfig: { temperature: 0.4, maxOutputTokens: 2048 },
      }),
      signal: ac.signal,
    });
    const text = await r.text();
    if (!r.ok) {
      const err = new Error('gemini_' + r.status);
      err.detail = text.slice(0, 800);
      throw err;
    }
    const data = JSON.parse(text);
    const parts = data.candidates && data.candidates[0] && data.candidates[0].content
      ? data.candidates[0].content.parts : null;
    const out = Array.isArray(parts) ? parts.map((p) => p.text || '').join('') : '';
    if (!out.trim()) throw new Error('empty_response');
    return out.trim();
  } finally {
    clearTimeout(timer);
  }
}

// ---------- exam paper: many sources, one paper, with honest coverage ----------
const EXAM_SCHEMA = {
  type: 'object',
  properties: {
    title: { type: 'string' },
    questions: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          q: { type: 'string' },
          options: { type: 'array', items: { type: 'string' } },
          answer: { type: 'integer' },
          topic: { type: 'string' },
          level: { type: 'string', enum: ['easy', 'medium', 'hard'] },
          source: { type: 'string' },
          explain: { type: 'string' },
          why_wrong: { type: 'array', items: { type: 'string' } },
          figure: {
            type: 'object',
            properties: {
              type: { type: 'string', enum: ['axes', 'flow', 'cycle', 'tree', 'layers', 'labeled', 'table'] },
              title: { type: 'string' },
              labels: { type: 'array', items: { type: 'string' } },
            },
          },
        },
        required: ['q', 'options', 'answer', 'topic', 'level', 'source', 'explain', 'why_wrong'],
      },
    },
  },
  required: ['title', 'questions'],
};

// Material per topic, and how many questions each topic actually got.
function buildCoverage(sources, questions, requestedCount, extraTopics) {
  const byKey = new Map();
  const addTopic = (name) => {
    const display = String(name || '').trim().slice(0, 60);
    if (!display) return null;
    const key = display.toLowerCase();
    if (!byKey.has(key)) byKey.set(key, { topic: display, asked: 0, material_chars: 0, thin: false });
    return byKey.get(key);
  };
  (Array.isArray(extraTopics) ? extraTopics : []).forEach((t) => addTopic(t));
  sources.forEach((src) => {
    const entry = addTopic(src.topic || src.name || 'General');
    if (entry) entry.material_chars += String(src.text || '').length;
  });
  questions.forEach((q) => {
    const raw = String((q && q.topic) || '').trim();
    let entry = raw ? byKey.get(raw.toLowerCase()) : null;
    if (!entry) {
      // the model named a topic the sources did not; keep it, with no material behind it
      entry = addTopic(raw || 'General');
    }
    if (entry) entry.asked += 1;
  });
  const topics = Array.from(byKey.values()).map((t) => {
    const need = Math.max(1, t.asked) * 600;
    return {
      topic: t.topic,
      asked: t.asked,
      material_chars: t.material_chars,
      thin: t.material_chars < need,
    };
  });
  const notes = [];
  topics.forEach((t) => {
    if (t.material_chars === 0) notes.push('No material was sent for "' + t.topic + '", so it has no questions.');
    else if (t.thin) notes.push('"' + t.topic + '" had only ' + t.material_chars + ' characters of material for ' + t.asked + ' question(s).');
  });
  const returned = questions.length;
  if (returned < requestedCount) {
    notes.push('Asked for ' + requestedCount + ' questions and wrote ' + returned + '; the sources did not support more without inventing material.');
  }
  return {
    topics: topics,
    missing: topics.filter((t) => t.material_chars === 0).map((t) => t.topic),
    requested: requestedCount,
    returned: returned,
    notes: notes,
  };
}

function examPrompt(sources, count, minutes, lang, level) {
  const langLine = lang === 'ar'
    ? 'Write every question, option and explanation in Arabic (Egyptian-friendly Modern Standard Arabic is fine), keeping technical terms in English where that is how they are taught.'
    : 'Write every question, option and explanation in English.';
  const list = sources.map((src, i) => {
    const name = String(src.name || ('source ' + (i + 1))).slice(0, 120);
    const topic = String(src.topic || src.name || 'General').slice(0, 60);
    return '--- SOURCE ' + (i + 1) + ' | name: ' + name + ' | topic: ' + topic + ' | ' + String(src.text || '').length + ' chars ---\n'
      + String(src.text || '').slice(0, 60000);
  }).join('\n\n');
  return [
    'You are writing an exam paper from the sources below and nothing else.',
    'Write exactly ' + count + ' multiple-choice questions for an exam that lasts ' + minutes + ' minutes.',
    'Difficulty: ' + level + '.',
    langLine,
    '- Every question carries "topic" (the short topic name from its source), "level", and "source" (the exact source name it came from).',
    '- No question may come from material that is not in the sources. Only write fewer than ' + count + ' when the sources genuinely cannot support that many fair questions, and never invent material.',
    '- Spread the questions across the sources: aim for an even share, and never take more than 40 percent of the paper from one source when there are two or more sources.',
    '- Only when a question truly needs a picture, add a "figure" object: {"type": one of axes|flow|cycle|tree|layers|labeled|table, "title": short, "labels": up to 5 short labels}.',
  ].concat(questionQualityRules(null)).concat([
    '',
    list,
  ]).join('\n');
}

// Gemini first, Groq when Gemini is missing, overloaded or broken.
async function askAI(question, history) {
  if (GEMINI_API_KEY) {
    try {
      return { answer: await withRetry(() => askGemini(question, history)), via: 'gemini' };
    } catch (e) {
      if (!OPENAI_API_KEY) throw e;
    }
  }
  return { answer: await askOpenAI(question, history), via: 'groq' };
}

// ---------- accounts + sync ----------
let pool = null;
let schemaReady = false;

function db() {
  if (!pool) {
    const { Pool } = require('pg');
    pool = new Pool({
      connectionString: DATABASE_URL,
      ssl: /localhost|127\.0\.0\.1/.test(DATABASE_URL) ? false : { rejectUnauthorized: false },
      max: 3,
    });
  }
  return pool;
}

async function ensureSchema() {
  if (schemaReady) return;
  await db().query(`CREATE TABLE IF NOT EXISTS quiz_cache (
    key text PRIMARY KEY,
    payload jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
  )`);
  await db().query(`CREATE TABLE IF NOT EXISTS users (
    id bigserial PRIMARY KEY,
    email text UNIQUE NOT NULL,
    pass_hash text NOT NULL,
    data jsonb NOT NULL DEFAULT '{}'::jsonb,
    updated_at timestamptz NOT NULL DEFAULT now()
  )`);
  await db().query(`ALTER TABLE users ADD COLUMN IF NOT EXISTS username text`);
  await db().query(`CREATE UNIQUE INDEX IF NOT EXISTS users_username_lower_idx ON users (lower(username)) WHERE username IS NOT NULL`);
  await db().query(`CREATE TABLE IF NOT EXISTS friends (
    user_id bigint NOT NULL,
    friend_id bigint NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (user_id, friend_id)
  )`);
  await db().query(`CREATE TABLE IF NOT EXISTS messages (
    id bigserial PRIMARY KEY,
    from_id bigint NOT NULL,
    to_id bigint NOT NULL,
    body text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
  )`);
  await db().query(`CREATE INDEX IF NOT EXISTS messages_pair_idx ON messages (from_id, to_id, id)`);
  // his timetable lives on the server too, so the same week shows on any phone
  await db().query(`CREATE TABLE IF NOT EXISTS classes (
    id bigserial PRIMARY KEY,
    user_id bigint NOT NULL,
    uid text NOT NULL,
    day text NOT NULL,
    time text NOT NULL DEFAULT '',
    subject text NOT NULL,
    room text NOT NULL DEFAULT '',
    deleted boolean NOT NULL DEFAULT false,
    updated_at timestamptz NOT NULL DEFAULT now()
  )`);
  await db().query(`CREATE UNIQUE INDEX IF NOT EXISTS classes_user_uid_idx ON classes (user_id, uid)`);
  await db().query(`CREATE INDEX IF NOT EXISTS classes_user_updated_idx ON classes (user_id, updated_at)`);
  // newest-first reads for the conversation list, without a sort on every page
  await db().query(`CREATE INDEX IF NOT EXISTS messages_pair_id_desc_idx ON messages (from_id, to_id, id DESC)`);
  // his marks, so the same subjects and weights show on any phone
  await db().query(`CREATE TABLE IF NOT EXISTS grades (
    id bigserial PRIMARY KEY,
    user_id bigint NOT NULL,
    uid text NOT NULL,
    subject text NOT NULL,
    title text NOT NULL DEFAULT '',
    kind text NOT NULL DEFAULT 'Quiz',
    score numeric NOT NULL DEFAULT 0,
    out_of numeric NOT NULL DEFAULT 100,
    weight numeric NOT NULL DEFAULT 1,
    deleted boolean NOT NULL DEFAULT false,
    updated_at timestamptz NOT NULL DEFAULT now()
  )`);
  await db().query(`CREATE UNIQUE INDEX IF NOT EXISTS grades_user_uid_idx ON grades (user_id, uid)`);
  await db().query(`CREATE INDEX IF NOT EXISTS grades_user_updated_idx ON grades (user_id, updated_at)`);
  schemaReady = true;
}

function hashPassword(password) {
  const crypto = require('crypto');
  const salt = crypto.randomBytes(16).toString('hex');
  const hash = crypto.scryptSync(password, salt, 64).toString('hex');
  return salt + ':' + hash;
}

function checkPassword(password, stored) {
  const crypto = require('crypto');
  const parts = String(stored || '').split(':');
  if (parts.length !== 2) return false;
  const hash = crypto.scryptSync(password, parts[0], 64).toString('hex');
  return crypto.timingSafeEqual(Buffer.from(hash, 'hex'), Buffer.from(parts[1], 'hex'));
}

function makeToken(userId) {
  const crypto = require('crypto');
  const exp = Date.now() + TOKEN_TTL_MS;
  const body = userId + '.' + exp;
  const sig = crypto.createHmac('sha256', TOKEN_SECRET).update(body).digest('hex');
  return body + '.' + sig;
}

function readToken(header) {
  const crypto = require('crypto');
  const raw = String(header || '').replace(/^Bearer\s+/i, '').trim();
  const parts = raw.split('.');
  if (parts.length !== 3) return null;
  const body = parts[0] + '.' + parts[1];
  const expect = crypto.createHmac('sha256', TOKEN_SECRET).update(body).digest('hex');
  if (expect.length !== parts[2].length) return null;
  if (!crypto.timingSafeEqual(Buffer.from(expect), Buffer.from(parts[2]))) return null;
  if (Number(parts[1]) < Date.now()) return null;
  return { userId: Number(parts[0]) };
}


// ---------- pdf text extraction ----------
async function extractPdfText(base64) {
  const buf = Buffer.from(String(base64 || ''), 'base64');
  if (!buf.length) { const e = new Error('empty_file'); throw e; }
  if (buf.length > MAX_PDF_BYTES) { const e = new Error('file_too_large'); throw e; }
  const pdfjs = await import('pdfjs-dist/legacy/build/pdf.mjs');
  const path = require('path');
  const pdfjsRoot = path.dirname(require.resolve('pdfjs-dist/package.json'));
  const doc = await pdfjs.getDocument({
    data: new Uint8Array(buf),
    useSystemFonts: true,
    disableFontFace: true,
    isEvalSupported: false,
    cMapUrl: path.join(pdfjsRoot, 'cmaps') + '/',
    cMapPacked: true,
    standardFontDataUrl: path.join(pdfjsRoot, 'standard_fonts') + '/',
  }).promise;
  const pages = [];
  const maxPages = Math.min(doc.numPages, 80);
  for (let i = 1; i <= maxPages; i++) {
    const page = await doc.getPage(i);
    const tc = await page.getTextContent();
    const txt = tc.items.map((it) => it.str || '').join(' ');
    pages.push(txt);
  }
  return pages.join('\n').replace(/[ \t]+/g, ' ').trim();
}

function textQuality(text) {
  const chars = text.length;
  if (!chars) return { chars: 0, letters: 0, pua: 0, ratio: 0, puaRatio: 0 };
  const letters = (text.match(/[\p{L}]/gu) || []).length;
  const pua = (text.match(/[\uE000-\uF8FF]/g) || []).length;
  return { chars, letters, pua, ratio: letters / chars, puaRatio: pua / chars };
}

const USERNAME_RE = /^[A-Za-z0-9_]{3,20}$/;
const USERNAME_RULE = '3-20 chars: letters, numbers, underscore';

async function handleAuth(req, res, pathname) {
  if (!DATABASE_URL) return json(res, 503, { ok: false, error: 'server_missing_database' });
  let body;
  try {
    body = JSON.parse((await readBody(req)) || '{}');
  } catch (e) {
    return json(res, 400, { ok: false, error: 'invalid_json' });
  }
  const email = String(body.email || '').trim().toLowerCase();
  const password = String(body.password || '');
  const username = String(body.username || '').trim();
  if (!/^[^@\s]+@[^@\s]+\.[^@\s]+$/.test(email)) return json(res, 400, { ok: false, error: 'invalid_email' });
  if (password.length < 6) return json(res, 400, { ok: false, error: 'password_too_short' });
  await ensureSchema();
  if (pathname === '/api/auth/signup') {
    if (!USERNAME_RE.test(username)) return json(res, 400, { ok: false, error: 'invalid_username', rule: USERNAME_RULE });
    const exists = await db().query('SELECT id FROM users WHERE email = $1', [email]);
    if (exists.rows.length) return json(res, 409, { ok: false, error: 'email_taken' });
    const taken = await db().query('SELECT id FROM users WHERE lower(username) = lower($1)', [username]);
    if (taken.rows.length) return json(res, 409, { ok: false, error: 'username_taken' });
    let ins;
    try {
      ins = await db().query(
        'INSERT INTO users (email, pass_hash, username) VALUES ($1, $2, $3) RETURNING id, username',
        [email, hashPassword(password), username]
      );
    } catch (e) {
      if (String(e.code) === '23505') return json(res, 409, { ok: false, error: 'username_taken' });
      throw e;
    }
    const id = ins.rows[0].id;
    return json(res, 200, { ok: true, user_id: id, username: ins.rows[0].username, token: makeToken(id) });
  }
  const row = await db().query('SELECT id, pass_hash, username FROM users WHERE email = $1', [email]);
  if (!row.rows.length || !checkPassword(password, row.rows[0].pass_hash)) {
    return json(res, 401, { ok: false, error: 'wrong_email_or_password' });
  }
  const id = row.rows[0].id;
  return json(res, 200, { ok: true, user_id: id, username: row.rows[0].username || null, token: makeToken(id) });
}

async function handleData(req, res) {
  if (!DATABASE_URL) return json(res, 503, { ok: false, error: 'server_missing_database' });
  const auth = readToken(req.headers.authorization);
  if (!auth) return json(res, 401, { ok: false, error: 'invalid_or_expired_token' });
  await ensureSchema();
  if (req.method === 'GET') {
    const row = await db().query('SELECT data, updated_at FROM users WHERE id = $1', [auth.userId]);
    if (!row.rows.length) return json(res, 404, { ok: false, error: 'user_not_found' });
    return json(res, 200, { ok: true, data: row.rows[0].data, updated_at: row.rows[0].updated_at });
  }
  let body;
  try {
    body = JSON.parse((await readBody(req)) || '{}');
  } catch (e) {
    return json(res, 400, { ok: false, error: 'invalid_json' });
  }
  if (typeof body.data !== 'object' || body.data === null) {
    return json(res, 400, { ok: false, error: 'need_data_object' });
  }
  const text = JSON.stringify(body.data);
  if (text.length > 2 * 1024 * 1024) return json(res, 413, { ok: false, error: 'data_too_large' });
  const up = await db().query(
    'UPDATE users SET data = $1::jsonb, updated_at = now() WHERE id = $2 RETURNING updated_at',
    [text, auth.userId]
  );
  return json(res, 200, { ok: true, updated_at: up.rows[0].updated_at });
}

// ---------- social: usernames, friends, messages ----------
async function requireUser(req, res) {
  if (!DATABASE_URL) { json(res, 503, { ok: false, error: 'server_missing_database' }); return null; }
  const auth = readToken(req.headers.authorization);
  if (!auth) { json(res, 401, { ok: false, error: 'invalid_or_expired_token' }); return null; }
  await ensureSchema();
  const row = await db().query('SELECT id, username FROM users WHERE id = $1', [auth.userId]);
  if (!row.rows.length) { json(res, 404, { ok: false, error: 'user_not_found' }); return null; }
  return row.rows[0];
}

async function readJson(req, res) {
  try {
    return JSON.parse((await readBody(req)) || '{}');
  } catch (e) {
    json(res, 400, { ok: false, error: 'invalid_json' });
    return null;
  }
}

async function handleSetUsername(req, res) {
  const me = await requireUser(req, res);
  if (!me) return;
  const body = await readJson(req, res);
  if (!body) return;
  const username = String(body.username || '').trim();
  if (!USERNAME_RE.test(username)) return json(res, 400, { ok: false, error: 'invalid_username', rule: USERNAME_RULE });
  const taken = await db().query('SELECT id FROM users WHERE lower(username) = lower($1) AND id <> $2', [username, me.id]);
  if (taken.rows.length) return json(res, 409, { ok: false, error: 'username_taken' });
  try {
    await db().query('UPDATE users SET username = $1, updated_at = now() WHERE id = $2', [username, me.id]);
  } catch (e) {
    if (String(e.code) === '23505') return json(res, 409, { ok: false, error: 'username_taken' });
    throw e;
  }
  return json(res, 200, { ok: true, username: username });
}

async function handleUsers(req, res, url) {
  const me = await requireUser(req, res);
  if (!me) return;
  const q = String(url.searchParams.get('q') || '').trim();
  if (!q) return json(res, 400, { ok: false, error: 'need_query' });
  const rows = await db().query(
    `SELECT u.username,
            EXISTS (SELECT 1 FROM friends f WHERE f.user_id = $1 AND f.friend_id = u.id) AS is_friend
     FROM users u
     WHERE u.username IS NOT NULL AND u.id <> $1 AND position(lower($2) in lower(u.username)) > 0
     ORDER BY (lower(u.username) = lower($2)) DESC, length(u.username), lower(u.username)
     LIMIT 20`,
    [me.id, q]
  );
  return json(res, 200, {
    ok: true,
    query: q,
    users: rows.rows.map((r) => ({ username: r.username, is_friend: r.is_friend })),
  });
}

async function handleFriends(req, res) {
  const me = await requireUser(req, res);
  if (!me) return;
  if (req.method === 'GET') {
    const rows = await db().query(
      'SELECT u.username FROM friends f JOIN users u ON u.id = f.friend_id WHERE f.user_id = $1 ORDER BY lower(u.username)',
      [me.id]
    );
    return json(res, 200, { ok: true, me: me.username || null, friends: rows.rows.map((r) => r.username) });
  }
  const body = await readJson(req, res);
  if (!body) return;
  const username = String(body.username || '').trim();
  if (!username) return json(res, 400, { ok: false, error: 'need_username' });
  const target = await db().query('SELECT id, username FROM users WHERE lower(username) = lower($1)', [username]);
  if (!target.rows.length) return json(res, 404, { ok: false, error: 'user_not_found' });
  const other = target.rows[0];
  if (other.id === me.id) return json(res, 400, { ok: false, error: 'cannot_add_self' });
  await db().query(
    'INSERT INTO friends (user_id, friend_id) VALUES ($1, $2), ($2, $1) ON CONFLICT DO NOTHING',
    [me.id, other.id]
  );
  return json(res, 200, { ok: true, friend: other.username });
}

/**
 * His classes, on the server, page by page.
 *   GET  /api/classes?since=<iso>&limit=100&offset=0   -> the rows changed after `since`
 *   POST /api/classes {classes:[{uid,day,time,subject,room,deleted,updated_at}]}  -> upsert a batch
 * Every row carries `uid` from the phone, so an edit made offline wins when it comes back.
 */
async function handleClasses(req, res, url) {
  const me = await requireUser(req, res);
  if (!me) return;

  if (req.method === 'GET') {
    const since = String(url.searchParams.get('since') || '').trim();
    if (since) {
      const looksIso = /^\d{4}-\d{2}-\d{2}([T ]\d{2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+-]\d{2}:?\d{2})?)?$/.test(since);
      if (!looksIso || isNaN(Date.parse(since))) {
        return json(res, 400, { ok: false, error: 'bad_since', hint: 'ISO date or timestamp' });
      }
    }
    const limit = Math.min(Math.max(Number(url.searchParams.get('limit') || 100) || 100, 1), 200);
    const offset = Math.max(Number(url.searchParams.get('offset') || 0) || 0, 0);
    const params = [me.id];
    let where = 'user_id = $1';
    if (since) {
      params.push(since);
      where += ` AND updated_at > $${params.length}`;
    }
    params.push(limit + 1, offset);
    const rows = await db().query(
      `SELECT uid, day, time, subject, room, deleted, updated_at
       FROM classes WHERE ${where}
       ORDER BY updated_at ASC
       LIMIT $${params.length - 1} OFFSET $${params.length}`,
      params
    );
    const hasMore = rows.rows.length > limit;
    return json(res, 200, {
      ok: true,
      classes: rows.rows.slice(0, limit).map((r) => ({
        uid: r.uid,
        day: r.day,
        time: r.time,
        subject: r.subject,
        room: r.room,
        deleted: r.deleted,
        updated_at: r.updated_at,
      })),
      has_more: hasMore,
      next_offset: hasMore ? offset + limit : null,
    });
  }

  if (req.method === 'DELETE') {
    const body = await readJson(req, res);
    if (!body) return;
    const uid = String(body.uid || '').trim();
    if (!uid) return json(res, 400, { ok: false, error: 'need_uid' });
    await db().query(
      'UPDATE classes SET deleted = true, updated_at = now() WHERE user_id = $1 AND uid = $2',
      [me.id, uid]
    );
    return json(res, 200, { ok: true });
  }

  const body = await readJson(req, res);
  if (!body) return;
  const list = Array.isArray(body.classes) ? body.classes : null;
  if (!list) return json(res, 400, { ok: false, error: 'need_classes' });
  if (list.length > 200) return json(res, 400, { ok: false, error: 'batch_too_large', max: 200 });
  const rows = [];
  for (const c of list) {
    const uid = String((c && c.uid) || '').trim();
    const subject = String((c && c.subject) || '').trim();
    if (!uid || !subject) continue;
    rows.push({
      uid: uid,
      day: String(c.day || 'Mon'),
      time: String(c.time || ''),
      subject: subject,
      room: String(c.room || ''),
      deleted: c.deleted === true,
      updated_at: c.updated_at || null,
    });
  }
  const ignored = list.length - rows.length;
  if (!rows.length) return json(res, 200, { ok: true, saved: 0, skipped: 0, ignored: ignored });
  const params = [me.id];
  const tuples = rows.map((r) => {
    const b = params.length;
    params.push(r.uid, r.day, r.time, r.subject, r.room, r.deleted, r.updated_at);
    return '($1, $' + (b + 1) + ', $' + (b + 2) + ', $' + (b + 3) + ', $' + (b + 4) + ', $' + (b + 5) + ', $' + (b + 6) + ', COALESCE($' + (b + 7) + '::timestamptz, now()))';
  });
  const written = await db().query(
    `INSERT INTO classes (user_id, uid, day, time, subject, room, deleted, updated_at)
     VALUES ${tuples.join(', ')}
     ON CONFLICT (user_id, uid) DO UPDATE SET
       day = EXCLUDED.day, time = EXCLUDED.time, subject = EXCLUDED.subject,
       room = EXCLUDED.room, deleted = EXCLUDED.deleted, updated_at = EXCLUDED.updated_at
     WHERE EXCLUDED.updated_at >= classes.updated_at
     RETURNING uid`,
    params
  );
  const saved = written.rowCount || 0;
  return json(res, 200, { ok: true, saved: saved, skipped: rows.length - saved, ignored: ignored });
}

/**
 * The AI layer over the fixed planner. The fixed plan stays the truth: this only says what it
 * would move and why, and the app shows each change for him to accept or drop.
 * Groq only (OPENAI_* env vars). No key -> 503 no_ai, and the app keeps the plain plan.
 */
async function handlePlanSuggest(req, res) {
  const me = await requireUser(req, res);
  if (!me) return;
  if (!OPENAI_API_KEY) return json(res, 503, { ok: false, error: 'no_ai' });
  const wait = aiThrottle(me.id, 'plan_suggest', 60000, 1);
  if (wait) return json(res, 429, { ok: false, error: 'slow_down', retry_after_seconds: wait });
  const body = await readJson(req, res);
  if (!body) return;
  const plan = Array.isArray(body.plan) ? body.plan : [];
  if (!plan.length) return json(res, 400, { ok: false, error: 'need_plan' });
  const prefs = String(body.preferences || '').slice(0, 800);

  const days = [];
  const occupied = {};
  for (const day of plan) {
    const d = String((day && day.day) || '').trim();
    if (!d) continue;
    if (days.indexOf(d) < 0) days.push(d);
    const blocks = Array.isArray(day.blocks) ? day.blocks : [];
    for (const b of blocks) {
      const start = String((b && b.start) || '').trim();
      if (/^\d{2}:\d{2}$/.test(start)) occupied[d + '|' + start] = true;
    }
  }

  const prompt = [
    'You adjust a study plan. You never add or remove blocks, you only move or swap them.',
    'Answer with JSON only: {"suggestions":[{"from":{"day":"Mon","start":"18:00"},"to":{"day":"Tue","start":"17:00"},"why":"short reason"}]}',
    'At most 4 suggestions. If nothing should move, answer {"suggestions":[]}.',
    'His own words about how he studies: ' + (prefs || 'none'),
    'The plan: ' + JSON.stringify(plan).slice(0, 6000),
  ].join('\n');

  let parsed;
  let via = 'gemini';
  try {
    const ai = await callAIJson(
      'You only move blocks that already exist in the plan. Reply with JSON only.',
      prompt,
      { timeoutMs: 15000, temperature: 0.2 }
    );
    parsed = ai.data;
    via = ai.via;
  } catch (e) {
    const msg = String((e && e.message) || '');
    if (msg === 'empty_response' || msg === 'bad_shape') return json(res, 502, { ok: false, error: 'ai_unreadable' });
    if (/^provider_4\d\d$/.test(msg)) return json(res, 502, { ok: false, error: 'ai_failed', status: Number(msg.slice(9)) });
    return json(res, 502, { ok: false, error: 'ai_unreachable' });
  }

  const raw = Array.isArray(parsed && parsed.suggestions) ? parsed.suggestions : [];
  const suggestions = [];
  let dropped = 0;
  for (const s of raw) {
    if (suggestions.length >= 4) break;
    const from = s && s.from ? s.from : {};
    const to = s && s.to ? s.to : {};
    const fromDay = String(from.day || '').trim();
    const fromStart = String(from.start || '').trim();
    const toDay = String(to.day || '').trim();
    const toStart = String(to.start || '').trim();
    const fromOk = Boolean(occupied[fromDay + '|' + fromStart]);
    const toTimeOk = /^([01]\d|2[0-3]):[0-5]\d$/.test(toStart);
    const toDayOk = days.indexOf(toDay) >= 0;
    const targetFree = !occupied[toDay + '|' + toStart] || (toDay === fromDay && toStart === fromStart);
    if (!fromOk || !toTimeOk || !toDayOk || !targetFree) { dropped++; continue; }
    suggestions.push({
      from: { day: fromDay, start: fromStart },
      to: { day: toDay, start: toStart },
      why: String((s && s.why) || '').slice(0, 200),
    });
  }
  return json(res, 200, { ok: true, suggestions: suggestions, dropped: dropped, provider: via });
}

/**
 * His week, read back to him. Numbers in, three or four short lines out.
 * Groq only; no key -> 503 no_ai and the app just shows its own numbers.
 */
async function handleAnalysis(req, res) {
  const me = await requireUser(req, res);
  if (!me) return;
  if (!OPENAI_API_KEY) return json(res, 503, { ok: false, error: 'no_ai' });
  const wait = aiThrottle(me.id, 'analysis', 60000, 1);
  if (wait) return json(res, 429, { ok: false, error: 'slow_down', retry_after_seconds: wait });
  const body = await readJson(req, res);
  if (!body) return;
  const topics = Array.isArray(body.topics) ? body.topics.slice(0, 12) : [];
  const hours = Number(body.hours_this_week || 0) || 0;
  const last = Number(body.hours_last_week || 0) || 0;
  const quizzes = Number(body.quizzes || 0) || 0;
  const streak = Number(body.streak || 0) || 0;

  const prompt = [
    'You are a study coach. Answer with JSON only: {"lines":["...","...","..."]} — three or four short lines.',
    'Line 1: the one thing to focus on this week. Line 2: why, from these numbers. Line 3: one concrete step.',
    'Keep every line under 18 words. No greetings, no markdown.',
    'His topics and levels: ' + JSON.stringify(topics),
    'His marks: ' + JSON.stringify(Array.isArray(body.grades) ? body.grades.slice(0, 12) : []),
    'Overall mark: ' + (body.overall_grade == null ? 'unknown' : String(body.overall_grade).slice(0, 8)) + '%',
    'When a subject is weak by its marks, say it needs the extra time this week.',
    'Hours this week: ' + hours + ', last week: ' + last + '. Quizzes taken: ' + quizzes + '. Streak: ' + streak + ' days.',
  ].join('\n');

  let parsed;
  let via = 'gemini';
  try {
    const ai = await callAIJson(
      'You give one focus, one reason and one step. Nothing else. Reply with JSON only.',
      prompt,
      { timeoutMs: 15000, temperature: 0.3 }
    );
    parsed = ai.data;
    via = ai.via;
  } catch (e) {
    const msg = String((e && e.message) || '');
    if (msg === 'empty_response') return json(res, 502, { ok: false, error: 'ai_unreadable' });
    if (/^provider_4\d\d$/.test(msg)) return json(res, 502, { ok: false, error: 'ai_failed', status: Number(msg.slice(9)) });
    return json(res, 502, { ok: false, error: 'ai_unreachable' });
  }
  const lines = Array.isArray(parsed && parsed.lines)
    ? parsed.lines.slice(0, 4).map((x) => String(x == null ? '' : x).trim().slice(0, 160)).filter((x) => x.length > 0)
    : [];
  if (!lines.length) return json(res, 502, { ok: false, error: 'ai_empty' });
  return json(res, 200, { ok: true, lines: lines, provider: via });
}


/**
 * His marks, on the server, page by page. Same shape as the classes sync.
 *   GET  /api/grades?since=<iso>&limit=100&offset=0
 *   POST /api/grades {grades:[{uid,subject,title,kind,score,out_of,weight,deleted,updated_at}]}
 *   DELETE /api/grades {uid}
 */
async function handleGrades(req, res, url) {
  const me = await requireUser(req, res);
  if (!me) return;

  if (req.method === 'GET') {
    const since = String(url.searchParams.get('since') || '').trim();
    const limit = Math.min(Math.max(Number(url.searchParams.get('limit') || 100) || 100, 1), 200);
    const offset = Math.max(Number(url.searchParams.get('offset') || 0) || 0, 0);
    const params = [me.id];
    let where = 'user_id = $1';
    if (since) {
      params.push(since);
      where += ` AND updated_at > $${params.length}`;
    }
    params.push(limit + 1, offset);
    const rows = await db().query(
      `SELECT uid, subject, title, kind, score, out_of, weight, deleted, updated_at
       FROM grades WHERE ${where}
       ORDER BY updated_at ASC
       LIMIT $${params.length - 1} OFFSET $${params.length}`,
      params
    );
    const hasMore = rows.rows.length > limit;
    return json(res, 200, {
      ok: true,
      grades: rows.rows.slice(0, limit).map((r) => ({
        uid: r.uid,
        subject: r.subject,
        title: r.title,
        kind: r.kind,
        score: Number(r.score),
        out_of: Number(r.out_of),
        weight: Number(r.weight),
        deleted: r.deleted,
        updated_at: r.updated_at,
      })),
      has_more: hasMore,
      next_offset: hasMore ? offset + limit : null,
    });
  }

  if (req.method === 'DELETE') {
    const body = await readJson(req, res);
    if (!body) return;
    const uid = String(body.uid || '').trim();
    if (!uid) return json(res, 400, { ok: false, error: 'need_uid' });
    await db().query(
      'UPDATE grades SET deleted = true, updated_at = now() WHERE user_id = $1 AND uid = $2',
      [me.id, uid]
    );
    return json(res, 200, { ok: true });
  }

  const body = await readJson(req, res);
  if (!body) return;
  const list = Array.isArray(body.grades) ? body.grades : null;
  if (!list) return json(res, 400, { ok: false, error: 'need_grades' });
  if (list.length > 200) return json(res, 400, { ok: false, error: 'batch_too_large', max: 200 });
  let saved = 0;
  for (const g of list) {
    if (!g || typeof g !== 'object') continue;
    const uid = String(g.uid || '').trim().slice(0, 120);
    const subject = String(g.subject || '').trim().slice(0, 120);
    if (!uid || !subject) continue;
    const score = Number(g.score);
    const outOf = Number(g.out_of);
    const weight = Number(g.weight);
    await db().query(
      `INSERT INTO grades (user_id, uid, subject, title, kind, score, out_of, weight, deleted, updated_at)
       VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, COALESCE($10::timestamptz, now()))
       ON CONFLICT (user_id, uid) DO UPDATE SET
         subject = EXCLUDED.subject, title = EXCLUDED.title, kind = EXCLUDED.kind,
         score = EXCLUDED.score, out_of = EXCLUDED.out_of, weight = EXCLUDED.weight,
         deleted = EXCLUDED.deleted, updated_at = EXCLUDED.updated_at
       WHERE EXCLUDED.updated_at >= grades.updated_at`,
      [me.id, uid, subject, String(g.title || '').slice(0, 160), String(g.kind || 'Quiz').slice(0, 40),
       Number.isFinite(score) ? Math.min(Math.max(score, 0), 100000) : 0,
       Number.isFinite(outOf) && outOf > 0 ? Math.min(outOf, 100000) : 100,
       Number.isFinite(weight) && weight > 0 ? Math.min(weight, 100) : 1,
       g.deleted === true, g.updated_at || null]
    );
    saved++;
  }
  return json(res, 200, { ok: true, saved: saved });
}

// POST /api/quiz-sheet: the questions already written in the sheet, turned into multiple choice
// and explained, followed by extra questions on the same material. Each one says where it came
// from, and may carry a small figure description the app draws itself.
async function handleQuizSheet(req, res) {
  if (APP_KEY && req.headers['x-api-key'] !== APP_KEY) {
    return json(res, 401, { ok: false, error: 'unauthorized' });
  }
  if (!GEMINI_API_KEY && !OPENAI_API_KEY) {
    return json(res, 503, { ok: false, error: 'server_missing_api_key', provider: PROVIDER });
  }
  let body;
  try {
    body = JSON.parse((await readBody(req)) || '{}');
  } catch (e) {
    return json(res, 400, { ok: false, error: 'invalid_json' });
  }
  const source = typeof body.text === 'string' ? body.text.trim() : '';
  const sheet = Array.isArray(body.questions)
    ? body.questions.map((q) => String(q || '').trim()).filter(Boolean).slice(0, 20)
    : [];
  if (!sheet.length) {
    return json(res, 400, { ok: false, error: 'need_questions' });
  }
  const extra = Math.min(Math.max(parseInt(body.count, 10) || 4, 0), 20);
  const lang = body.lang === 'en' ? 'en' : body.lang === 'ar' ? 'ar' : 'auto';
  const level = LEVELS.indexOf(String(body.level || '').toLowerCase()) >= 0 ? String(body.level).toLowerCase() : 'medium';
  const topics = normTopics(body.topics);
  const shuffle = body.shuffle_options !== false;
  const langLine = lang === 'en'
    ? 'Write in English.'
    : lang === 'ar'
    ? 'Write in Arabic (Egyptian-friendly Modern Standard Arabic is fine), keeping technical terms in English where that is how they are taught.'
    : 'Write in the same language as the source material. Never translate it.';
  const prompt = [
    "You are a study assistant marking a student's sheet.",
    "The sheet's own questions are listed below, exactly as they appear in the material.",
    'For EACH of them write one multiple-choice question that keeps the wording as close as possible,',
    'with 4 options, the index of the correct option, and a full explanation grounded in the source text.',
    'Set "source": "sheet" on those.',
    'Then write ' + extra + ' extra questions on the same material, in the same shape, with "source": "ai".',
    langLine,
    'Only when a question truly needs a picture to be understood, add a "figure" object:',
    '{"type": one of axes|flow|cycle|tree|layers|labeled|table, "title": short, "labels": up to 5 short labels}.',
    'Use "axes" for a chart, "flow" for steps in order, "cycle" for something that repeats,',
    '"tree" for a classification, "layers" for levels, "labeled" for a labelled structure, "table" for values.',
    'Never add a figure to a question that does not need one, and never describe an image you cannot draw this way.',
  ].concat(topicLevelRules(topics)).concat(questionQualityRules(null)).concat([
    '',
    'SHEET QUESTIONS:',
    sheet.map((q, i) => (i + 1) + '. ' + q).join('\n'),
  ]).join('\n');

  const started = Date.now();
  try {
    const gen = await generateQuiz(
      prompt,
      source,
      [{ text: prompt + '\n\n--- SOURCE START ---\n' + source.slice(0, 300000) + '\n--- SOURCE END ---' }],
      SHEET_SCHEMA
    );
    const raw = gen.data && Array.isArray(gen.data.questions) ? gen.data.questions : [];
    const questions = raw.slice(0, sheet.length + extra).map((q, i) => {
      const options = (q.options || []).slice(0, 4).map((o) => String(o).trim());
      let answer = Number(q.answer);
      if (!(answer >= 0 && answer < options.length)) answer = 0;
      const fig = q.figure && typeof q.figure === 'object' ? q.figure : null;
      const type = fig && ['axes', 'flow', 'cycle', 'tree', 'layers', 'labeled', 'table'].indexOf(String(fig.type)) >= 0
        ? String(fig.type) : '';
      const arranged = arrangeOptions(options, answer, q.why_wrong, shuffle);
      const qLevel = LEVELS.indexOf(String(q.level || '').toLowerCase()) >= 0 ? String(q.level).toLowerCase() : level;
      const out = {
        id: i + 1,
        q: String(q.q || '').trim(),
        options: arranged.options,
        answer: arranged.answer,
        why_wrong: arranged.why_wrong,
        topic: String(q.topic || topics[0] || 'General').slice(0, 60),
        level: qLevel,
        explain: String(q.explain || '').trim(),
        source: q.source === 'sheet' ? 'sheet' : 'ai',
      };
      if (type) {
        out.figure = {
          type: type,
          title: String(fig.title || '').slice(0, 60),
          labels: Array.isArray(fig.labels) ? fig.labels.slice(0, 5).map((l) => String(l).slice(0, 28)) : [],
        };
      }
      return out;
    }).filter((q) => q.q.length > 0 && q.options.length >= 2);
    if (!questions.length) {
      return json(res, 502, { ok: false, error: 'bad_shape' });
    }
    await repairWhyWrong(questions, source);
    return json(res, 200, {
      ok: true,
      count: questions.length,
      model: gen.via === 'gemini' ? MODEL : OPENAI_MODEL,
      provider: gen.via,
      ms: Date.now() - started,
      coverage: buildCoverageSingle(source.length, questions, sheet.length + extra, topics),
      questions: questions,
    });
  } catch (e) {
    const busy = isRateLimitError(e);
    return json(res, busy ? 503 : 502, {
      ok: false,
      error: busy ? 'busy' : (e.message || 'gemini_failed'),
      detail: e.detail || undefined,
    });
  }
}

async function handleMessages(req, res, url) {
  const me = await requireUser(req, res);
  if (!me) return;
  if (req.method === 'GET') {
    const withName = String(url.searchParams.get('with') || '').trim();
    if (!withName) return json(res, 400, { ok: false, error: 'need_with_username' });
    const target = await db().query('SELECT id, username FROM users WHERE lower(username) = lower($1)', [withName]);
    if (!target.rows.length) return json(res, 404, { ok: false, error: 'user_not_found' });
    const other = target.rows[0];
    const after = Number(url.searchParams.get('after') || 0) || 0;
    const limit = Math.min(Math.max(Number(url.searchParams.get('limit') || 100) || 100, 1), 200);
    const rows = await db().query(
      `SELECT m.id, m.body, m.created_at, fu.username AS from_username, tu.username AS to_username
       FROM messages m
       JOIN users fu ON fu.id = m.from_id
       JOIN users tu ON tu.id = m.to_id
       WHERE m.id > $1 AND ((m.from_id = $2 AND m.to_id = $3) OR (m.from_id = $3 AND m.to_id = $2))
       ORDER BY m.id ASC
       LIMIT $4`,
      [after, me.id, other.id, limit]
    );
    return json(res, 200, {
      ok: true,
      me: me.username || null,
      with: other.username,
      messages: rows.rows.map((r) => ({
        id: Number(r.id),
        from: r.from_username,
        to: r.to_username,
        body: r.body,
        at: r.created_at,
      })),
    });
  }
  const body = await readJson(req, res);
  if (!body) return;
  const toName = String(body.to_username || '').trim();
  const text = String(body.body == null ? '' : body.body);
  if (!toName) return json(res, 400, { ok: false, error: 'need_to_username' });
  if (!text.trim()) return json(res, 400, { ok: false, error: 'empty_body' });
  if (text.length > 2000) return json(res, 400, { ok: false, error: 'message_too_long', max: 2000 });
  const target = await db().query('SELECT id, username FROM users WHERE lower(username) = lower($1)', [toName]);
  if (!target.rows.length) return json(res, 404, { ok: false, error: 'user_not_found' });
  const other = target.rows[0];
  if (other.id === me.id) return json(res, 400, { ok: false, error: 'cannot_message_self' });
  const fr = await db().query('SELECT 1 FROM friends WHERE user_id = $1 AND friend_id = $2', [me.id, other.id]);
  if (!fr.rows.length) return json(res, 403, { ok: false, error: 'not_friends' });
  const ins = await db().query(
    'INSERT INTO messages (from_id, to_id, body) VALUES ($1, $2, $3) RETURNING id, created_at',
    [me.id, other.id, text]
  );
  return json(res, 200, {
    ok: true,
    id: Number(ins.rows[0].id),
    at: ins.rows[0].created_at,
    from: me.username || null,
    to: other.username,
  });
}


// ---------- study planner (deterministic core + optional AI notes) ----------
const WEEKDAYS = ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat'];
const BLOCK_MIN = 50;
const BREAK_MIN = 10;
const DAY_END_MIN = 22 * 60;
const FREE_START_MIN = 16 * 60;
const EARLIEST_START_MIN = 9 * 60;
const PLAN_HORIZON_DAYS = 7;
const DEFAULT_FREE_DAYS = ['sun', 'mon', 'tue', 'wed', 'thu', 'fri', 'sat'];
// Generic study rules for the planner prompt (kept free of personal data).
const STUDY_RULES = [
  'المذاكرة بترتيب: محاضرة واحدة كل مرة، تخلصها وتعدى للى بعدها.',
  'الفهم الأول: كل نقطة تتشرح بالتفصيل وببساطة، ومفيش فجوة صغيرة تتساب.',
  'كل نقطة معاها مثال محلول، وفى الآخر قسم Examples Tricks للحاجات الجديدة فى الأمثلة.',
  'الشرح بالعربى والمصطلحات بالإنجليزى.',
  'وحدات نفس المادة ورا بعض (Lecture 1, 2, 3, 4) من غير ما مادة تانية تقطعهم.',
  'الأقرب ميعاد الأول (تسليم/كويز/امتحان).',
  'بلوكات مذاكرة 45-60 دقيقة بفاصل بينهم.',
  'الوقت الفاضى هو وقت مذاكرة البيت، ومفيش بلوك مذاكرة وقت محاضرة.',
];

function cairoToday(now) {
  const fmt = new Intl.DateTimeFormat('en-GB', { timeZone: 'Africa/Cairo', year: 'numeric', month: '2-digit', day: '2-digit' });
  const parts = fmt.formatToParts(now);
  const get = (t) => Number(parts.find((x) => x.type === t).value);
  return { y: get('year'), m: get('month'), d: get('day') };
}

function dateKey(dt) {
  return dt.y + '-' + String(dt.m).padStart(2, '0') + '-' + String(dt.d).padStart(2, '0');
}

function weekdayOf(dt) {
  return WEEKDAYS[new Date(Date.UTC(dt.y, dt.m - 1, dt.d)).getUTCDay()];
}

function addDays(dt, n) {
  const t = new Date(Date.UTC(dt.y, dt.m - 1, dt.d + n));
  return { y: t.getUTCFullYear(), m: t.getUTCMonth() + 1, d: t.getUTCDate() };
}

function daysBetween(a, b) {
  return Math.round((Date.UTC(b.y, b.m - 1, b.d) - Date.UTC(a.y, a.m - 1, a.d)) / 86400000);
}

function parseDue(raw, today) {
  const s = String(raw || '').trim();
  if (!s) return null;
  let m = s.match(/^(\d{4})-(\d{1,2})-(\d{1,2})/);
  if (m) return { y: Number(m[1]), m: Number(m[2]), d: Number(m[3]) };
  m = s.match(/^(\d{1,2})[\/.-](\d{1,2})[\/.-](\d{4})$/);
  if (m) return { y: Number(m[3]), m: Number(m[2]), d: Number(m[1]) };
  const low = s.toLowerCase();
  if (low === 'today' || low === 'النهاردة' || low === 'اليوم') return today;
  if (low === 'tomorrow' || low === 'بكرة' || low === 'غدا' || low === 'غداً') return addDays(today, 1);
  const idx = WEEKDAYS.findIndex((w) => w.toLowerCase() === low.slice(0, 3));
  if (idx >= 0) {
    for (let i = 0; i <= 7; i++) {
      const c = addDays(today, i);
      if (weekdayOf(c) === WEEKDAYS[idx]) return c;
    }
  }
  return null;
}

function toMin(v) {
  const m = String(v == null ? '' : v).match(/^(\d{1,2}):(\d{2})$/);
  if (!m) return null;
  const h = Number(m[1]);
  const mm = Number(m[2]);
  if (h > 23 || mm > 59) return null;
  return h * 60 + mm;
}

function toHhmm(min) {
  return String(Math.floor(min / 60)).padStart(2, '0') + ':' + String(min % 60).padStart(2, '0');
}

function roundUp5(min) {
  return Math.ceil(min / 5) * 5;
}

function capFirst(str) {
  const t = String(str || '').trim();
  if (!t) return t;
  return t.charAt(0).toUpperCase() + t.slice(1);
}

function buildPlan(input, today) {
  const lang = /[\u0600-\u06FF]/.test(JSON.stringify(input)) ? 'ar' : 'en';
  const rawTasks = Array.isArray(input.tasks) ? input.tasks.slice(0, 50) : [];
  const tasks = [];
  let skippedDone = 0;
  for (const t of rawTasks) {
    const title = String((t && (t.title || t.task || t.name)) || '').trim().slice(0, 120);
    if (!title) continue;
    const isDone = Boolean(t && (t.done === true || t.completed === true || t.status === 'done'));
    if (isDone) { skippedDone += 1; continue; }
    const subject = String((t && t.subject) || '').trim().slice(0, 60);
    const dueRaw = t && t.due != null ? String(t.due).trim().slice(0, 40) : '';
    const dueDate = parseDue(dueRaw, today);
    let count = Number(t && t.count);
    if (!isFinite(count) || count < 1) count = 1;
    count = Math.min(Math.floor(count), 60);
    tasks.push({
      title: title,
      subject: subject,
      due: dueRaw,
      dueDate: dueDate ? dateKey(dueDate) : null,
      dueDays: dueDate ? daysBetween(today, dueDate) : null,
      count: count,
      unit: String((t && t.unit) || '').trim().slice(0, 30) || null,
      done: 0,
      blocks: 0,
    });
  }
  if (!tasks.length) {
    return { ok: false, error: skippedDone ? 'all_tasks_done' : 'need_tasks', skipped_done: skippedDone };
  }

  const freeInput = Array.isArray(input.free_days) && input.free_days.length ? input.free_days : DEFAULT_FREE_DAYS;
  const freeList = freeInput
    .map((d) => String(d || '').trim().slice(0, 3).toLowerCase())
    .filter((d) => WEEKDAYS.some((w) => w.toLowerCase() === d));
  const classList = (Array.isArray(input.classes) ? input.classes : [])
    .map((c) => ({ day: String((c && c.day) || '').trim().slice(0, 3).toLowerCase(), time: toMin(c && c.time), subject: String((c && c.subject) || '').trim().slice(0, 60) }))
    .filter((c) => c.day && c.time != null && WEEKDAYS.some((w) => w.toLowerCase() === c.day))
    .sort((a, b) => a.time - b.time);

  let hours = Number(input.hours_per_day);
  if (!isFinite(hours) || hours <= 0) hours = 3;
  hours = Math.min(Math.max(hours, 1), 10);
  const maxBlocksPerDay = Math.max(1, Math.floor(hours));

  const days = [];
  for (let i = 0; i < PLAN_HORIZON_DAYS; i++) {
    const dt = addDays(today, i);
    const wd = weekdayOf(dt);
    const wdKey = wd.toLowerCase();
    const isFree = freeList.length ? freeList.indexOf(wdKey) >= 0 : true;
    const dayClasses = classList.filter((c) => c.day === wdKey);
    if (!isFree && !dayClasses.length) continue;
    let start = FREE_START_MIN;
    if (dayClasses.length) {
      start = roundUp5(dayClasses[dayClasses.length - 1].time + 90 + 30);
    } else if (maxBlocksPerDay > 3) {
      start = EARLIEST_START_MIN;
    }
    if (start < EARLIEST_START_MIN) start = EARLIEST_START_MIN;
    const slots = [];
    let cur = start;
    while (cur + BLOCK_MIN <= DAY_END_MIN && slots.length < maxBlocksPerDay) {
      slots.push(cur);
      cur += BLOCK_MIN + BREAK_MIN;
    }
    days.push({ date: dt, wd: wd, key: dateKey(dt), isFree: isFree, classes: dayClasses, start: start, slots: slots });
  }

  // Order tasks so one subject's units stay together: no interleaving between subjects.
  const groups = new Map();
  tasks.forEach((t, i) => {
    const key = String(t.subject || t.title).toLowerCase();
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push({ t: t, i: i });
  });
  const groupList = Array.from(groups.values());
  for (const g of groupList) {
    g.sort((a, b) => ((a.t.dueDays == null ? 9999 : a.t.dueDays) - (b.t.dueDays == null ? 9999 : b.t.dueDays)) || (a.i - b.i));
  }
  groupList.sort((a, b) => {
    const da = a[0].t.dueDays == null ? 9999 : a[0].t.dueDays;
    const db = b[0].t.dueDays == null ? 9999 : b[0].t.dueDays;
    return (da - db) || (a[0].i - b[0].i);
  });
  const ordered = [];
  for (const g of groupList) for (const x of g) ordered.push(x.t);

  const totalSlots = days.reduce((n, d) => n + d.slots.length, 0);
  const totalUnits = ordered.reduce((n, t) => n + t.count, 0);
  const plan = [];
  let slotIndex = 0;
  let cursor = 0;

  for (const day of days) {
    const blocks = [];
    for (const startMin of day.slots) {
      while (cursor < ordered.length && ordered[cursor].done >= ordered[cursor].count) cursor++;
      if (cursor >= ordered.length) break;
      const pick = ordered[cursor];
      const left = pick.count - pick.done;
      const remainingUnits = ordered.reduce((n, t) => n + (t.count - t.done), 0);
      const slotsLeft = totalSlots - slotIndex;
      let take = 1;
      if (remainingUnits > slotsLeft) take = Math.max(1, Math.ceil(remainingUnits / slotsLeft));
      take = Math.min(take, left);
      const first = pick.done + 1;
      const last = pick.done + take;
      pick.done += take;
      pick.blocks += 1;
      let label = pick.title;
      if (pick.count > 1) {
        const unit = capFirst(pick.unit || (lang === 'ar' ? 'وحدة' : 'part'));
        const of = lang === 'ar' ? 'من' : 'of';
        label = take > 1
          ? pick.title + ' — ' + unit + ' ' + first + '\u2013' + last + ' ' + of + ' ' + pick.count
          : pick.title + ' — ' + unit + ' ' + first + ' ' + of + ' ' + pick.count;
      }
      const dueWhy = pick.dueDays == null
        ? (lang === 'ar' ? 'مفيش ميعاد محدد، فبنقسّمه بالتساوى' : 'no fixed due date, so it is spread evenly')
        : (lang === 'ar'
          ? 'ميعاد التسليم ' + (pick.dueDays === 0 ? 'النهاردة' : pick.dueDays === 1 ? 'بكرة' : 'بعد ' + pick.dueDays + ' يوم')
          : 'due ' + (pick.dueDays === 0 ? 'today' : pick.dueDays === 1 ? 'tomorrow' : 'in ' + pick.dueDays + ' days'));
      const lastClass = day.classes.length ? day.classes[day.classes.length - 1] : null;
      const dayWhy = lastClass
        ? (lang === 'ar'
          ? 'بعد آخر محاضرة (' + (lastClass.subject || 'محاضرة') + ' ' + toHhmm(lastClass.time) + ')'
          : 'after your last class (' + (lastClass.subject || 'class') + ' ' + toHhmm(lastClass.time) + ')')
        : (lang === 'ar' ? 'يوم فاضى' : 'free day');
      blocks.push({
        start: toHhmm(startMin),
        end: toHhmm(startMin + BLOCK_MIN),
        minutes: BLOCK_MIN,
        task: label,
        title: pick.title,
        subject: pick.subject || undefined,
        units: take,
        progress: pick.count > 1 ? first + '-' + last + '/' + pick.count : null,
        how: lang === 'ar' ? 'تفهم النقطة الأول وبعدين مثال محلول' : 'understand the point first, then a worked example',
        why: dayWhy + ' — ' + dueWhy,
      });
      slotIndex += 1;
    }
    if (blocks.length) plan.push({ day: day.wd, date: day.key, blocks: blocks });
  }

  const totalBlocks = plan.reduce((n, d) => n + d.blocks.length, 0);
  const leftOut = tasks.filter((t) => t.done === 0);
  const nearest = tasks.slice().sort((a, b) => (a.dueDays == null ? 9999 : a.dueDays) - (b.dueDays == null ? 9999 : b.dueDays))[0];

  let notes;
  if (lang === 'ar') {
    notes = 'خطة ' + plan.length + ' يوم، ' + totalBlocks + ' بلوك مذاكرة (' + BLOCK_MIN + ' دقيقة + ' + BREAK_MIN + ' راحة).';
    if (nearest && nearest.dueDays != null) {
      notes += ' بدأت بالأقرب: ' + nearest.title + (nearest.dueDays === 0 ? ' (النهاردة)' : nearest.dueDays === 1 ? ' (بكرة)' : ' (بعد ' + nearest.dueDays + ' يوم)') + '.';
    }
    notes += ' كل بلوك: تفهم النقطة الأول بمثال محلول، ومفيش فجوة تتساب.';
    if (leftOut.length) notes += ' فيه ' + leftOut.length + ' شغلة ملقيتلهاش وقت (' + leftOut.map((t) => t.title).join('، ') + ')، محتاج أيام أو ساعات أكتر.';
  } else {
    notes = plan.length + (plan.length === 1 ? ' day, ' : ' days, ') + totalBlocks + (totalBlocks === 1 ? ' study block (' : ' study blocks (') + BLOCK_MIN + ' min + ' + BREAK_MIN + ' min break).';
    if (nearest && nearest.dueDays != null) notes += ' Started with the nearest: ' + nearest.title + '.';
    notes += ' Each block: understand the point first with a worked example, leave no gaps.';
    if (leftOut.length) notes += ' ' + leftOut.length + ' task(s) did not fit: ' + leftOut.map((t) => t.title).join(', ') + '. Add days or hours.';
  }

  return {
    ok: true,
    lang: lang,
    plan: plan,
    notes: notes,
    tasks: tasks.map((t) => ({
      title: t.title,
      subject: t.subject || null,
      due: t.due || null,
      due_date: t.dueDate,
      due_in_days: t.dueDays,
      count: t.count,
      unit: t.unit,
      scheduled_units: t.done,
      blocks: t.blocks,
    })),
    totals: {
      days: plan.length,
      blocks: totalBlocks,
      study_minutes: totalBlocks * BLOCK_MIN,
      skipped_done: skippedDone,
      units_total: totalUnits,
      units_scheduled: tasks.reduce((n, t) => n + t.done, 0),
      unscheduled: leftOut.map((t) => t.title),
    },
  };
}

async function planNotesAI(built) {
  if (!OPENAI_API_KEY || !built || !built.plan.length) return null;
  const lang = built.lang;
  const rules = STUDY_RULES.map((r) => '- ' + r).join('\n');
  const sys = (lang === 'ar'
    ? 'انت مساعد مذاكرة لطالب هندسة. بتكتب ملاحظات قصيرة جدا (سطرين بالكتير) بالعربى المصرى عن الجدول اللى اتبنى، وماشى على القواعد دى بالحرف:\n'
    : 'You are a study assistant for an engineering student. Write two short sentences of advice about the plan, following these rules exactly:\n') + rules + '\n' + (lang === 'ar' ? 'رد بـJSON فيه مفتاح notes بس.' : 'Reply with JSON containing only the key notes.');
  const summary = {
    days: built.plan.map((d) => ({ day: d.day, date: d.date, blocks: d.blocks.map((b) => ({ start: b.start, minutes: b.minutes, task: b.task })) })),
    tasks: built.tasks,
    totals: built.totals,
  };
  const ac = new AbortController();
  const timer = setTimeout(() => ac.abort(), 12000);
  try {
    const r = await fetch(OPENAI_BASE_URL.replace(/\/$/, '') + '/chat/completions', {
      method: 'POST',
      headers: { 'content-type': 'application/json', authorization: 'Bearer ' + OPENAI_API_KEY },
      body: JSON.stringify({
        model: OPENAI_MODEL,
        temperature: 0.4,
        max_tokens: 300,
        response_format: { type: 'json_object' },
        messages: [
          { role: 'system', content: sys },
          { role: 'user', content: 'Study plan JSON:\n' + JSON.stringify(summary).slice(0, 4000) + '\n\nReply with JSON: {"notes": string}' },
        ],
      }),
      signal: ac.signal,
    });
    if (!r.ok) return null;
    const data = await r.json();
    const txt = data && data.choices && data.choices[0] && data.choices[0].message ? data.choices[0].message.content : '';
    if (!txt) return null;
    const parsed = JSON.parse(txt);
    const notes = String((parsed && parsed.notes) || '').trim();
    if (notes.length < 8) return null;
    return notes.slice(0, 500);
  } catch (e) {
    return null;
  } finally {
    clearTimeout(timer);
  }
}

async function handlePlan(req, res) {
  const me = await requireUser(req, res);
  if (!me) return;
  const body = await readJson(req, res);
  if (!body) return;
  let built;
  try {
    built = buildPlan(body, cairoToday(new Date()));
  } catch (e) {
    return json(res, 400, { ok: false, error: 'bad_plan_request', detail: String(e.message || e).slice(0, 200) });
  }
  if (!built.ok) return json(res, 400, { ok: false, error: built.error, skipped_done: built.skipped_done || 0 });
  let notes = built.notes;
  let source = 'rules';
  if (body.ai !== false) {
    const aiNotes = await planNotesAI(built);
    if (aiNotes) { notes = aiNotes; source = 'ai'; }
  }
  return json(res, 200, {
    ok: true,
    plan: built.plan,
    notes: notes,
    notes_source: source,
    tasks: built.tasks,
    totals: built.totals,
  });
}

const server = http.createServer(async (req, res) => {
  try {
    if (req.method === 'OPTIONS') {
      res.writeHead(204, {
        'access-control-allow-origin': '*',
        'access-control-allow-headers': 'content-type, x-api-key, authorization',
        'access-control-allow-methods': 'GET, POST, PUT, DELETE, OPTIONS',
      });
      return res.end();
    }

    const url = new URL(req.url, 'http://x');
    if (req.method === 'GET' && (url.pathname === '/' || url.pathname === '/health')) {
      return json(res, 200, {
        ok: true,
        service: 'quiz-api',
        provider: GEMINI_API_KEY ? 'gemini' : 'openai',
        fallback_provider: OPENAI_API_KEY ? 'groq' : null,
        model: GEMINI_API_KEY ? MODEL : OPENAI_MODEL,
        fallback_model: OPENAI_API_KEY ? OPENAI_MODEL : null,
        key_configured: Boolean(GEMINI_API_KEY) || Boolean(OPENAI_API_KEY),
        database_configured: Boolean(DATABASE_URL),
        why_wrong: WHY_STATS,
        usage: 'POST /api/quiz {text} or {file:{mime,base64}} + optional count, lang, difficulty, level, topics, shuffle_options (every question carries topic + level, and the reply carries coverage); accounts: /api/auth/signup {email,password,username}, /api/auth/login, /api/auth/username, /api/users/search?q=, /api/friends, /api/messages; planner: POST /api/plan {tasks, free_days, classes, hours_per_day}, POST /api/plan/suggest {plan, preferences}; classes: GET/POST/DELETE /api/classes; grades: GET/POST/DELETE /api/grades; sheets: POST /api/quiz-sheet {text, questions, count}; analysis: POST /api/analysis; chat: POST /api/ask {question, history}; vision: POST /api/vision-probe {image_base64, mime, prompt}; exam: POST /api/exam-paper {sources, count, minutes, lang, level, coverage_only}',
      });
    }

    if (req.method === 'POST' && (url.pathname === '/api/auth/signup' || url.pathname === '/api/auth/login')) {
      return await handleAuth(req, res, url.pathname);
    }

    if ((req.method === 'GET' || req.method === 'PUT' || req.method === 'POST') && url.pathname === '/api/data') {
      return await handleData(req, res);
    }

    if (req.method === 'POST' && url.pathname === '/api/auth/username') {
      return await handleSetUsername(req, res);
    }

    if (req.method === 'GET' && url.pathname === '/api/users/search') {
      return await handleUsers(req, res, url);
    }

    if ((req.method === 'GET' || req.method === 'POST') && url.pathname === '/api/friends') {
      return await handleFriends(req, res);
    }

    if ((req.method === 'GET' || req.method === 'POST') && url.pathname === '/api/messages') {
      return await handleMessages(req, res, url);
    }

    if (req.method === 'POST' && url.pathname === '/api/plan') {
      return await handlePlan(req, res);
    }

    if ((req.method === 'GET' || req.method === 'POST' || req.method === 'DELETE')
        && url.pathname === '/api/classes') {
      return await handleClasses(req, res, url);
    }

    if (req.method === 'POST' && url.pathname === '/api/plan/suggest') {
      return await handlePlanSuggest(req, res);
    }

    if ((req.method === 'GET' || req.method === 'POST' || req.method === 'DELETE')
        && url.pathname === '/api/grades') {
      return await handleGrades(req, res, url);
    }

    if (req.method === 'POST' && url.pathname === '/api/analysis') {
      return await handleAnalysis(req, res);
    }

    if (req.method === 'POST' && url.pathname === '/api/quiz-sheet') {
      return await handleQuizSheet(req, res);
    }

    if (req.method === 'POST' && url.pathname === '/api/quiz-pdf') {
      if (APP_KEY && req.headers['x-api-key'] !== APP_KEY) {
        return json(res, 401, { ok: false, error: 'unauthorized' });
      }
      if (!GEMINI_API_KEY && !OPENAI_API_KEY) {
        return json(res, 503, { ok: false, error: 'server_missing_api_key', provider: PROVIDER });
      }
      let body;
      try {
        body = JSON.parse((await readBody(req)) || '{}');
      } catch (e) {
        return json(res, 400, { ok: false, error: 'invalid_json' });
      }
      let incoming = Array.isArray(body.files) ? body.files : body.file ? [body.file] : [];
      incoming = incoming.filter((f) => f && f.base64);
      if (!incoming.length) return json(res, 400, { ok: false, error: 'need_file' });
      if (incoming.length > 6) return json(res, 400, { ok: false, error: 'too_many_files', max: 6 });

      const sources = [];
      const skipped = [];
      for (const f of incoming) {
        const mime = String(f.mime || 'application/pdf').toLowerCase();
        const label = String(f.name || 'file').slice(0, 80);
        if (mime && mime !== 'application/pdf') {
          skipped.push({ name: label, error: 'unsupported_file_type', mime: mime });
          continue;
        }
        try {
          const t = await extractPdfText(f.base64);
          const qq = textQuality(t);
          if (qq.chars < 50) {
            skipped.push({ name: label, error: 'no_text_layer', chars: qq.chars });
            continue;
          }
          sources.push({
            kind: f.kind === 'sheet' ? 'sheet' : 'lecture',
            name: label,
            text: t,
            chars: qq.chars,
            puaRatio: qq.puaRatio,
            lettersRatio: qq.ratio,
          });
        } catch (e) {
          skipped.push({ name: label, error: (e && e.message) || 'pdf_failed' });
        }
      }

      if (!sources.length) {
        const first = skipped[0] || {};
        return json(res, 422, {
          ok: false,
          error: first.error === 'file_too_large' ? 'file_too_large' : 'no_text_layer',
          chars: 0,
          skipped: skipped,
        });
      }

      const totalChars = sources.reduce((n, s) => n + s.chars, 0);
      const badText = sources.find((s) => s.puaRatio > 0.02 || s.lettersRatio < 0.35);
      if (badText) {
        return json(res, 422, {
          ok: false,
          error: 'text_layer_unreadable',
          chars: totalChars,
          file: badText.name,
          letters_ratio: Number(badText.lettersRatio.toFixed(3)),
          hint: 'this PDF has no usable text mapping; send page photos instead',
          skipped: skipped,
        });
      }

      const hasSheet = sources.some((s) => s.kind === 'sheet');
      const combined = sources
        .map((s) => '=== ' + s.kind.toUpperCase() + (s.name ? ': ' + s.name : '') + ' ===\n' + s.text)
        .join('\n\n');

      const count = Math.min(Math.max(parseInt(body.count, 10) || 10, 1), 30);
      const lang = body.lang === 'en' ? 'en' : body.lang === 'ar' ? 'ar' : 'auto';
      const difficulty = ['easy', 'medium', 'hard'].indexOf(body.difficulty) >= 0 ? body.difficulty : 'medium';
      const level = LEVELS.indexOf(String(body.level || '').toLowerCase()) >= 0 ? String(body.level).toLowerCase() : difficulty;
      const topics = normTopics(body.topics);
      const shuffle = body.shuffle_options !== false;
      const avoid = Array.isArray(body.avoid) ? body.avoid.map((x) => String(x || '').trim().slice(0, 300)).filter(Boolean).slice(0, 40) : [];
      const started = Date.now();
      const ck = cacheKey(combined, lang, count, level + '|' + (topics.join(',') || '-') + '|' + (shuffle ? 'shuffled' : 'plain') + '|' + (avoid.join('~') || '-') + '|v2');
      const cachedHit = await cacheGet(ck);
      if (cachedHit) {
        return json(res, 200, Object.assign({}, cachedHit, { cached: true, ms: Date.now() - started }));
      }
      try {
        let prompt = buildPrompt({ count: count, lang: lang, difficulty: level, hasFile: false, topics: topics, avoid: avoid });
        if (hasSheet) {
          prompt += '\n\nThe source contains a problem SHEET (and maybe a lecture). Base at least two thirds of the questions on the sheet: its problems, the ideas each problem tests, and the steps needed to solve them. Use the lecture only as background for those questions.';
        }
        if (sources.length > 1) {
          prompt += '\n\nThere are ' + sources.length + ' documents. Cover all of them, but do not repeat the same question twice.';
        }
        const gen = await generateQuiz(prompt, combined, [{ text: prompt }, { text: '--- SOURCE START ---\n' + combined.slice(0, 300000) + '\n--- SOURCE END ---' }]);
        const result = gen.data;
        const questions = result.questions.slice(0, count).map((item, i) => {
          const options = (item.options || []).slice(0, 4).map((o) => String(o).trim());
          let answer = Number(item.answer);
          if (!(answer >= 0 && answer < options.length)) answer = 0;
          const arranged = arrangeOptions(options, answer, item.why_wrong, shuffle);
          const qLevel = LEVELS.indexOf(String(item.level || '').toLowerCase()) >= 0 ? String(item.level).toLowerCase() : level;
          return {
            id: i + 1,
            q: String(item.q || '').trim(),
            options: arranged.options,
            answer: arranged.answer,
            why_wrong: arranged.why_wrong,
            topic: String(item.topic || topics[0] || 'General').slice(0, 60),
            level: qLevel,
            explain: String(item.explain || '').trim(),
          };
        });
        await repairWhyWrong(questions, combined);
        const payload = {
          ok: true,
          title: result.title || body.title || 'Quiz',
          count: questions.length,
          model: gen.via === 'gemini' ? MODEL : OPENAI_MODEL,
          provider: gen.via,
          ms: Date.now() - started,
          chars: totalChars,
          files: sources.map((s) => ({ kind: s.kind, name: s.name, chars: s.chars })),
          skipped: skipped,
          text: combined.slice(0, 200000),
          coverage: buildCoverageSingle(combined.length, questions, count, topics),
          questions: questions,
        };
        await cacheSet(ck, payload);
        return json(res, 200, payload);
      } catch (e) {
        const busy = isRateLimitError(e);
        return json(res, busy ? 503 : 502, { ok: false, error: busy ? 'busy' : (e.message || 'generation_failed'), detail: e.detail || undefined });
      }
    }

    if (req.method === 'POST' && url.pathname === '/api/quiz') {
      if (APP_KEY && req.headers['x-api-key'] !== APP_KEY) {
        return json(res, 401, { ok: false, error: 'unauthorized' });
      }
      if (!GEMINI_API_KEY && !OPENAI_API_KEY) {
        return json(res, 503, { ok: false, error: 'server_missing_api_key', provider: PROVIDER });
      }
      let body;
      try {
        body = JSON.parse((await readBody(req)) || '{}');
      } catch (e) {
        return json(res, 400, { ok: false, error: 'invalid_json' });
      }
      const count = Math.min(Math.max(parseInt(body.count, 10) || 10, 1), 30);
      const lang = body.lang === 'en' ? 'en' : body.lang === 'ar' ? 'ar' : 'auto';
      const difficulty = ['easy', 'medium', 'hard'].indexOf(body.difficulty) >= 0 ? body.difficulty : 'medium';
      const level = LEVELS.indexOf(String(body.level || '').toLowerCase()) >= 0 ? String(body.level).toLowerCase() : difficulty;
      const topics = normTopics(body.topics);
      const shuffle = body.shuffle_options !== false;
      const avoid = Array.isArray(body.avoid) ? body.avoid.map((x) => String(x || '').trim().slice(0, 300)).filter(Boolean).slice(0, 40) : [];

      const parts = [];
      let hasFile = false;
      if (body.file && body.file.base64) {
        const mime = String(body.file.mime || '').toLowerCase();
        if (!ALLOWED_MIME.has(mime)) {
          return json(res, 415, { ok: false, error: 'unsupported_file_type', mime: mime });
        }
        hasFile = true;
        parts.push({ inlineData: { mimeType: mime, data: String(body.file.base64) } });
      }
      const text = typeof body.text === 'string' ? body.text.trim() : '';
      if (hasFile && PROVIDER === 'openai') {
        return json(res, 415, { ok: false, error: 'provider_text_only', hint: 'send extracted text for this provider' });
      }
      if (!hasFile && text.length < 40) {
        return json(res, 400, { ok: false, error: 'need_text_or_file' });
      }
      parts.push({ text: buildPrompt({ count: count, lang: lang, difficulty: level, hasFile: hasFile, topics: topics, avoid: avoid }) });
      if (!hasFile) parts.push({ text: '--- SOURCE START ---\n' + text.slice(0, 300000) + '\n--- SOURCE END ---' });

      const started = Date.now();
      const ck = cacheKey((hasFile ? 'FILE:' + String(body.file.base64).slice(0, 4000) : text), lang, count, level + '|' + (topics.join(',') || '-') + '|' + (shuffle ? 'shuffled' : 'plain') + '|' + (avoid.join('~') || '-') + '|v2');
      const cachedHit = await cacheGet(ck);
      if (cachedHit) {
        return json(res, 200, Object.assign({}, cachedHit, { cached: true, ms: Date.now() - started }));
      }
      try {
        const gen = await generateQuiz(buildPrompt({ count: count, lang: lang, difficulty: level, hasFile: false, topics: topics, avoid: avoid }), hasFile ? '' : text, parts);
        const result = gen.data;
        const questions = result.questions.slice(0, count).map((q, i) => {
          const options = (q.options || []).slice(0, 4).map((o) => String(o).trim());
          let answer = Number(q.answer);
          if (!(answer >= 0 && answer < options.length)) answer = 0;
          const arranged = arrangeOptions(options, answer, q.why_wrong, shuffle);
          const qLevel = LEVELS.indexOf(String(q.level || '').toLowerCase()) >= 0 ? String(q.level).toLowerCase() : level;
          return {
            id: i + 1,
            q: String(q.q || '').trim(),
            options: arranged.options,
            answer: arranged.answer,
            why_wrong: arranged.why_wrong,
            topic: String(q.topic || topics[0] || 'General').slice(0, 60),
            level: qLevel,
            explain: String(q.explain || '').trim(),
          };
        });
        await repairWhyWrong(questions, hasFile ? '' : text);
        const payload = {
          ok: true,
          title: result.title || body.title || 'Quiz',
          count: questions.length,
          model: gen.via === 'gemini' ? MODEL : OPENAI_MODEL,
          provider: gen.via,
          ms: Date.now() - started,
          coverage: buildCoverageSingle(hasFile ? 0 : text.length, questions, count, topics),
          questions: questions,
        };
        await cacheSet(ck, payload);
        return json(res, 200, payload);
      } catch (e) {
        const busy = isRateLimitError(e);
        return json(res, busy ? 503 : 502, {
          ok: false,
          error: busy ? 'busy' : (e.message || 'gemini_failed'),
          detail: e.detail || undefined,
        });
      }
    }


    // POST /api/ask: one question, one answer, for the chat inside the app
    if (req.method === 'POST' && url.pathname === '/api/ask') {
      if (APP_KEY && req.headers['x-api-key'] !== APP_KEY) {
        return json(res, 401, { ok: false, error: 'unauthorized' });
      }
      if (!GEMINI_API_KEY && !OPENAI_API_KEY) {
        return json(res, 503, { ok: false, error: 'server_missing_api_key', provider: PROVIDER });
      }
      const wait = askThrottle(req.socket && req.socket.remoteAddress);
      if (wait) return json(res, 429, { ok: false, error: 'slow_down', retry_after_seconds: wait });
      let body;
      try {
        body = JSON.parse((await readBody(req)) || '{}');
      } catch (e) {
        return json(res, 400, { ok: false, error: 'invalid_json' });
      }
      const question = typeof body.question === 'string' ? body.question.trim().slice(0, 4000) : '';
      if (!question) {
        return json(res, 400, { ok: false, error: 'need_question' });
      }
      const history = Array.isArray(body.history)
        ? body.history.slice(-12).map((m) => ({
          role: m && m.role === 'assistant' ? 'assistant' : 'user',
          content: String((m && m.content) || '').slice(0, 4000),
        })).filter((m) => m.content.length > 0)
        : [];
      const started = Date.now();
      try {
        const ai = await askAI(question, history);
        return json(res, 200, {
          ok: true,
          answer: ai.answer,
          model: ai.via === 'gemini' ? MODEL : OPENAI_MODEL,
          provider: ai.via,
          ms: Date.now() - started,
        });
      } catch (e) {
        const busy = isRateLimitError(e);
        return json(res, busy ? 503 : 502, {
          ok: false,
          error: busy ? 'busy' : (e.message || 'ask_failed'),
          detail: e.detail || undefined,
        });
      }
    }


    // POST /api/vision-probe: read a photo of handwritten working and mark it.
    // One question: {image_base64, mime} -> verdict/label/why.
    // A whole sheet: add questions: [{number, text}] -> items[] with one entry per question.
    if (req.method === 'POST' && url.pathname === '/api/vision-probe') {
      if (APP_KEY && req.headers['x-api-key'] !== APP_KEY) {
        return json(res, 401, { ok: false, error: 'unauthorized' });
      }
      if (!GEMINI_API_KEY) {
        return json(res, 503, { ok: false, error: 'server_missing_api_key', provider: PROVIDER });
      }
      const wait = askThrottle(req.socket && req.socket.remoteAddress);
      if (wait) return json(res, 429, { ok: false, error: 'slow_down', retry_after_seconds: wait });
      let body;
      try {
        body = JSON.parse((await readBody(req)) || '{}');
      } catch (e) {
        return json(res, 400, { ok: false, error: 'invalid_json' });
      }
      const img = typeof body.image_base64 === 'string' ? body.image_base64.trim() : '';
      if (!img) return json(res, 400, { ok: false, error: 'need_image_base64' });
      if (img.length > VISION_MAX_BASE64) {
        return json(res, 413, { ok: false, error: 'image_too_large', max_base64: VISION_MAX_BASE64 });
      }
      const mime = String(body.mime || 'image/jpeg').toLowerCase();
      if (VISION_MIMES.indexOf(mime) < 0) {
        return json(res, 400, { ok: false, error: 'bad_mime', allowed: VISION_MIMES });
      }
      const sheet = Array.isArray(body.questions)
        ? body.questions.slice(0, 30).map((q, i) => {
          if (q && typeof q === 'object') {
            const n = Number(q.number);
            return { number: Number.isFinite(n) ? n : i + 1, text: String(q.text || '').slice(0, 500) };
          }
          return { number: i + 1, text: String(q || '').slice(0, 500) };
        })
        : null;
      const started = Date.now();
      let calls = 0;
      try {
        if (sheet && sheet.length) {
          const list = sheet.map((q) => 'Q' + q.number + (q.text ? ': ' + q.text : '')).join('\n');
          const prompt = ((typeof body.prompt === 'string' && body.prompt.trim()) ? body.prompt.trim() + '\n\n' : VISION_SHEET_PROMPT + '\n\nQUESTIONS:\n') + list;
          const first = await visionGenerate(img, mime, prompt, VISION_SHEET_SCHEMA);
          calls++;
          let items = [];
          try {
            const parsed = JSON.parse(first.text);
            items = Array.isArray(parsed.questions) ? parsed.questions : [];
          } catch (e) {
            items = [];
          }
          items = items.map((it, i) => {
            const num = Number(it && it.number);
            const label = it && VISION_LABELS.indexOf(it.label) >= 0 ? it.label : null;
            const verdict = it && ['right', 'wrong', 'unreadable'].indexOf(it.verdict) >= 0
              ? it.verdict : (label ? (label === 'correct' ? 'right' : 'wrong') : null);
            return {
              number: Number.isFinite(num) ? num : i + 1,
              wrote: String((it && it.wrote) || '').slice(0, 400),
              verdict: verdict,
              label: label,
              why: String((it && it.why) || '').slice(0, 400),
            };
          });
          const wrongOnes = items.filter((it) => it.verdict === 'wrong');
          if (wrongOnes.length) {
            const second = await visionGenerate(img, mime, prompt, VISION_SHEET_SCHEMA);
            calls++;
            let again = [];
            try {
              const parsed2 = JSON.parse(second.text);
              again = Array.isArray(parsed2.questions) ? parsed2.questions : [];
            } catch (e) {
              again = [];
            }
            items = items.map((it) => {
              if (it.verdict !== 'wrong') return it;
              const match = again.filter((x) => Number(x && x.number) === it.number)[0];
              const label2 = match && VISION_LABELS.indexOf(match.label) >= 0 ? match.label : null;
              const verdict2 = match && ['right', 'wrong', 'unreadable'].indexOf(match.verdict) >= 0 ? match.verdict : null;
              const rec = reconcileVerdict({ verdict: 'wrong', label: it.label, why: it.why }, { verdict: verdict2, label: label2, why: String((match && match.why) || '') });
              return {
                number: it.number,
                wrote: it.wrote,
                verdict: rec.verdict,
                label: rec.label,
                why: rec.why || it.why,
              };
            });
          }
          return json(res, 200, {
            ok: true,
            mode: 'sheet',
            items: items,
            label_vocabulary: VISION_LABELS,
            verdicts: ['right', 'wrong', 'needs_review', 'unreadable'],
            calls: calls,
            model: MODEL,
            provider: 'gemini',
            ms: Date.now() - started,
          });
        }

        const prompt = ((typeof body.prompt === 'string' && body.prompt.trim()) ? body.prompt.trim() : VISION_PROMPT).slice(0, 4000);
        const first = await visionGenerate(img, mime, prompt);
        calls++;
        const firstParsed = parseVisionText(first.text);
        let secondParsed = null;
        if (firstParsed.verdict === 'wrong') {
          const second = await visionGenerate(img, mime, prompt);
          calls++;
          secondParsed = parseVisionText(second.text);
        }
        const rec = reconcileVerdict(firstParsed, secondParsed);
        return json(res, 200, {
          ok: true,
          mode: 'question',
          text: first.text,
          verdict: rec.verdict,
          label: rec.label,
          why: rec.why,
          reviewed: rec.reviewed,
          label_vocabulary: VISION_LABELS,
          verdicts: ['right', 'wrong', 'needs_review', 'unreadable'],
          calls: calls,
          model: MODEL,
          provider: 'gemini',
          ms: Date.now() - started,
          finish_reason: first.finish,
        });
      } catch (e) {
        if (e && e.status) {
          return json(res, e.status, {
            ok: false,
            status: e.status,
            error: 'provider_error',
            provider_body: e.detail || null,
            model: MODEL,
            calls: calls,
            ms: Date.now() - started,
          });
        }
        const timedOut = e && (e.name === 'AbortError' || String(e.message || '').indexOf('aborted') >= 0);
        return json(res, timedOut ? 504 : 502, {
          ok: false,
          error: timedOut ? 'timeout' : 'probe_failed',
          detail: String((e && e.message) || e).slice(0, 300),
          calls: calls,
        });
      }
    }


    // POST /api/exam-paper: one paper from many sources, with honest coverage
    if (req.method === 'POST' && url.pathname === '/api/exam-paper') {
      if (APP_KEY && req.headers['x-api-key'] !== APP_KEY) {
        return json(res, 401, { ok: false, error: 'unauthorized' });
      }
      if (!GEMINI_API_KEY && !OPENAI_API_KEY) {
        return json(res, 503, { ok: false, error: 'server_missing_api_key', provider: PROVIDER });
      }
      const auth = readToken(req.headers.authorization);
      const wait = auth ? aiThrottle(auth.userId, 'exam_paper', 60000, 20) : askThrottle(req.socket && req.socket.remoteAddress);
      if (wait) return json(res, 429, { ok: false, error: 'slow_down', retry_after_seconds: wait });
      let body;
      try {
        body = JSON.parse((await readBody(req)) || '{}');
      } catch (e) {
        return json(res, 400, { ok: false, error: 'bad_request', message: 'invalid_json' });
      }
      const rawSources = Array.isArray(body.sources) ? body.sources : [];
      if (!rawSources.length) return json(res, 400, { ok: false, error: 'no_sources', message: 'sources must be 1-12 entries' });
      if (rawSources.length > 12) return json(res, 400, { ok: false, error: 'bad_request', message: 'at most 12 sources' });
      const sources = [];
      let total = 0;
      for (const src of rawSources) {
        const text = String((src && src.text) || '');
        if (!text.trim()) return json(res, 400, { ok: false, error: 'no_sources', message: 'a source was empty' });
        if (text.length > 60000) return json(res, 413, { ok: false, error: 'too_large', message: 'each source is limited to 60000 characters' });
        total += text.length;
        if (total > 200000) return json(res, 413, { ok: false, error: 'too_large', message: 'sources are limited to 200000 characters in total' });
        sources.push({
          name: String((src && src.name) || 'source ' + (sources.length + 1)).slice(0, 120),
          topic: String((src && src.topic) || '').slice(0, 60) || undefined,
          text: text,
        });
      }
      const count = Math.min(Math.max(parseInt(body.count, 10) || 5, 5), 60);
      const minutes = Math.min(Math.max(parseInt(body.minutes, 10) || 60, 5), 300);
      const lang = body.lang === 'ar' ? 'ar' : 'en';
      const level = ['easy', 'medium', 'hard'].indexOf(body.level) >= 0 ? body.level : 'medium';
      const coverageOnly = body.coverage_only === true;
      const requestedTopics = Array.isArray(body.topics) ? body.topics.map((t) => String(t || '').slice(0, 60)).filter(Boolean) : [];
      const started = Date.now();

      if (coverageOnly) {
        const cov = buildCoverage(sources, [], count, requestedTopics);
        return json(res, 200, {
          ok: true,
          title: 'Coverage check',
          questions: [],
          coverage: cov,
          calls: 0,
          model: MODEL,
          provider: PROVIDER === 'openai' ? 'groq' : 'gemini',
          ms: Date.now() - started,
        });
      }

      const prompt = examPrompt(sources, count, minutes, lang, level);
      const joined = sources.map((src) => String(src.text || '').slice(0, 60000)).join('\n\n').slice(0, 300000);
      try {
        const maxPerSource = sources.length > 1 ? Math.max(Math.ceil(count / sources.length), Math.ceil(count * 0.4)) : count;
        const perSource = {};
        const seen = {};
        const questions = [];
        let calls = 0;
        let title = '';
        let via = '';
        const absorb = (data, noCap) => {
          if (!data) return;
          if (!title && data.title) title = String(data.title);
          const raw = Array.isArray(data.questions) ? data.questions : [];
          for (let i = 0; i < raw.length && questions.length < count; i++) {
            const q = raw[i] || {};
            const options = (q.options || []).slice(0, 4).map((o) => String(o).trim());
            if (!String(q.q || '').trim() || options.length < 2) continue;
            const qkey = String(q.q).toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim().slice(0, 120);
            if (qkey && seen[qkey]) continue;
            let answer = Number(q.answer);
            if (!(answer >= 0 && answer < options.length)) answer = 0;
            const srcName = String(q.source || '').slice(0, 120);
            const skey = srcName.toLowerCase();
            if (!noCap && sources.length > 1 && (perSource[skey] || 0) >= maxPerSource) continue;
            perSource[skey] = (perSource[skey] || 0) + 1;
            if (qkey) seen[qkey] = 1;
            const arranged = arrangeOptions(options, answer, q.why_wrong, body.shuffle_options !== false);
            const fig = q.figure && typeof q.figure === 'object' ? q.figure : null;
            const figType = fig && ['axes', 'flow', 'cycle', 'tree', 'layers', 'labeled', 'table'].indexOf(String(fig.type)) >= 0 ? String(fig.type) : '';
            const item = {
              id: questions.length + 1,
              q: String(q.q).trim(),
              options: arranged.options,
              answer: arranged.answer,
              why_wrong: arranged.why_wrong,
              topic: String(q.topic || srcName || 'General').slice(0, 60),
              level: ['easy', 'medium', 'hard'].indexOf(q.level) >= 0 ? q.level : level,
              source: srcName || (sources[0] && sources[0].name) || 'source 1',
              explain: String(q.explain || '').trim(),
            };
            if (figType) {
              item.figure = {
                type: figType,
                title: String(fig.title || '').slice(0, 60),
                labels: Array.isArray(fig.labels) ? fig.labels.slice(0, 5).map((l) => String(l).slice(0, 28)) : [],
              };
            }
            questions.push(item);
          }
        };
        const gen = await generateQuiz(prompt, joined, [{ text: prompt }], EXAM_SCHEMA);
        calls++;
        via = gen.via || via;
        absorb(gen.data);
        // one top-up call when the first pass came back short
        if (questions.length < count && questions.length > 0) {
          const need = count - questions.length;
          const ask = examPrompt(sources, need, minutes, lang, level)
            + '\n\nThe paper already has these questions. Write ' + need + ' more, different from all of them:\n'
            + questions.map((q, i) => (i + 1) + '. ' + q.q).join('\n');
          try {
            const gen2 = await generateQuiz(ask, joined, [{ text: ask }], EXAM_SCHEMA);
            calls++;
            via = gen2.via || via;
            absorb(gen2.data, true);
          } catch (e2) {
            if (!questions.length) throw e2;
          }
        }
        if (!questions.length) {
          return json(res, 502, { ok: false, error: 'bad_shape', message: 'the model did not return usable questions' });
        }
        await repairWhyWrong(questions, joined);
        const coverage = buildCoverage(sources, questions, count, requestedTopics);
        return json(res, 200, {
          ok: true,
          title: String(title || 'Exam paper').slice(0, 120),
          questions: questions,
          coverage: coverage,
          calls: calls,
          model: via === 'gemini' ? MODEL : OPENAI_MODEL,
          provider: via,
          ms: Date.now() - started,
        });
      } catch (e) {
        if (e && e.status) {
          return json(res, e.status, { ok: false, error: 'provider_error', provider_body: e.detail || null, model: MODEL, ms: Date.now() - started });
        }
        const busy = isRateLimitError(e);
        return json(res, busy ? 429 : 502, {
          ok: false,
          error: busy ? 'slow_down' : 'generation_failed',
          message: String((e && e.message) || 'failed').slice(0, 200),
          ms: Date.now() - started,
        });
      }
    }

    return json(res, 404, { ok: false, error: 'not_found' });
  } catch (e) {
    return json(res, 500, { ok: false, error: 'server_error', detail: String(e && e.message) });
  }
});

server.listen(PORT, () => {
  console.log('quiz-api listening on ' + PORT + ' model=' + MODEL + ' key=' + (GEMINI_API_KEY ? 'set' : 'missing'));
});
