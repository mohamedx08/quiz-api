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
const PROVIDER = process.env.AI_PROVIDER || (GEMINI_API_KEY ? 'gemini' : (OPENAI_API_KEY ? 'openai' : 'gemini'));
const APP_KEY = process.env.APP_KEY || '';
const MAX_BODY = 14 * 1024 * 1024;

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
    'access-control-allow-headers': 'content-type, x-api-key',
    'access-control-allow-methods': 'GET, POST, OPTIONS',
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

function buildPrompt({ count, lang, difficulty, hasFile }) {
  const langLine =
    lang === 'en'
      ? 'Write every question, option and explanation in English.'
      : 'Write every question, option and explanation in Arabic (Egyptian-friendly Modern Standard Arabic is fine). Keep technical terms in English where that is how they are taught.';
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
    'Rules:',
    '- Exactly 4 options per question, exactly one correct.',
    '- Distractors must be plausible and based on common mistakes.',
    '- Mix question types: definitions, calculations, and "which of the following" style.',
    '- If the source has numbers or formulas, at least a third of the questions should require using them.',
    '- Keep each question self-contained and unambiguous.',
    '- Add a short explanation (1-2 sentences) saying why the answer is right.',
    '- Do not invent material that is not in the source.',
    langLine,
  ].join('\n');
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
        },
        required: ['q', 'options', 'answer', 'explain'],
      },
    },
  },
  required: ['title', 'questions'],
};

async function callGemini(parts) {
  const url = 'https://generativelanguage.googleapis.com/v1beta/models/' + encodeURIComponent(MODEL) + ':generateContent';
  const payload = {
    contents: [{ role: 'user', parts: parts }],
    generationConfig: {
      temperature: 0.7,
      responseMimeType: 'application/json',
      responseSchema: RESPONSE_SCHEMA,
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

async function callOpenAI(prompt, sourceText) {
  const url = OPENAI_BASE_URL.replace(/\/$/, '') + '/chat/completions';
  const payload = {
    model: OPENAI_MODEL,
    temperature: 0.7,
    response_format: { type: 'json_object' },
    messages: [
      { role: 'system', content: 'You write quiz questions and reply with JSON only.' },
      { role: 'user', content: prompt + '\n\nReply with JSON: {"title": string, "questions": [{"q": string, "options": [4 strings], "answer": number, "explain": string}]}\n\n--- SOURCE START ---\n' + sourceText.slice(0, 60000) + '\n--- SOURCE END ---' },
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

const server = http.createServer(async (req, res) => {
  try {
    if (req.method === 'OPTIONS') {
      res.writeHead(204, {
        'access-control-allow-origin': '*',
        'access-control-allow-headers': 'content-type, x-api-key',
        'access-control-allow-methods': 'GET, POST, OPTIONS',
      });
      return res.end();
    }

    const url = new URL(req.url, 'http://x');
    if (req.method === 'GET' && (url.pathname === '/' || url.pathname === '/health')) {
      return json(res, 200, {
        ok: true,
        service: 'quiz-api',
        provider: PROVIDER,
        model: PROVIDER === 'openai' ? OPENAI_MODEL : MODEL,
        key_configured: PROVIDER === 'openai' ? Boolean(OPENAI_API_KEY) : Boolean(GEMINI_API_KEY),
        usage: 'POST /api/quiz {text} or {file:{mime,base64}} + optional count, lang, difficulty',
      });
    }

    if (req.method === 'POST' && url.pathname === '/api/quiz') {
      if (APP_KEY && req.headers['x-api-key'] !== APP_KEY) {
        return json(res, 401, { ok: false, error: 'unauthorized' });
      }
      if (PROVIDER === 'openai' ? !OPENAI_API_KEY : !GEMINI_API_KEY) {
        return json(res, 503, { ok: false, error: 'server_missing_api_key', provider: PROVIDER });
      }
      let body;
      try {
        body = JSON.parse((await readBody(req)) || '{}');
      } catch (e) {
        return json(res, 400, { ok: false, error: 'invalid_json' });
      }
      const count = Math.min(Math.max(parseInt(body.count, 10) || 10, 1), 30);
      const lang = body.lang === 'en' ? 'en' : 'ar';
      const difficulty = ['easy', 'medium', 'hard'].indexOf(body.difficulty) >= 0 ? body.difficulty : 'medium';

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
      parts.push({ text: buildPrompt({ count: count, lang: lang, difficulty: difficulty, hasFile: hasFile }) });
      if (!hasFile) parts.push({ text: '--- SOURCE START ---\n' + text.slice(0, 300000) + '\n--- SOURCE END ---' });

      const started = Date.now();
      try {
        const result = PROVIDER === 'openai'
          ? await callOpenAI(buildPrompt({ count: count, lang: lang, difficulty: difficulty, hasFile: false }), hasFile ? '' : text)
          : await callGemini(parts);
        const questions = result.questions.slice(0, count).map((q, i) => ({
          id: i + 1,
          q: String(q.q || '').trim(),
          options: (q.options || []).slice(0, 4).map((o) => String(o).trim()),
          answer: Number(q.answer),
          explain: String(q.explain || '').trim(),
        }));
        return json(res, 200, {
          ok: true,
          title: result.title || body.title || 'Quiz',
          count: questions.length,
          model: PROVIDER === 'openai' ? OPENAI_MODEL : MODEL,
          provider: PROVIDER,
          ms: Date.now() - started,
          questions: questions,
        });
      } catch (e) {
        return json(res, 502, {
          ok: false,
          error: e.message || 'gemini_failed',
          detail: e.detail || undefined,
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
