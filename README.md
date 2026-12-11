# quiz-api

Free server for the study app: takes a lecture or problem sheet and returns ready-made
multiple-choice quiz questions. Running in production at
https://quiz-api-hn9x.onrender.com on Render's free plan, using Groq's free tier
(model `openai/gpt-oss-120b`). No paid anything.

## Endpoints

`GET /health`

```json
{ "ok": true, "provider": "openai", "model": "openai/gpt-oss-120b", "key_configured": true }
```

`POST /api/quiz` with `content-type: application/json` (and `x-api-key` when `APP_KEY` is set).

```json
{ "text": "full lecture text ...", "count": 10, "lang": "ar", "difficulty": "medium" }
```

| field | required | notes |
| --- | --- | --- |
| `text` | yes (current provider) | lecture or sheet text, at least 40 characters |
| `count` | no | 1-30, default 10 |
| `lang` | no | `ar` (default) or `en` |
| `difficulty` | no | `easy`, `medium` (default), `hard` |

Response:

```json
{
  "ok": true,
  "title": "اختبار في الميكانيكا الهندسية - السكون",
  "count": 6,
  "model": "openai/gpt-oss-120b",
  "provider": "openai",
  "ms": 3859,
  "questions": [
    { "id": 1, "q": "...", "options": ["...", "...", "...", "..."], "answer": 0, "explain": "..." }
  ]
}
```

`answer` is the zero-based index of the correct option. Errors return
`{ "ok": false, "error": "code", "detail": "..." }`.

## Providers

Two providers are supported; the server picks one from env vars.

- Groq / any OpenAI-compatible endpoint: `AI_PROVIDER=openai`, `OPENAI_API_KEY`,
  `OPENAI_BASE_URL` (default `https://api.groq.com/openai/v1`), `OPENAI_MODEL`
  (default `llama-3.3-70b-versatile`). Text only: send the extracted lecture text.
- Gemini: `GEMINI_API_KEY` and optional `GEMINI_MODEL`. This one also accepts a PDF or
  photo of a sheet as `{"file": {"mime": ..., "base64": ...}}`, but Google's free tier
  rejected our project, so it is unused.

## Deploy notes

Render free web services sleep after ~15 minutes idle; `.github/workflows/keep-warm.yml`
pings `/health` every 10 minutes to keep it awake.

## Accounts and cross-device sync

Same server, same base URL. JSON in, JSON out. Tokens last 180 days.

`POST /api/auth/signup` `{ "email": "...", "password": "..." }` -> `{ "ok": true, "user_id": 1, "token": "..." }`
`POST /api/auth/login` `{ "email": "...", "password": "..." }` -> `{ "ok": true, "user_id": 1, "token": "..." }`
`GET /api/data` with `Authorization: Bearer <token>` -> `{ "ok": true, "data": {...}, "updated_at": "..." }`
`PUT /api/data` with `Authorization: Bearer <token>` and `{ "data": {...} }` -> `{ "ok": true, "updated_at": "..." }`

`PUT` replaces the whole document (last write wins, max 2 MB), so a client should send its
full state and can compare `updated_at` before writing. Needs `DATABASE_URL` (Postgres,
currently a free Neon project) and `TOKEN_SECRET`; both answer `server_missing_database` /
unsigned tokens without them.
