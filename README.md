# quiz-api

Free server for the study app: takes a lecture or problem sheet (text, PDF or a photo)
and returns ready-made multiple-choice quiz questions. Runs on the Google Gemini API
free tier, so it costs nothing.

## Endpoints

`GET /health`

```json
{ "ok": true, "service": "quiz-api", "model": "gemini-3.5-flash-lite", "key_configured": true }
```

`POST /api/quiz` with `content-type: application/json` (and `x-api-key` when the server
has `APP_KEY` set).

Text lecture:

```json
{ "text": "full lecture text ...", "count": 10, "lang": "ar", "difficulty": "medium" }
```

File (PDF or photo of a sheet), base64:

```json
{ "file": { "mime": "application/pdf", "base64": "JVBERi0xLjQ..." }, "count": 10, "lang": "ar" }
```

| field | required | notes |
| --- | --- | --- |
| `text` | one of text/file | at least 40 characters |
| `file` | one of text/file | `{mime, base64}`; pdf, txt, png, jpeg, webp, heic |
| `count` | no | 1-30, default 10 |
| `lang` | no | `ar` (default) or `en` |
| `difficulty` | no | `easy`, `medium` (default), `hard` |

Response:

```json
{
  "ok": true,
  "title": "Statics - Moments and Equilibrium",
  "count": 10,
  "model": "gemini-3.5-flash-lite",
  "ms": 9123,
  "questions": [
    { "id": 1, "q": "Which of the following ...", "options": ["...", "...", "...", "..."], "answer": 2, "explain": "Because ..." }
  ]
}
```

`answer` is the zero-based index of the correct option. Errors return
`{ "ok": false, "error": "code", "detail": "..." }`.

## Run

```bash
GEMINI_API_KEY=xxx npm start
```

Environment: `GEMINI_API_KEY` (required), `GEMINI_MODEL`, `APP_KEY` (optional shared secret).
