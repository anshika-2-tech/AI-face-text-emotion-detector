# Emotion Detector

A modern web app that detects emotions from your **face** (webcam) or **text** input.

## Project Structure

```
emotion-detection/
├── frontend/
│   ├── index.html      # UI
│   ├── style.css       # Styles
│   └── app.js          # Frontend logic
├── backend/
│   ├── app.py          # Flask API
│   ├── face_detector.py
│   ├── text_analyzer.py
│   └── requirements.txt
└── README.md
```

---

## Local Setup

### Backend

```bash
cd emotion-detection/backend

# Create and activate a virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Download TextBlob corpora (one-time)
python -m textblob.download_corpora

# Run the server
python app.py
```

The API will be available at `http://localhost:5000`.

### Frontend

Open `frontend/index.html` directly in a browser, **or** serve it with any static server:

```bash
# Using Python
cd emotion-detection/frontend
python -m http.server 8080
```

Then visit `http://localhost:8080`.

> By default the frontend points to `http://localhost:5000`. To change this, set `window.ENV_API_BASE` before `app.js` loads, or update the `API_BASE` constant in `app.js`.

---

## API Reference

### `POST /detect-face`

| Field  | Type            | Description          |
|--------|-----------------|----------------------|
| image  | multipart file  | JPEG or PNG image    |

**Response**
```json
{
  "emotion": "happy",
  "confidence": 0.92,
  "all_emotions": { "happy": 0.92, "neutral": 0.05, ... }
}
```

---

### `POST /detect-text`

```json
{ "text": "I am so happy today!" }
```

**Response**
```json
{
  "emotion": "joy",
  "confidence": 0.87,
  "polarity": 0.625,
  "subjectivity": 0.6
}
```

---

## Deployment

### Backend → Render

1. Push the `backend/` folder to a GitHub repo.
2. Create a new **Web Service** on [Render](https://render.com).
3. Set:
   - Build command: `pip install -r requirements.txt && python -m textblob.download_corpora`
   - Start command: `gunicorn app:app`
4. Add environment variables:
   - `ALLOWED_ORIGINS` → your Vercel frontend URL (e.g. `https://your-app.vercel.app`)
   - `FLASK_ENV` → `production`

### Frontend → Vercel

1. Push the `frontend/` folder to a GitHub repo.
2. Import it on [Vercel](https://vercel.com) as a static site.
3. Add an environment variable or edit `app.js` to point `API_BASE` at your Render backend URL.

---

## Environment Variables

| Variable         | Default                  | Description                        |
|------------------|--------------------------|------------------------------------|
| `PORT`           | `5000`                   | Port the Flask server listens on   |
| `FLASK_ENV`      | `production`             | Set to `development` for debug mode|
| `ALLOWED_ORIGINS`| `*`                      | CORS allowed origins               |
