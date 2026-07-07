# AI Symptom Checker

An AI-powered symptom checker that uses machine learning (Decision Tree classifier) to help identify possible health conditions based on reported symptoms.

## Features

- **Searchable Symptom Dropdown** - Select from 96 known symptoms with a live search filter
- **Relevant Follow-up Questions** - The system only asks questions related to the selected symptom's body area
- **ML-based Diagnosis** - Uses a Decision Tree classifier trained on medical data
- **Severity Assessment** - Evaluates symptom severity based on duration and type
- **Precaution Recommendations** - Provides actionable health precautions

## Tech Stack

| Component | Technology |
|-----------|------------|
| Backend | Python, FastAPI, scikit-learn, pandas |
| Frontend | Next.js 16, React 19, TypeScript, Tailwind CSS v4 |
| ML Model | DecisionTreeClassifier with cross-validation |

## Project Structure

```
symptom-checker/
├── backend/
│   ├── api.py                  # FastAPI server (port 8000)
│   ├── chatbot.py              # ML models + symptom data
│   ├── data/
│   │   ├── symptom-checker/    # Training/Testing CSVs
│   │   └── chatbot-symptom-description/  # Severity, descriptions, precautions
│   ├── .venv/                  # Python virtual environment
│   └── requirements.txt
└── frontend/
    ├── src/
    │   ├── app/page.tsx        # Main chat UI
    │   ├── lib/api.ts          # API client functions
    │   └── types/chat.ts       # TypeScript interfaces
    ├── next.config.ts          # API proxy config
    └── package.json
```

## Prerequisites

- **Python 3.12+** with `uv` or `pip`
- **Node.js 18+** with npm

## Setup & Running

### 1. Backend

```bash
cd backend

# Create virtual environment (if not exists)
python -m venv .venv

# Activate it
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# Install dependencies
pip install fastapi uvicorn scikit-learn pandas numpy pydantic

# Start the server
uvicorn api:app --reload --port 8000
```

Backend runs at `http://localhost:8000`

### 2. Frontend

```bash
cd frontend

# Install dependencies
npm install

# Start the dev server
npm run dev
```

Frontend runs at `http://localhost:3000`

### 3. Open

Visit `http://localhost:3000` in your browser.

## How It Works

1. **Enter your name** when prompted
2. **Select a symptom** from the searchable dropdown (e.g., "Joint Pain")
3. **Enter duration** - how many days you've had this symptom
4. **Answer yes/no questions** - the system asks about related symptoms
5. **View diagnosis** - see the predicted condition, severity, and precautions

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/api/symptoms` | Returns all 96 symptom names |
| GET | `/api/session` | Creates a new chat session |
| POST | `/api/chat` | Sends a message and gets a response |

### Request/Response Format

**POST /api/chat**
```json
{
  "session_id": "uuid-string",
  "message": "joint_pain"
}
```

**Response**
```json
{
  "session_id": "uuid-string",
  "type": "yesno",
  "messages": ["Are you also experiencing: swelling joints?"],
  "options": null,
  "result": null
}
```

## Configuration

- **Backend port**: Change in `uvicorn` command (default: 8000)
- **Frontend API URL**: Set `NEXT_PUBLIC_API_URL` env var (default: proxied via Next.js)
- **API proxy**: Configured in `frontend/next.config.ts`

## License

MIT
