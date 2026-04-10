# Fake News Detection System using NLP

Full-stack fake news detection application with a FastAPI backend, scikit-learn NLP model, React/Tailwind frontend, source URL article extraction, confidence thresholding, explanation reasons, feedback capture, and MySQL persistence.

The project is built as an interview-ready production-style system: model training is separate from inference, APIs are documented through FastAPI, predictions and feedback are persisted, and the frontend is integrated with the backend.

## Tech Stack

- Backend: FastAPI, Python
- Machine Learning: scikit-learn
- NLP: NLTK, TF-IDF, optional multilingual sentence-transformer embeddings
- Data Handling: pandas, numpy
- Model Saving: joblib
- Database: MySQL, SQLAlchemy, PyMySQL
- URL Article Extraction: trafilatura
- Frontend: React, Vite, Tailwind CSS
- Visualization: matplotlib, seaborn

## Project Structure

```text
app/
|-- main.py
|-- database.py
|-- model/
|   |-- download_dataset.py
|   |-- train.py
|   |-- predict.py
|   |-- preprocessing.py
|   |-- model.pkl
|   `-- vectorizer.pkl
|-- routes/
|   `-- predict_route.py
|-- services/
|   `-- article_extractor.py
`-- requirements.txt

frontend/
|-- index.html
|-- package.json
`-- src/
    |-- main.jsx
    `-- styles.css

docs/
`-- project documentation files
```

## Backend Setup

Run backend commands from the project root:

```powershell
cd "D:\Fake new detection"
```

Your current virtual environment is inside `app\.venv`. Activate it with:

```powershell
.\app\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
pip install -r app\requirements.txt
```

## MySQL Setup

Create the database before starting the API:

```powershell
mysql -u root -p
```

Enter password:

```text
Shashi@8195
```

Then run:

```sql
CREATE DATABASE IF NOT EXISTS fake_news_detection CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
EXIT;
```

Default MySQL connection:

```text
user: root
password: Shashi@8195
host: localhost
port: 3306
database: fake_news_detection
```

Optional environment variables:

```powershell
$env:MYSQL_USER="root"
$env:MYSQL_PASSWORD="Shashi@8195"
$env:MYSQL_HOST="localhost"
$env:MYSQL_PORT="3306"
$env:MYSQL_DATABASE="fake_news_detection"
```

The backend creates the required tables automatically on startup:

- `predictions`
- `feedback`

If MySQL is not running, the API still starts, and feedback is also saved to `app\feedback.csv`.

## Dataset

Download and prepare the large ISOT Fake/Real News dataset:

```powershell
python app\model\download_dataset.py
```

This creates:

```text
data\isot_fake_news.csv
```

Prepared dataset size:

```text
44,267 articles
FAKE: 22,851
REAL: 21,416
```

## Train Model

Train with TF-IDF, model comparison, class weighting, optional oversampling, metrics, and confusion matrix:

```powershell
python app\model\train.py --data data\isot_fake_news.csv --language english --features tfidf --oversample
```

Optional multilingual sentence-transformer embeddings:

```powershell
python app\model\train.py --data data\isot_fake_news.csv --features embeddings --oversample
```

Training generates:

```text
app\model\model.pkl
app\model\vectorizer.pkl
app\model\metrics.csv
app\model\confusion_matrix.png
```

The current trained TF-IDF run selected SVM as the best model:

```text
SVM accuracy: 99.56%
SVM F1-score: 99.57%
```

## Run Backend

```powershell
cd "D:\Fake new detection"
.\app\.venv\Scripts\Activate.ps1
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Backend:

```text
http://localhost:8000
```

API documentation:

```text
http://localhost:8000/docs
```

## Run Frontend

Open a second terminal:

```powershell
cd "D:\Fake new detection\frontend"
npm install
npm run dev
```

Frontend:

```text
http://localhost:5173
```

To point the frontend to another backend URL:

```powershell
$env:VITE_API_URL="http://localhost:8000"
npm run dev
```

## API Endpoints

### Health Check

```http
GET /health
```

Response:

```json
{
  "status": "ok"
}
```

### Predict

```http
POST /predict
Content-Type: application/json
```

Request with pasted text:

```json
{
  "text": "news article content",
  "source_url": null,
  "language": "english",
  "threshold": 0.5
}
```

Request with source URL:

```json
{
  "text": "",
  "source_url": "https://example.com/news/article",
  "language": "english",
  "threshold": 0.5
}
```

Response:

```json
{
  "prediction": "FAKE",
  "confidence": 0.91,
  "language": "english",
  "threshold": 0.5,
  "reasons": [
    "Influential terms matched patterns the model learned for fake news: claim, viral, shocking.",
    "The article was compared against TF-IDF phrase patterns from the training corpus.",
    "The confidence score reflects the classifier probability after calibration."
  ],
  "source_url": "https://example.com/news/article",
  "analyzed_text_preview": "Extracted article text preview..."
}
```

If confidence is lower than `threshold`, the prediction is returned as:

```text
UNCERTAIN
```

### Feedback

```http
POST /feedback
Content-Type: application/json
```

Request:

```json
{
  "text": "news article content",
  "source_url": "https://example.com/news/article",
  "user_label": "REAL",
  "prediction": "FAKE",
  "confidence": 0.76,
  "language": "english"
}
```

Response:

```json
{
  "message": "Feedback stored successfully.",
  "stored_in_mysql": true,
  "stored_in_csv": true
}
```

## Frontend Features

- Paste news article text
- Analyze article from source URL
- Select language
- Set confidence threshold
- Show Fake, Real, or Uncertain result
- Show confidence percentage
- Show explanation reasons
- Submit user feedback
- View recent session history

## Documentation

Detailed documentation is available in:

```text
docs/
|-- README.md
|-- project_overview.txt
|-- ai_usage.txt
|-- features.txt
|-- system_workflow.txt
|-- preprocessing_and_dataset.txt
|-- commands.txt
|-- architecture.txt
`-- future_improvements.txt
```

Start with:

```text
docs\README.md
```

## Notes

- The model is a decision-support tool, not a replacement for human fact-checking.
- URL extraction depends on the structure and accessibility of the target website.
- For production, database credentials should be moved to a secure `.env` file or secret manager.
