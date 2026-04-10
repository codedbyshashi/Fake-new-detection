# Fake News Detection System using NLP

## Short Description

Fake News Detection System using NLP is a full-stack application that analyzes news content and predicts whether it is likely to be `FAKE`, `REAL`, or `UNCERTAIN`. The system uses a FastAPI backend, a scikit-learn machine learning pipeline, a React frontend, URL-based article extraction, confidence thresholding, feedback collection, and MySQL storage.

The project is designed to be modular and interview-ready. It demonstrates practical backend engineering, NLP preprocessing, model training, API integration, and frontend usability.

## Tech Stack

- Backend: FastAPI, Python
- Machine Learning: scikit-learn
- NLP: NLTK, TF-IDF
- Data Handling: pandas, numpy
- Model Persistence: joblib
- Database: MySQL with SQLAlchemy and PyMySQL
- Article Extraction: trafilatura
- Frontend: React, Vite, Tailwind CSS
- Visualization: matplotlib, seaborn

## Main Features

- Analyze pasted news article text
- Analyze news from a source URL
- Predict `FAKE`, `REAL`, or `UNCERTAIN`
- Return confidence score
- Return explanation reasons for the prediction
- Support confidence thresholding
- Store predictions in MySQL
- Store user feedback for future retraining
- Compare Logistic Regression, Naive Bayes, and SVM during training
- Automatically save the best-performing model
- Generate evaluation metrics and confusion matrix

## How to Run the Project

### 1. Go to Project Root

```powershell
cd "D:\Fake new detection"
```

### 2. Activate Python Environment

```powershell
.\app\.venv\Scripts\Activate.ps1
```

### 3. Install Backend Dependencies

```powershell
pip install -r app\requirements.txt
```

### 4. Create MySQL Database

Open MySQL:

```powershell
mysql -u root -p
```

Enter password:

```text
Shashi@8195
```

Create the database:

```sql
CREATE DATABASE IF NOT EXISTS fake_news_detection CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
EXIT;
```

### 5. Download Dataset

```powershell
python app\model\download_dataset.py
```

This creates:

```text
data\isot_fake_news.csv
```

### 6. Train Model

```powershell
python app\model\train.py --data data\isot_fake_news.csv --language english --features tfidf --oversample
```

Training generates:

```text
app\model\model.pkl
app\model\vectorizer.pkl
app\model\metrics.csv
app\model\confusion_matrix.png
```

### 7. Start Backend Server

```powershell
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Backend URL:

```text
http://localhost:8000
```

API Docs:

```text
http://localhost:8000/docs
```

### 8. Start Frontend

Open a new terminal:

```powershell
cd "D:\Fake new detection\frontend"
npm install
npm run dev
```

Frontend URL:

```text
http://localhost:5173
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

### Predict Fake or Real News

```http
POST /predict
```

Request:

```json
{
  "text": "Paste news article content here",
  "source_url": "https://example.com/news/article",
  "language": "english",
  "threshold": 0.5
}
```

Notes:

- `text` can be used for direct pasted content.
- `source_url` can be used to fetch and extract article text automatically.
- At least one of `text` or `source_url` should be provided.
- If confidence is below `threshold`, prediction becomes `UNCERTAIN`.

Response:

```json
{
  "prediction": "FAKE",
  "confidence": 0.91,
  "language": "english",
  "threshold": 0.5,
  "reasons": [
    "Influential terms matched patterns the model learned for fake news.",
    "The article was compared against TF-IDF phrase patterns from the training corpus.",
    "The confidence score reflects the classifier probability after calibration."
  ],
  "source_url": "https://example.com/news/article",
  "analyzed_text_preview": "Extracted article text preview..."
}
```

### Submit Feedback

```http
POST /feedback
```

Request:

```json
{
  "text": "News text",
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

## Screenshots

Screenshots can be added here:

```text
docs/screenshots/home.png
docs/screenshots/detect.png
docs/screenshots/result.png
```
