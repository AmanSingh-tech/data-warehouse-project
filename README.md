# 🎓 Student Performance Prediction System
**Course:** CSE-4060 · Data Warehousing & Data Mining

A complete full-stack ML project that predicts whether a student will **PASS or FAIL** based on their study habits, attendance, and previous score — using **Logistic Regression** served via a **Flask API** and a **modern dark-themed UI**.

---

## 📁 Project Structure

```
student-performance-prediction/
│
├── backend/
│   ├── generate_dataset.py   ← generates synthetic dataset + charts
│   ├── train_model.py        ← trains ML models, saves model.pkl & scaler.pkl
│   ├── app.py                ← Flask REST API (POST /predict)
│   ├── model.pkl             ← saved Logistic Regression model (auto-generated)
│   ├── scaler.pkl            ← saved StandardScaler (auto-generated)
│   ├── scatter_plot.png      ← chart: study hours vs score (auto-generated)
│   ├── bar_chart.png         ← chart: avg features by pass/fail (auto-generated)
│   ├── heatmap.png           ← correlation heatmap (auto-generated)
│   └── confusion_matrix.png  ← model evaluation chart (auto-generated)
│
├── frontend/
│   ├── index.html            ← main UI page
│   ├── style.css             ← dark glassmorphism styling
│   └── app.js                ← form logic + API calls
│
├── dataset.csv               ← synthetic student data (auto-generated)
└── requirements.txt          ← Python dependencies
```

---

## ⚡ Quick Start (Step-by-Step)

### Step 1 — Install Python dependencies

```bash
cd student-performance-prediction
pip install -r requirements.txt
```

### Step 2 — Generate the dataset and charts

```bash
cd backend
python generate_dataset.py
```

**Output:** Creates `../dataset.csv` and saves `scatter_plot.png`, `bar_chart.png`, `heatmap.png` inside the `backend/` folder.

### Step 3 — Train the ML model

```bash
python train_model.py
```

**Output:** Prints accuracy, confusion matrix, comparison of both models, then saves `model.pkl` and `scaler.pkl`.

### Step 4 — Start the Flask API server

```bash
python app.py
```

**Output:** API server starts at `http://localhost:5000`
Keep this terminal window open!

### Step 5 — Open the Frontend UI

Open a **new terminal** (or your file explorer) and open:

```
frontend/index.html
```

Just double-click `index.html` to open it in your browser, OR run:

```bash
# From the project root (Linux/macOS)
xdg-open frontend/index.html

# Or just navigate to it in your browser
```

### Step 6 — Use the Application

1. Enter **Study Hours**, **Attendance %**, and **Previous Score**
2. Click **"Predict Result"**
3. See **PASS ✅** or **FAIL ❌** with confidence %

---

## 🔌 API Reference

### `POST /predict`

**Request:**
```json
{
  "hours":      7,
  "attendance": 85,
  "score":      72
}
```

**Response:**
```json
{
  "prediction":  "PASS",
  "probability": 91.4
}
```

### `GET /health`

```json
{ "status": "ok", "message": "API is running!" }
```

**Test with curl:**
```bash
curl -X POST http://localhost:5000/predict \
     -H "Content-Type: application/json" \
     -d '{"hours": 7, "attendance": 85, "score": 72}'
```

---

## 🧪 Sample Predictions

| Study Hours | Attendance % | Previous Score | Expected Result |
|:-----------:|:------------:|:--------------:|:---------------:|
| 8           | 90           | 85             | ✅ PASS         |
| 2           | 55           | 45             | ❌ FAIL         |
| 5           | 75           | 65             | ✅ PASS         |
| 1           | 50           | 40             | ❌ FAIL         |

---

## 📊 Visualizations Generated

| File | Description |
|------|-------------|
| `scatter_plot.png` | Study Hours vs Previous Score, coloured by Pass/Fail |
| `bar_chart.png` | Average study hours, attendance, score — grouped by result |
| `heatmap.png` | Pearson correlation between all features |
| `confusion_matrix.png` | Side-by-side confusion matrices for both models |

---

## 🤖 Machine Learning Details

| Aspect | Detail |
|--------|--------|
| Dataset | 500 synthetic students |
| Features | study_hours, attendance, previous_score |
| Target | pass (0 = Fail, 1 = Pass) |
| Models | Logistic Regression + Decision Tree |
| Preprocessing | StandardScaler (for Logistic Regression) |
| Split | 80% train / 20% test |
| Saved model | Logistic Regression (typically ~90–95% accuracy) |

---

## 🎤 Viva Questions & Answers

### Q1. What is Logistic Regression and why did you use it?

**A:** Logistic Regression is a supervised classification algorithm that predicts the probability of a binary outcome (0 or 1) using the sigmoid function. We used it because:
- Our target variable is binary (Pass=1 / Fail=0)
- It is interpretable — we can explain which feature matters most
- It works well for linearly separable data

---

### Q2. What is the difference between Logistic Regression and Decision Tree?

**A:**

| Aspect | Logistic Regression | Decision Tree |
|--------|--------------------|-|
| Model type | Linear | Non-linear |
| Interpretability | Coefficients | Tree rules |
| Needs scaling | Yes (StandardScaler) | No |
| Overfitting | Less prone | More prone |

We trained both and compared accuracy — Logistic Regression is used for the final API.

---

### Q3. What is a confusion matrix?

**A:** A confusion matrix is a 2×2 table that shows the model's predictions vs actual values:

```
                 Predicted FAIL   Predicted PASS
Actual FAIL  →   True Negative    False Positive
Actual PASS  →   False Negative   True Positive
```

It helps us measure not just accuracy, but also precision and recall.

---

### Q4. Why did you use StandardScaler?

**A:** StandardScaler normalises features to have **mean = 0** and **standard deviation = 1**. This is necessary for Logistic Regression because it uses gradient descent — if features are on very different scales (e.g., study_hours 1–10 vs score 40–100), the model converges slowly or inaccurately. Decision Tree doesn't need scaling because it splits on thresholds, not distances.

---

### Q5. How does the frontend communicate with the backend?

**A:** The frontend uses the browser's built-in **`fetch()` API** (JavaScript) to send a POST request to `http://localhost:5000/predict` with the form data as JSON. The Flask backend processes the request, runs the ML model, and returns a JSON response with `"prediction"` and `"probability"`. CORS is enabled on the Flask side using `flask-cors` to allow cross-origin requests.

---

### Q6. What is data preprocessing in this project?

**A:** We performed:
1. **Missing value check** — drop rows with NaN (none in synthetic data)
2. **Feature selection** — used only `study_hours`, `attendance`, `previous_score`
3. **Train-test split** — 80% training, 20% testing (random_state=42 for reproducibility)
4. **Feature scaling** — StandardScaler applied to training data, then the *same* scaler is used to transform test data and new predictions (prevents data leakage)

---

## 🎙️ 2-Minute Presentation Script

> "This project is a **Student Performance Prediction System** built for my Data Warehousing and Data Mining course.
>
> **The Problem:** Can we predict whether a student will pass or fail their exam before it happens?
>
> **Our Solution:** We generated a dataset of 500 students with three features — study hours per week, attendance percentage, and their previous exam score. We labelled each student as Pass or Fail based on a weighted combination of these features.
>
> **The Model:** We trained a **Logistic Regression** classifier after scaling the features with StandardScaler. We also trained a Decision Tree for comparison. Both achieved over 90% accuracy on the test set.
>
> **The API:** We wrapped the model in a **Flask REST API** with a `POST /predict` endpoint. It accepts JSON input, scales it using the saved scaler, runs the model, and returns a Pass/Fail prediction along with a confidence probability.
>
> **The Frontend:** We built a clean dark-themed UI where you enter study hours, attendance, and previous score, click Predict, and instantly see whether the student will PASS ✅ or FAIL ❌ with a confidence percentage and animated gauge.
>
> **Key Takeaway:** This is a real end-to-end ML pipeline — from data generation and model training, to a REST API and an interactive web UI."

---

## 🛠️ Troubleshooting

| Problem | Solution |
|---------|----------|
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` |
| `FileNotFoundError: model.pkl` | Run `python train_model.py` first |
| `CORS error` in browser | Make sure Flask is running (`python app.py`) |
| Port 5000 already in use | Change port in `app.py`: `app.run(port=5001)` and update `API_URL` in `app.js` |
| Blank page | Open `index.html` directly in browser, not via terminal `cat` |
