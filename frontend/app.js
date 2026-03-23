/**
 * app.js – Student Performance Predictor
 * ----------------------------------------
 * Handles form submission, calls the Flask backend API,
 * updates the result banner, probability gauge, and history table.
 *
 * API endpoint: POST http://localhost:5000/predict
 */

// ── Configuration ───────────────────────────────────────────────────────────
const API_URL = window.location.hostname === "localhost" || window.location.hostname === "127.0.0.1"
    ? "http://localhost:5000/predict"
    : "/predict"; // In production, assume same origin

// ── DOM References ───────────────────────────────────────────────────────────
const form = document.getElementById("predict-form");
const predictBtn = document.getElementById("predict-btn");
const btnText = document.querySelector(".btn-text");
const btnSpinner = document.querySelector(".btn-spinner");

const resultBanner = document.getElementById("result-banner");
const resultIcon = document.getElementById("result-icon");
const resultLabel = document.getElementById("result-label");
const resultProb = document.getElementById("result-prob");

const apiError = document.getElementById("api-error");
const apiErrorText = document.getElementById("api-error-text");

const gaugeSection = document.getElementById("gauge-section");
const gaugeArc = document.getElementById("gauge-arc");
const gaugeText = document.getElementById("gauge-text");

const historySection = document.getElementById("history-section");
const historyBody = document.getElementById("history-body");

// ── State ────────────────────────────────────────────────────────────────────
let predictionCount = 0;           // track number of predictions made

// ── Helpers ──────────────────────────────────────────────────────────────────

/**
 * Show / hide loading state on the Predict button.
 * @param {boolean} loading
 */
function setLoading(loading) {
    predictBtn.disabled = loading;
    btnText.hidden = loading;
    btnSpinner.hidden = !loading;
}

/**
 * Show validation error below an input.
 * @param {string} fieldId – id of the <p class="error-msg"> element
 * @param {string} message
 */
function showFieldError(fieldId, message) {
    const el = document.getElementById(fieldId);
    el.textContent = message;
    el.hidden = false;
}

/** Clear all field-level validation errors. */
function clearErrors() {
    ["err-hours", "err-attendance", "err-score"].forEach(id => {
        const el = document.getElementById(id);
        el.textContent = "";
        el.hidden = true;
    });
    apiError.hidden = true;
}

/**
 * Update the SVG half-circle gauge.
 * @param {number} pct – 0 to 100
 * @param {boolean} pass
 */
function updateGauge(pct, pass) {
    // Total arc length of our half-circle (circumference / 2 ≈ 267 for r=85)
    const arcLength = 267;
    const dashOffset = arcLength - (arcLength * pct / 100);

    gaugeArc.style.strokeDashoffset = dashOffset;
    gaugeArc.style.stroke = pass ? "#4ade80" : "#f87171";
    gaugeText.textContent = `${pct} %`;

    gaugeSection.hidden = false;
}

/**
 * Add a row to the prediction history table.
 */
function addHistoryRow(hours, attendance, score, result, prob) {
    predictionCount++;
    historySection.hidden = false;

    const isPass = result === "PASS";
    const row = document.createElement("tr");
    row.innerHTML = `
    <td>${predictionCount}</td>
    <td>${hours} hrs</td>
    <td>${attendance} %</td>
    <td>${score}</td>
    <td>
      <span class="badge ${isPass ? 'badge-pass' : 'badge-fail'}">
        ${isPass ? "✅ PASS" : "❌ FAIL"}
      </span>
    </td>
    <td>${prob} %</td>
  `;
    // Insert newest at the top
    historyBody.insertBefore(row, historyBody.firstChild);
}

// ── Form submission ──────────────────────────────────────────────────────────
form.addEventListener("submit", async (e) => {
    e.preventDefault();   // prevent page reload
    clearErrors();

    // -- Read values -------------------------------------------------------
    const hoursRaw = document.getElementById("study-hours").value.trim();
    const attendanceRaw = document.getElementById("attendance").value.trim();
    const scoreRaw = document.getElementById("previous-score").value.trim();

    // -- Client-side validation -------------------------------------------
    let valid = true;

    if (hoursRaw === "" || isNaN(Number(hoursRaw))) {
        showFieldError("err-hours", "Please enter a valid number of study hours.");
        valid = false;
    } else if (Number(hoursRaw) < 0 || Number(hoursRaw) > 24) {
        showFieldError("err-hours", "Study hours must be between 0 and 24.");
        valid = false;
    }

    if (attendanceRaw === "" || isNaN(Number(attendanceRaw))) {
        showFieldError("err-attendance", "Please enter a valid attendance percentage.");
        valid = false;
    } else if (Number(attendanceRaw) < 0 || Number(attendanceRaw) > 100) {
        showFieldError("err-attendance", "Attendance must be between 0 and 100.");
        valid = false;
    }

    if (scoreRaw === "" || isNaN(Number(scoreRaw))) {
        showFieldError("err-score", "Please enter a valid previous score.");
        valid = false;
    } else if (Number(scoreRaw) < 0 || Number(scoreRaw) > 100) {
        showFieldError("err-score", "Score must be between 0 and 100.");
        valid = false;
    }

    if (!valid) return;

    const hours = parseFloat(hoursRaw);
    const attendance = parseFloat(attendanceRaw);
    const score = parseFloat(scoreRaw);

    // -- Call the Flask API -----------------------------------------------
    setLoading(true);
    resultBanner.hidden = true;

    try {
        const response = await fetch(API_URL, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                hours: hours,
                attendance: attendance,
                score: score
            })
        });

        if (!response.ok) {
            // Server returned an error response
            const errData = await response.json().catch(() => ({}));
            throw new Error(errData.error || `Server error: ${response.status}`);
        }

        const data = await response.json();
        // data = { prediction: "PASS" | "FAIL", probability: 87.3 }

        const isPass = data.prediction === "PASS";
        const prob = data.probability;  // already a %

        // -- Update result banner ------------------------------------------
        resultBanner.className = `result-banner ${isPass ? "pass" : "fail"}`;
        resultIcon.textContent = isPass ? "✅" : "❌";
        resultLabel.textContent = data.prediction;
        resultLabel.style.color = isPass ? "#4ade80" : "#f87171";
        resultProb.textContent = `Confidence: ${prob}%`;
        resultBanner.hidden = false;

        // -- Update gauge --------------------------------------------------
        updateGauge(Math.round(prob), isPass);

        // -- Update history ------------------------------------------------
        addHistoryRow(hours, attendance, score, data.prediction, prob);

    } catch (err) {
        // Show error to the user (e.g., backend not running)
        apiErrorText.textContent = err.message ||
            "Could not connect to the backend. Make sure the Flask server is running on port 5000.";
        apiError.hidden = false;
    } finally {
        setLoading(false);
    }
});

// ── Animate importance bars on page load ─────────────────────────────────────
window.addEventListener("DOMContentLoaded", () => {
    const bars = document.querySelectorAll(".imp-fill");
    // Reset to 0 first, then animate to target width
    bars.forEach(bar => {
        const target = bar.dataset.val + "%";
        bar.style.width = "0%";
        // Small delay lets the CSS transition trigger
        requestAnimationFrame(() => {
            setTimeout(() => { bar.style.width = target; }, 150);
        });
    });
});
