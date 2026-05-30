"""
Document classifier training script.

Trains a confidence-aware scikit-learn pipeline on synthetic labeled documents
and saves the model artifact to disk.

Usage:
    python -m vectrionyx.classifier.train
    # or, if installed via pyproject.toml:
    train-classifier
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from config import settings


# ---------------------------------------------------------------------------
# Synthetic document generation
# ---------------------------------------------------------------------------

DOCUMENT_TEMPLATES: dict[str, list[str]] = {
    "Invoice": [
        "Invoice #{num} | Billing Date: {date} | Due Date: {due} | "
        "Client: {company} | Services Rendered: {service} | "
        "Subtotal: ${subtotal:.2f} | Tax (18%): ${tax:.2f} | "
        "Total Due: ${total:.2f} | Payment Terms: Net 30 | "
        "Bank Account: {bank} | Please remit payment by the due date.",

        "TAX INVOICE | Invoice Number: INV-{num} | Date: {date} | "
        "Vendor: {company} | PO Number: PO-{po} | "
        "Description: {service} | Quantity: {qty} | Unit Price: ${price:.2f} | "
        "Amount: ${subtotal:.2f} | GST/VAT: ${tax:.2f} | Grand Total: ${total:.2f} | "
        "Payment Method: Wire Transfer | Account Number: {bank}",

        "INVOICE | Issued by: {company} | Invoice Date: {date} | "
        "Bill To: {client} | Project: {service} | "
        "Hours: {qty} | Rate: ${price:.2f}/hr | "
        "Subtotal: ${subtotal:.2f} | Discount: 5% | Tax: ${tax:.2f} | "
        "Amount Due: ${total:.2f} | Overdue interest: 1.5% per month",
    ],
    "Legal Contract": [
        "SERVICE AGREEMENT | This Agreement is entered into as of {date} by and between "
        "{party_a}, a corporation organized under the laws of {state} ('Client'), "
        "and {party_b} ('Service Provider'). "
        "1. SCOPE OF SERVICES: Service Provider agrees to deliver {service}. "
        "2. TERM: This Agreement commences on {date} and terminates on {end_date}. "
        "3. COMPENSATION: Client shall pay ${total:.2f} within 30 days of invoice. "
        "4. CONFIDENTIALITY: Both parties agree to maintain strict confidentiality. "
        "5. GOVERNING LAW: This Agreement shall be governed by the laws of {state}. "
        "IN WITNESS WHEREOF the parties have executed this Agreement.",

        "NON-DISCLOSURE AGREEMENT | This Non-Disclosure Agreement ('Agreement') is made "
        "effective as of {date} between {party_a} and {party_b}. "
        "WHEREAS, the parties wish to explore a business relationship and may disclose "
        "confidential information to each other. "
        "1. DEFINITION OF CONFIDENTIAL INFORMATION: All technical, financial, and business "
        "information disclosed by either party. "
        "2. OBLIGATIONS: Receiving party shall not disclose confidential information. "
        "3. TERM: This agreement shall remain in effect for {term} years. "
        "4. REMEDIES: Breach of this agreement entitles the non-breaching party to injunctive relief.",

        "EMPLOYMENT CONTRACT | Employer: {party_a} | Employee: {party_b} | "
        "Start Date: {date} | Position: {service} | "
        "Base Salary: ${total:.2f} per annum | "
        "1. DUTIES: Employee shall perform all duties consistent with the position. "
        "2. BENEFITS: Employee is entitled to health insurance, 20 days PTO. "
        "3. TERMINATION: Either party may terminate with 30 days written notice. "
        "4. INTELLECTUAL PROPERTY: All work product belongs to Employer. "
        "5. NON-COMPETE: Employee agrees not to compete for 12 months post-employment.",
    ],
    "Technical Report": [
        "TECHNICAL REPORT | Title: {title} | Authors: {authors} | Date: {date} | "
        "Abstract: This report presents an analysis of {topic}. "
        "We evaluate performance across {num} benchmark configurations. "
        "Methodology: We used {method} with baseline comparison against {baseline}. "
        "Results: Our approach achieves {metric_a:.1f}% accuracy and {metric_b:.1f} F1 score. "
        "Discussion: The proposed method outperforms the baseline by {improvement:.1f}%. "
        "The system processes {throughput} requests per second under load. "
        "Conclusion: The results demonstrate the viability of {topic} at production scale.",

        "SYSTEM ARCHITECTURE DOCUMENT | Project: {title} | Version: {ver} | "
        "Author: {authors} | Review Date: {date} | "
        "1. OVERVIEW: This document describes the architecture of {topic}. "
        "2. COMPONENTS: The system consists of {num} microservices. "
        "3. DATA FLOW: Requests enter via the API gateway, processed by {method}. "
        "4. PERFORMANCE REQUIREMENTS: Latency < {metric_b:.0f}ms, Throughput: {throughput} rps. "
        "5. SCALABILITY: The system horizontally scales to {num} nodes. "
        "6. SECURITY: All communication encrypted with TLS 1.3. "
        "7. MONITORING: Metrics exported to Prometheus, dashboards in Grafana.",

        "RESEARCH REPORT | Topic: {topic} | Prepared by: {authors} | Date: {date} | "
        "Executive Summary: This report examines {topic} with focus on {method}. "
        "Background: Prior work in this domain established a baseline of {metric_a:.1f}%. "
        "Methodology: Data collected from {num} sources over {term} months. "
        "Analysis: Statistical tests confirm significance (p < 0.05). "
        "Key Findings: (1) {method} improves {metric_a:.1f}% over baseline. "
        "(2) System throughput reaches {throughput} under peak load. "
        "Recommendations: Adopt {method} for production deployment in Q{num}.",
    ],
    "Medical Record": [
        "PATIENT MEDICAL RECORD | Patient ID: {patient_id} | "
        "Date of Visit: {date} | Physician: Dr. {doctor} | Department: {dept} | "
        "Chief Complaint: {complaint} | "
        "History: Patient presents with {complaint} for {term} days. "
        "Vital Signs: BP {bp}, HR {hr} bpm, Temp {temp}F, SpO2 {spo2}%. "
        "Diagnosis: {diagnosis} | ICD-10: {icd} | "
        "Treatment Plan: Prescribed {medication} {dosage} twice daily for {term} days. "
        "Follow-up: Return in {followup} weeks. "
        "Allergies: {allergy} | Insurance: {insurance}",

        "DISCHARGE SUMMARY | Hospital: {hospital} | Patient: {patient_id} | "
        "Admission Date: {admit_date} | Discharge Date: {date} | "
        "Attending Physician: Dr. {doctor} | "
        "Admitting Diagnosis: {complaint} | Final Diagnosis: {diagnosis} | "
        "Procedures Performed: {procedure} | "
        "Hospital Course: Patient was admitted for {complaint}. Labs showed {lab_result}. "
        "Treatment: {medication} administered intravenously. "
        "Condition at Discharge: Stable | "
        "Discharge Instructions: Continue {medication} {dosage}. Avoid strenuous activity.",

        "CLINICAL NOTES | Date: {date} | Provider: Dr. {doctor} | "
        "Patient: {patient_id} | Subjective: Patient reports {complaint}. "
        "Objective: Physical exam reveals {finding}. Labs: {lab_result}. "
        "Assessment: {diagnosis} consistent with presentation. "
        "Plan: (1) Order {procedure}. (2) Start {medication} {dosage}. "
        "(3) Refer to {dept} for specialist evaluation. "
        "(4) Return to clinic in {followup} weeks for reassessment.",
    ],
    "Financial Report": [
        "QUARTERLY FINANCIAL REPORT | Company: {company} | Quarter: Q{num} {year} | "
        "Revenue: ${revenue:.2f}M | Cost of Goods Sold: ${cogs:.2f}M | "
        "Gross Profit: ${gross:.2f}M | Gross Margin: {gm:.1f}% | "
        "Operating Expenses: ${opex:.2f}M | EBITDA: ${ebitda:.2f}M | "
        "Net Income: ${net:.2f}M | EPS: ${eps:.2f} | "
        "Cash and Equivalents: ${cash:.2f}M | Total Debt: ${debt:.2f}M | "
        "YoY Revenue Growth: {growth:.1f}% | Return on Equity: {roe:.1f}%",

        "ANNUAL REPORT | {company} | Fiscal Year {year} | "
        "Dear Shareholders: This year {company} delivered record revenue of ${revenue:.2f}M. "
        "Key Highlights: Revenue grew {growth:.1f}% YoY driven by {segment}. "
        "Operating Income: ${ebitda:.2f}M | Net Margin: {gm:.1f}% | "
        "Free Cash Flow: ${cash:.2f}M | Dividends per Share: ${eps:.2f} | "
        "Total Assets: ${revenue:.2f}M | Total Liabilities: ${debt:.2f}M | "
        "Outlook: Management guides {growth:.1f}% revenue growth for FY{year}.",

        "BUDGET FORECAST | Department: {dept} | Period: FY{year} | "
        "Prepared by: {company} Finance Team | "
        "Total Budget: ${revenue:.2f}M | Personnel Costs: ${opex:.2f}M ({gm:.0f}%) | "
        "Capital Expenditure: ${cogs:.2f}M | Operating Budget: ${ebitda:.2f}M | "
        "Contingency Reserve: ${cash:.2f}M | "
        "Q1 Allocation: ${eps:.2f}M | Q2 Allocation: ${eps:.2f}M | "
        "Assumptions: Inflation rate {growth:.1f}%, headcount growth {num}%.",
    ],
}


def _random_invoice_kwargs(rng: np.random.Generator) -> dict:
    subtotal = rng.uniform(500, 50000)
    tax = subtotal * 0.18
    return {
        "num": rng.integers(1000, 99999),
        "date": f"{rng.integers(2020, 2026)}-{rng.integers(1, 13):02d}-{rng.integers(1, 28):02d}",
        "due": f"{rng.integers(2024, 2027)}-{rng.integers(1, 13):02d}-{rng.integers(1, 28):02d}",
        "company": rng.choice(["Acme Corp", "TechNova Ltd", "GlobalEdge Inc", "Summit Partners"]),
        "service": rng.choice(["Software Development", "Cloud Infrastructure", "Data Analytics", "Consulting"]),
        "subtotal": subtotal,
        "tax": tax,
        "total": subtotal + tax,
        "bank": f"{rng.integers(10000000, 99999999)}",
        "po": rng.integers(10000, 99999),
        "qty": rng.integers(1, 100),
        "price": rng.uniform(50, 500),
        "client": rng.choice(["John Smith", "Jane Doe", "Michael Chen", "Sarah Johnson"]),
    }


def _random_legal_kwargs(rng: np.random.Generator) -> dict:
    return {
        "date": f"{rng.integers(2020, 2026)}-{rng.integers(1, 13):02d}-{rng.integers(1, 28):02d}",
        "end_date": f"{rng.integers(2024, 2028)}-{rng.integers(1, 13):02d}-{rng.integers(1, 28):02d}",
        "party_a": rng.choice(["Zenith Technologies", "Apex Solutions", "Meridian Corp", "Vertex Ltd"]),
        "party_b": rng.choice(["DataStream Inc", "Orion Services", "Luminary Group", "Pinnacle Tech"]),
        "service": rng.choice(["software integration services", "data processing", "managed IT support"]),
        "state": rng.choice(["California", "Delaware", "New York", "Texas"]),
        "total": rng.uniform(5000, 500000),
        "term": rng.integers(1, 5),
    }


def _random_technical_kwargs(rng: np.random.Generator) -> dict:
    return {
        "title": rng.choice(["Distributed Cache Optimization", "ML Pipeline Design", "API Gateway Architecture"]),
        "authors": rng.choice(["A. Kumar et al.", "J. Zhang, M. Lee", "R. Patel, S. Singh"]),
        "date": f"{rng.integers(2020, 2026)}-{rng.integers(1, 13):02d}-{rng.integers(1, 28):02d}",
        "topic": rng.choice(["neural architecture search", "distributed inference", "RAG pipelines"]),
        "num": rng.integers(3, 20),
        "method": rng.choice(["transformer-based retrieval", "hybrid BM25+dense search", "cross-encoder reranking"]),
        "baseline": rng.choice(["TF-IDF", "BM25", "standard vector search"]),
        "metric_a": rng.uniform(70, 99),
        "metric_b": rng.uniform(0.7, 0.99),
        "improvement": rng.uniform(5, 30),
        "throughput": f"{rng.integers(100, 5000)}",
        "ver": f"v{rng.integers(1, 5)}.{rng.integers(0, 10)}",
        "term": rng.integers(3, 24),
    }


def _random_medical_kwargs(rng: np.random.Generator) -> dict:
    return {
        "patient_id": f"PT-{rng.integers(10000, 99999)}",
        "date": f"{rng.integers(2020, 2026)}-{rng.integers(1, 13):02d}-{rng.integers(1, 28):02d}",
        "admit_date": f"{rng.integers(2020, 2026)}-{rng.integers(1, 13):02d}-{rng.integers(1, 28):02d}",
        "doctor": rng.choice(["Adams", "Patel", "Chen", "Williams"]),
        "dept": rng.choice(["Cardiology", "Neurology", "Orthopedics", "Internal Medicine"]),
        "complaint": rng.choice(["chest pain", "shortness of breath", "severe headache", "lower back pain"]),
        "diagnosis": rng.choice(["Hypertension", "Type 2 Diabetes", "Migraine", "Lumbar Radiculopathy"]),
        "icd": rng.choice(["I10", "E11", "G43", "M54.4"]),
        "medication": rng.choice(["Metformin", "Lisinopril", "Atorvastatin", "Ibuprofen"]),
        "dosage": rng.choice(["500mg", "10mg", "20mg", "400mg"]),
        "term": rng.integers(7, 30),
        "followup": rng.integers(2, 12),
        "allergy": rng.choice(["Penicillin", "Sulfa", "NKDA", "Aspirin"]),
        "insurance": rng.choice(["BlueCross", "Aetna", "United Health", "Medicare"]),
        "hospital": rng.choice(["St. Mary's Medical Center", "General Hospital", "University Health"]),
        "procedure": rng.choice(["CBC", "MRI Brain", "ECG", "X-Ray Lumbar Spine"]),
        "lab_result": rng.choice(["elevated WBC", "normal troponin", "elevated glucose"]),
        "finding": rng.choice(["tenderness on palpation", "reduced breath sounds", "normal reflexes"]),
        "bp": f"{rng.integers(110, 160)}/{rng.integers(70, 100)}",
        "hr": rng.integers(60, 100),
        "temp": rng.uniform(98.0, 101.5),
        "spo2": rng.integers(92, 100),
    }


def _random_financial_kwargs(rng: np.random.Generator) -> dict:
    revenue = rng.uniform(10, 500)
    cogs = revenue * rng.uniform(0.3, 0.6)
    gross = revenue - cogs
    opex = gross * rng.uniform(0.3, 0.5)
    ebitda = gross - opex
    return {
        "company": rng.choice(["TechCorp Inc", "GlobalVentures", "NovaSystems", "AlphaGroup"]),
        "num": rng.integers(1, 5),
        "year": rng.integers(2020, 2026),
        "revenue": revenue,
        "cogs": cogs,
        "gross": gross,
        "gm": (gross / revenue) * 100,
        "opex": opex,
        "ebitda": ebitda,
        "net": ebitda * rng.uniform(0.6, 0.9),
        "eps": rng.uniform(0.5, 10),
        "cash": rng.uniform(5, 100),
        "debt": rng.uniform(10, 200),
        "growth": rng.uniform(-5, 40),
        "roe": rng.uniform(5, 35),
        "segment": rng.choice(["enterprise software", "cloud services", "professional services"]),
        "dept": rng.choice(["Engineering", "Sales", "Operations", "R&D"]),
    }


_KWARGS_GENERATORS = {
    "Invoice": _random_invoice_kwargs,
    "Legal Contract": _random_legal_kwargs,
    "Technical Report": _random_technical_kwargs,
    "Medical Record": _random_medical_kwargs,
    "Financial Report": _random_financial_kwargs,
}


def generate_synthetic_dataset(
    samples_per_class: int = 300,
    seed: int = 42,
) -> tuple[list[str], list[str]]:
    """Generate synthetic labeled documents for classifier training.

    Args:
        samples_per_class: Number of documents to generate per category.
        seed: Random seed for reproducibility.

    Returns:
        A tuple of (texts, labels).
    """
    rng = np.random.default_rng(seed)
    texts: list[str] = []
    labels: list[str] = []

    for category, templates in DOCUMENT_TEMPLATES.items():
        kwargs_fn = _KWARGS_GENERATORS[category]
        for _ in range(samples_per_class):
            template = rng.choice(templates)
            kwargs = kwargs_fn(rng)
            try:
                text = template.format(**kwargs)
            except KeyError:
                # Fallback: use template as-is if a key is missing
                text = template
            texts.append(text)
            labels.append(category)

    return texts, labels


# ---------------------------------------------------------------------------
# Model definition
# ---------------------------------------------------------------------------

def build_pipeline() -> Pipeline:
    """Build the scikit-learn classification pipeline.

    Uses TF-IDF vectorization followed by SGDClassifier with modified_huber loss.
    The modified_huber loss provides calibrated probability estimates — critical for
    confidence-aware routing — unlike the default hinge loss which gives no probabilities.
    """
    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=2,
                max_df=0.95,
                sublinear_tf=True,
            ),
        ),
        (
            "clf",
            SGDClassifier(
                loss="modified_huber",
                penalty="l2",
                max_iter=1000,
                tol=1e-4,
                class_weight="balanced",
                random_state=42,
            ),
        ),
    ])


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(samples_per_class: int = 300) -> None:
    """Train the document classifier and save the model artifact."""
    print("Generating synthetic training data...")
    texts, labels = generate_synthetic_dataset(samples_per_class=samples_per_class)

    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )
    print(f"  Train: {len(X_train)} | Test: {len(X_test)}")

    print("Running grid search for hyperparameter tuning...")
    base_pipeline = build_pipeline()

    param_grid = {
        "tfidf__ngram_range": [(1, 1), (1, 2)],
        "tfidf__min_df": [1, 2],
        "clf__alpha": [1e-4, 1e-3, 1e-2],
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grid_search = GridSearchCV(
        base_pipeline,
        param_grid,
        cv=cv,
        scoring="f1_weighted",
        n_jobs=-1,
        verbose=0,
    )

    start = time.time()
    grid_search.fit(X_train, y_train)
    elapsed = time.time() - start
    print(f"  Best params: {grid_search.best_params_}")
    print(f"  Best CV F1: {grid_search.best_score_:.4f}  (took {elapsed:.1f}s)")

    # Wrap best estimator in CalibratedClassifierCV for reliable probability estimates.
    # sklearn 1.8 removed the cv='prefit' string — use cv=5 to cross-validate calibration
    # on the training set directly.
    best_pipeline = grid_search.best_estimator_
    calibrated = CalibratedClassifierCV(best_pipeline, cv=5, method="isotonic")
    calibrated.fit(X_train, y_train)

    # Evaluate on held-out test set
    y_pred = calibrated.predict(X_test)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    print("Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred, labels=sorted(set(labels)))
    print(cm)

    test_accuracy = (y_pred == np.array(y_test)).mean()

    # Save model with metadata
    os.makedirs(settings.models_dir, exist_ok=True)
    metadata = {
        "training_date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "samples_per_class": samples_per_class,
        "test_accuracy": float(test_accuracy),
        "best_cv_f1": float(grid_search.best_score_),
        "best_params": grid_search.best_params_,
        "classes": list(calibrated.classes_),
    }

    model_payload = {
        "model": calibrated,
        "metadata": metadata,
    }

    joblib.dump(model_payload, settings.classifier_path)
    print(f"\nModel saved to: {settings.classifier_path}")

    metadata_path = Path(settings.classifier_path).with_suffix(".json")
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Metadata saved to: {metadata_path}")


def main() -> None:
    train()


if __name__ == "__main__":
    main()
