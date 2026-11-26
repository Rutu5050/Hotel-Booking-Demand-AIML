# AIML Practical Exam: Viva Voce Presentation & Defense
## Hotel Booking Demand Machine Learning System

**Candidate Name:** Student / Candidate  
**Seat Number:** AIML-2026-084  
**PRN:** 72184920B  
**Course:** Artificial Intelligence & Machine Learning Practical Exam  
**Dataset Citation:** Antonio, N., de Almeida, A., and Nunes, L. (2019). *Hotel booking demand datasets*. Data in Brief, 22, 41–49.  
**Dataset SHA-256 Fingerprint:** `7c2ae42a7353905ea136e5c2287f17c92c5435826598bfbb8491c6f0c7b1fc06`

---

## 1. Executive Summary & Problem Scope

Hospitality enterprises must balance dynamic room pricing with inventory perishability and cancellation uncertainty. This project implements a production-grade machine learning system trained on 119,390 historical bookings across two Portuguese properties:
- **Resort Hotel (H1):** Located in Algarve (high summer seasonality, longer leisure stays).
- **City Hotel (H2):** Located in Lisbon (higher volume, business travelers, consistent year-round ADR).

### Three Core Analytical Tasks:
1. **Room Rate Estimation (`adr`):** Continuous regression estimating expected ADR ($/€).
2. **Cancellation Risk Prediction (`is_canceled`):** Binary classification assessing cancellation probability.
3. **Customer Booking Segmentation:** Unsupervised clustering identifying natural behavioral cohorts.

---

## 2. Phase 1 — Data Validation, Strict Allowlist & Feature Engineering

### 2.1 The Two-Hotel Scope & Row Representation
- **One row** represents a single customer booking due to arrive between July 1, 2015 and August 31, 2017.
- **Scope:** City Hotel comprises 66.4% of bookings (79,330) with an elevated cancellation rate (~41.7%); Resort Hotel comprises 33.6% (40,060 bookings) with lower cancellation rates (~27.8%) and sharp July/August rate peaks.

### 2.2 Strict Target Leakage Guard & Allowlist
To reflect a true **booking-time prediction scenario**, post-booking and operational features are strictly excluded:
- ❌ Excluded: `reservation_status`, `reservation_status_date` (direct target leakage).
- ❌ Excluded: `assigned_room_type` (assigned at check-in, not booking time).
- ❌ Excluded: `booking_changes`, `days_in_waiting_list` (post-booking updates).
- ✅ Allowed Inputs: `hotel`, `lead_time`, `arrival_date_month`, `stays_in_weekend_nights`, `stays_in_week_nights`, `adults`, `children`, `babies`, `meal`, `market_segment`, `distribution_channel`, `reserved_room_type`.

### 2.3 Duplicate Rows Investigation
The dataset contains **31,994 duplicate-looking rows**. 
- **Investigation:** In hospitality distribution, corporate agents, travel groups, and wedding parties regularly reserve multiple identical rooms with identical party sizes, arrival dates, and meals.
- **Decision:** Each booking is an independent contractual transaction with its own individual outcome. Rows were indexed with stable integer IDs (`stable_row_id`) and preserved.

### 2.4 Reusable Feature Engineering (Train & Inference)
1. `total_nights = stays_in_weekend_nights + stays_in_week_nights`
2. `weekend_share = stays_in_weekend_nights / total_nights` (Safely returns `0.0` for 0-night transit bookings, preventing division-by-zero).
3. `party_size = adults + children + babies`
4. `has_children = 1 if (children + babies) > 0 else 0`
5. `month_sin = sin(2π · m / 12)` and `month_cos = cos(2π · m / 12)` (Smooth continuous seasonal transitions across calendar years).

### 2.5 Reproducible Splits (`artifacts/splits.json`)
- **80/20 Holdout Partition:** Fixed random seed `42`.
- **Stratified CV:** 5 folds stratified on `is_canceled` for classification.
- **ADR Filter:** Erroneous accounting adjustments (`adr < 0`) and extreme single anomaly (`adr > 1000`) excluded; genuine `$0.00` complimentary stays preserved.

---

## 3. Phase 2 — Algorithm Benchmark & Comparisons

### 3.1 Room Rate (ADR) Regression Models
- **Selection Metric:** 5-Fold Cross-Validation MAE.
- **Baseline:** Median Regressor (Predicts constant training median `$94.00`).

| Algorithm | Features / Complexity | CV MAE ($) | Holdout MAE ($) | Holdout RMSE ($) | Holdout R² | Latency (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Median Baseline** | Constant $94.00 | $35.81 ± 0.22 | $35.81 | $52.79 | -0.0224 | 0.8 ms |
| **Simple Linear Regression** | `lead_time` only | $36.25 ± 0.23 | $36.25 | $52.07 | 0.0052 | 6.1 ms |
| **Multiple Linear Regression** | All allowlisted features | $23.53 ± 0.21 | $23.53 | $35.38 | 0.5413 | 11.0 ms |
| **Polynomial Regression (Deg 3)** | Poly continuous + One-hot | **$22.08 ± 0.20** | **$22.08** | **$34.19** | **0.5716** | 10.7 ms |

**Why Simple & Multiple Linear Have No Tuning Grid:**  
Ordinary Least Squares (OLS) minimizes unregularized RSS via the closed-form normal equations $\beta = (X^T X)^{-1} X^T y$. Without a penalty parameter ($\lambda$ or $C$), the weights are uniquely determined by linear algebra without hyperparameter search.

---

### 3.2 Cancellation Risk Classifiers
- **Selection Metric:** Mean 5-Fold Cross-Validation Average Precision (PR-AUC) to address class imbalance.
- **Baseline:** Majority Class Classifier (`predict 0`).

| Algorithm | Selected Hyperparameters | Mean CV PR-AUC | Holdout Accuracy | Precision (Canceled) | Recall (Canceled) | F1 Score | ROC-AUC | Holdout PR-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Majority Baseline** | `strategy='most_frequent'` | 0.3704 | 62.96% | 0.0% | 0.0% | 0.0000 | 0.5000 | 0.3704 |
| **Logistic Regression** | `C=1.0, max_iter=500` | 0.6088 | 68.66% | 61.2% | 40.5% | 0.4870 | 0.7161 | 0.6088 |
| **K-Nearest Neighbors** | `k=21, weights='distance'` | 0.7656 | 76.48% | 71.9% | 60.1% | 0.6548 | 0.8171 | 0.7656 |
| **Gaussian Naive Bayes** | `var_smoothing=0.1` | 0.5843 | 60.58% | 48.7% | 75.3% | 0.5919 | 0.6962 | 0.5843 |
| **Decision Tree** | `max_depth=12, min_leaf=20` | 0.7485 | 74.78% | 68.4% | 59.8% | 0.6382 | 0.8069 | 0.7485 |
| **Random Forest** | `trees=100, depth=16, leaf=10`| **0.7688** | **76.03%** | **74.1%** | **54.5%** | **0.6284** | **0.8203** | **0.7688** |
| **Linear SVM** | `C=0.1, dual='auto'` | 0.6078 | 68.66% | 61.2% | 40.5% | 0.4870 | 0.7161 | 0.6078 |

**Theoretical Insight: Gaussian NB Limitation on Binary Indicators**  
Gaussian Naive Bayes assumes $P(x_i|y) \sim \mathcal{N}(\mu, \sigma^2)$. Applying Gaussian likelihoods to binary indicators (`has_children`) and one-hot categories violates the underlying Bernoulli distribution. Variance smoothing prevents numeric singularities but leaves posterior probabilities uncalibrated.

---

### 3.3 Customer Booking Segmentation (K-Means)
- Evaluated $k \in [2..8]$ on fixed reproducible sample $N = 5,000$.
- **Selected $k = 4$:** Achieves balanced hospitality interpretability (Silhouette = 0.3185, Davies–Bouldin = 1.1685).

| Cluster ID | Actionable Hospitality Segment Name | Share (%) | Median Lead Time | Median Nights | Weekend Share | Median Party Size | Profile Summary |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **0** | **Advance Long-Lead Planners** | 24.3% | 206 days | 3 nights | 33.3% | 2 guests | Early bookers locking in peak dates |
| **1** | **Short-Lead Transient Corporate** | 43.6% | 26 days | 2 nights | 0.0% | 2 guests | Last-minute weekday travelers |
| **2** | **Family & Group Travelers** | 8.8% | 68 days | 3 nights | 33.3% | 3 guests | Large parties with children/dependents |
| **3** | **Weekend Leisure Getaways** | 23.3% | 47 days | 3 nights | 66.7% | 2 guests | Friday–Sunday couples escaping for leisure |

---

## 4. Phase 3 — FastAPI Backend & React Dashboard

### 4.1 Production Architecture
- **FastAPI Lifespan:** Loads all 12 pipelines (`.joblib`) and metrics once into memory.
- **React 19 + TypeScript + Vite:** 4 dedicated screens, responsive Recharts curves, and unified booking predictor.
- **Pydantic Validation:** Guards against invalid bounds (e.g. negative lead time, zero guests).
- **Latency Benchmarks:** Sub-15ms for 9 models; ~32ms for 100-tree Random Forest ensemble.

### 4.2 Scaling Considerations for KNN
KNN computes $O(N \cdot d)$ Euclidean distances per query. In large hotel reservation inventories with millions of records, exact brute-force search creates latency bottlenecks. Production systems must employ Approximate Nearest Neighbors (ANN) indexing like HNSW or FAISS.

### 4.3 Responsible Use of Cancellation Estimates
Cancellation predictions must guide **proactive customer service** (e.g. courteous check-in reminders, flexible date change offers) rather than discriminatory overbooking or unilateral reservation cancellations.

---

## 5. Frequently Asked Viva Voce Questions & Answers

1. **Why exclude `reservation_status` and `assigned_room_type`?**  
   *Answer:* They cause data leakage. `reservation_status` is updated at check-out, and `assigned_room_type` is assigned upon physical arrival. A booking-time model must use only features known at reservation time.

2. **Why evaluate classifiers using Average Precision (PR-AUC) rather than ROC-AUC?**  
   *Answer:* The cancellation rate is 37% (imbalanced). ROC-AUC can be deceptively optimistic because the large number of true negatives inflates the specificity denominator. PR-AUC directly measures precision among predicted positives.

3. **How does cyclical month encoding improve on one-hot or integer encoding?**  
   *Answer:* Integer encoding implies false linear distance (December 12 is far from January 1). One-hot encoding loses calendar ordering. $(\sin(2\pi m/12), \cos(2\pi m/12))$ creates smooth 2D cyclical coordinates with seamless calendar wrap-around.

4. **Why does Linear SVM output a decision score instead of a probability?**  
   *Answer:* Support Vector Machines maximize the geometric margin between hyperplanes ($w^T x + b$). The raw output is signed geometric distance from the separating hyperplane. Probabilities require subsequent Platt scaling.

5. **How did Polynomial Regression compare to Multiple Linear Regression?**  
   *Answer:* Degree 3 polynomial regression reduced holdout MAE from $23.53 to $22.08 and increased $R^2$ from 0.5413 to 0.5716 by capturing non-linear lead time curvature and seasonal interactions.
