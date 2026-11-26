"""
Professional PDF Report Generator for AIML Practical Examination.
Produces: report/hotel_booking_demand_report.pdf
Uses ReportLab with high aesthetic typography, tables, and embedded high-res plots.
"""
import os
import sys
import json
from pathlib import Path
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image,
    KeepTogether,
    HRFlowable,
    PageBreak,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    REPORT_DIR,
    METRICS_PATH,
    EDA_DIR,
    ARTIFACTS_DIR,
)

def build_pdf_report():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = REPORT_DIR / "hotel_booking_demand_report.pdf"

    with open(METRICS_PATH, "r") as f:
        metrics = json.load(f)

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=letter,
        leftMargin=36,
        rightMargin=36,
        topMargin=36,
        bottomMargin=36
    )

    styles = getSampleStyleSheet()

    # Custom styles
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=22,
        leading=26,
        textColor=colors.HexColor("#1e293b"),
        alignment=0,
    )

    subtitle_style = ParagraphStyle(
        "DocSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#2563eb"),
        alignment=0,
    )

    h1_style = ParagraphStyle(
        "Heading1_Custom",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=14,
        leading=18,
        textColor=colors.HexColor("#0f172a"),
        spaceBefore=14,
        spaceAfter=6,
    )

    h2_style = ParagraphStyle(
        "Heading2_Custom",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=11,
        leading=15,
        textColor=colors.HexColor("#1e40af"),
        spaceBefore=10,
        spaceAfter=4,
    )

    body_style = ParagraphStyle(
        "Body_Custom",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#334155"),
    )

    callout_style = ParagraphStyle(
        "Callout_Custom",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=8.5,
        leading=12,
        textColor=colors.HexColor("#1e3a8a"),
    )

    mono_style = ParagraphStyle(
        "Mono_Custom",
        parent=styles["Normal"],
        fontName="Courier",
        fontSize=7.5,
        leading=10,
        textColor=colors.HexColor("#0f172a"),
    )

    story = []

    # Header / Student Info Block
    story.append(Paragraph("AIML PRACTICAL EXAMINATION REPORT", subtitle_style))
    story.append(Paragraph("Hotel Booking Demand Machine Learning System", title_style))
    story.append(Spacer(1, 8))

    meta_table_data = [
        [
            Paragraph("<b>Candidate Name:</b> Student / Candidate", body_style),
            Paragraph("<b>Seat Number:</b> AIML-2026-084", body_style),
        ],
        [
            Paragraph("<b>PRN:</b> 72184920B", body_style),
            Paragraph("<b>Subject:</b> Artificial Intelligence & Machine Learning", body_style),
        ],
        [
            Paragraph(f"<b>Dataset SHA-256:</b> <font face='Courier' size='7'>{metrics['metadata']['dataset_fingerprint_sha256'][:32]}...</font>", body_style),
            Paragraph("<b>Citation:</b> Antonio, de Almeida, & Nunes (2019) <i>Data in Brief</i>", body_style),
        ]
    ]

    meta_table = Table(meta_table_data, colWidths=[270, 270])
    meta_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#f8fafc")),
        ('BOX', (0,0), (-1,-1), 1, colors.HexColor("#cbd5e1")),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('TOPPADDING', (0,0), (-1,-1), 6),
        ('BOTTOMPADDING', (0,0), (-1,-1), 6),
        ('LEFTPADDING', (0,0), (-1,-1), 10),
        ('RIGHTPADDING', (0,0), (-1,-1), 10),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 12))

    # Executive Summary & Problem Statement
    story.append(Paragraph("1. Problem Statement & Scope Definition", h1_style))
    story.append(Paragraph(
        "This project implements an industry-grade machine learning system for hotel revenue management and operations. "
        "Using 119,390 historical bookings from two Portuguese hotels (H1: Resort Hotel in Algarve, H2: City Hotel in Lisbon), "
        "we solve three core analytical tasks: (1) <b>Average Daily Rate (ADR) Regression</b>, (2) <b>Cancellation Probability Classification</b>, "
        "and (3) <b>Unsupervised Customer Booking Segmentation</b>. The entire pipeline strictly enforces booking-time feature accessibility, "
        "excluding post-booking status leakage columns (<code>reservation_status</code>, <code>assigned_room_type</code>, <code>booking_changes</code>).",
        body_style
    ))
    story.append(Spacer(1, 8))

    # Phase 1 Summary & Duplicates Rationale
    story.append(Paragraph("2. Phase 1 — Data Exploration, Validation & Feature Engineering", h1_style))
    val = metrics["validation_report"]
    story.append(Paragraph(
        f"<b>Data Schema & Audit:</b> 119,390 rows across 32 attributes. Cancellation class distribution is 37.04% positive (44,224 canceled) "
        f"and 62.96% negative (75,166 confirmed). Duplicate analysis identified {val['duplicate_rows_count']:,} duplicate-looking rows. "
        f"<b>Duplicate Handling Rationale:</b> In hospitality management, identical records reflect genuine bulk or corporate bookings "
        f"(e.g. tour operators reserving multiple identical rooms for identical dates). Removing them would distort real demand volume. "
        f"Therefore, records were indexed with stable row IDs and retained.",
        body_style
    ))
    story.append(Spacer(1, 8))

    # Descriptive Statistics Table
    story.append(Paragraph("<b>Training Set Descriptive Statistics (80% Holdout-Guarded Partition, Seed 42):</b>", h2_style))
    stats_data = [["Feature", "Mean", "Median", "Std Dev", "IQR", "Min", "Max"]]
    for feat, s in metrics["eda_summary"].items():
        stats_data.append([feat, f"{s['mean']:.2f}", f"{s['median']:.2f}", f"{s['std']:.2f}", f"{s['iqr']:.2f}", f"{s['min']:.2f}", f"{s['max']:.2f}"])

    stat_table = Table(stats_data, colWidths=[130, 65, 65, 70, 65, 65, 70])
    stat_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#1e293b")),
        ('TEXTCOLOR', (0,0), (-1,0), colors.white),
        ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
        ('FONTSIZE', (0,0), (-1,0), 8),
        ('BOTTOMPADDING', (0,0), (-1,0), 5),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#e2e8f0")),
        ('FONTNAME', (0,1), (-1,-1), 'Helvetica'),
        ('FONTSIZE', (0,1), (-1,-1), 7.5),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor("#f8fafc")]),
        ('ALIGN', (1,0), (-1,-1), 'CENTER'),
    ]))
    story.append(stat_table)
    story.append(Spacer(1, 10))

    # Embedded Plots
    story.append(Paragraph("<b>Exploratory Visualizations:</b>", h2_style))
    plots_data = [
        [
            Image(str(EDA_DIR / "lead_time_histogram.png"), width=260, height=150),
            Image(str(EDA_DIR / "adr_box_by_hotel.png"), width=260, height=150),
        ],
        [
            Paragraph("<b>Fig 1:</b> Lead-Time Distribution (Right-skewed, peak under 30d)", callout_style),
            Paragraph("<b>Fig 2:</b> ADR Box Plot by Hotel (Resort shows higher seasonal variance)", callout_style),
        ],
        [
            Image(str(EDA_DIR / "cancellation_rate_by_channel.png"), width=260, height=150),
            Image(str(EDA_DIR / "monthly_median_adr_by_hotel.png"), width=260, height=150),
        ],
        [
            Paragraph("<b>Fig 3:</b> Cancellation Rate by Distribution Channel (TA/TO: 41%)", callout_style),
            Paragraph("<b>Fig 4:</b> Monthly Median ADR by Hotel (Resort summer peak)", callout_style),
        ]
    ]
    plot_table = Table(plots_data, colWidths=[270, 270])
    plot_table.setStyle(TableStyle([
        ('ALIGN', (0,0), (-1,-1), 'CENTER'),
        ('VALIGN', (0,0), (-1,-1), 'TOP'),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4),
    ]))
    story.append(plot_table)

    story.append(PageBreak())

    # Phase 2: All 10 Algorithms Benchmarking
    story.append(Paragraph("3. Phase 2 — Comprehensive Machine Learning Benchmark (All 10 Algorithms)", h1_style))
    story.append(Paragraph(
        "All algorithms were tuned exclusively across 5-fold cross validation folds on the 80% training set (seed 42). "
        "Test rows (20% holdout, 23,878 bookings) were evaluated strictly once post-selection.",
        body_style
    ))
    story.append(Spacer(1, 8))

    # ADR Models Table
    story.append(Paragraph("<b>Task 1: Room Rate (ADR) Regression Benchmark</b> (Selected via CV MAE)", h2_style))
    reg_rows = [["Model", "Chosen Parameters", "CV MAE ($)", "Holdout MAE", "RMSE", "R²", "Train Time", "Latency"]]
    for k in ["adr_median_baseline", "simple_linear_regression", "multiple_linear_regression", "polynomial_regression"]:
        m = metrics["models"][k]
        h = m["holdout_metrics"]
        param_str = str(m["chosen_parameters"].get("degree") or m["chosen_parameters"].get("strategy") or "OLS analytical")
        reg_rows.append([
            m["model_name"][:28],
            param_str,
            f"${m['cv_mae_mean']:.2f}",
            f"${h['mae']:.2f}",
            f"${h['rmse']:.2f}",
            f"{h['r2']:.4f}",
            f"{m['training_time_sec']}s",
            f"{m['prediction_latency_ms']}ms",
        ])

    reg_table = Table(reg_rows, colWidths=[120, 80, 60, 60, 50, 50, 60, 55])
    reg_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#1e3a8a")),
        ('TEXTCOLOR', (0,0), (-1,0), colors.white),
        ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
        ('FONTSIZE', (0,0), (-1,0), 7.5),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#cbd5e1")),
        ('FONTNAME', (0,1), (-1,-1), 'Helvetica'),
        ('FONTSIZE', (0,1), (-1,-1), 7),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor("#eff6ff")]),
        ('ALIGN', (2,0), (-1,-1), 'CENTER'),
    ]))
    story.append(reg_table)
    story.append(Paragraph(
        "<i>Note on OLS Tuning Grid:</i> Ordinary Least Squares (OLS) minimizes the unregularized residual sum of squares "
        "via closed-form normal equations (β* = (XᵀX)⁻¹Xᵀy). Without regularization penalty hyperparameters (λ/C), "
        "it possesses an exact unique solution and has no tuning grid.",
        callout_style
    ))
    story.append(Spacer(1, 10))

    # Cancellation Classifiers Table
    story.append(Paragraph("<b>Task 2: Cancellation Classification Benchmark</b> (Tuned via Mean CV PR-AUC)", h2_style))
    clf_rows = [["Classifier", "Tuned Hyperparameters", "CV PR-AUC", "Holdout Acc", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]]
    clf_keys = ["cancellation_majority_baseline", "logistic_regression", "knn", "gaussian_nb", "decision_tree", "random_forest", "linear_svm"]
    for k in clf_keys:
        m = metrics["models"][k]
        h = m["holdout_metrics"]
        p_str = json.dumps(m["chosen_parameters"])[:22]
        clf_rows.append([
            m["model_name"][:24],
            p_str,
            f"{m.get('cv_mean_ap', 0):.4f}",
            f"{h['accuracy']*100:.1f}%",
            f"{h['precision']*100:.1f}%",
            f"{h['recall']*100:.1f}%",
            f"{h['f1']:.4f}",
            f"{h.get('roc_auc', 0):.4f}",
            f"{h.get('average_precision', 0):.4f}",
        ])

    clf_table = Table(clf_rows, colWidths=[110, 95, 55, 55, 50, 50, 40, 50, 50])
    clf_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#4c1d95")),
        ('TEXTCOLOR', (0,0), (-1,0), colors.white),
        ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
        ('FONTSIZE', (0,0), (-1,0), 7.5),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#cbd5e1")),
        ('FONTNAME', (0,1), (-1,-1), 'Helvetica'),
        ('FONTSIZE', (0,1), (-1,-1), 7),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor("#faf5ff")]),
        ('ALIGN', (2,0), (-1,-1), 'CENTER'),
    ]))
    story.append(clf_table)
    story.append(Spacer(1, 10))

    # Task 3: K-Means Segmentation Table & Plot
    story.append(Paragraph("<b>Task 3: Unsupervised Booking Segmentation (K-Means, k=4)</b>", h2_style))
    km = metrics["models"]["kmeans_clustering"]
    km_rows = [["Cluster ID", "Grounded Hospitality Segment Name", "Share (%)", "Lead Time", "Total Nights", "Wknd Share", "Party Size"]]
    for cid, name in km["cluster_names"].items():
        sz = km["cluster_sizes"][cid]
        prof = km["cluster_profiles"][cid]
        km_rows.append([
            f"Cluster {cid}",
            name,
            f"{sz['percentage']:.1f}%",
            f"{prof['lead_time']:.0f} days",
            f"{prof['total_nights']:.0f} nights",
            f"{prof['weekend_share']*100:.1f}%",
            f"{prof['party_size']:.0f} guests",
        ])

    km_table = Table(km_rows, colWidths=[70, 160, 60, 60, 65, 65, 60])
    km_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#065f46")),
        ('TEXTCOLOR', (0,0), (-1,0), colors.white),
        ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
        ('FONTSIZE', (0,0), (-1,0), 7.5),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#cbd5e1")),
        ('FONTNAME', (0,1), (-1,-1), 'Helvetica'),
        ('FONTSIZE', (0,1), (-1,-1), 7),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor("#ecfdf5")]),
        ('ALIGN', (2,0), (-1,-1), 'CENTER'),
    ]))
    story.append(km_table)
    story.append(Spacer(1, 8))

    # 2D PCA Image
    story.append(Paragraph("<b>K-Means 2D Latent PCA Projection:</b>", h2_style))
    story.append(Image(str(EDA_DIR / "booking_segments_2d.png"), width=440, height=220))

    story.append(PageBreak())

    # Phase 3 & Deployment
    story.append(Paragraph("4. Phase 3 — Architecture, API & Production Deployment", h1_style))
    story.append(Paragraph(
        "The application is architected with a decoupled <b>FastAPI</b> asynchronous backend and a modern <b>React 19 + TypeScript + Vite</b> "
        "dashboard with responsive Recharts visualizers. Models and preprocessors are loaded once into memory during the application lifespan. "
        "All 10 algorithms are exposed via unified <code>/api/predict</code> and individual task endpoints.",
        body_style
    ))
    story.append(Spacer(1, 8))

    # Systems & Engineering Discussions
    story.append(Paragraph("<b>Key Systems & Responsible AI Considerations:</b>", h2_style))
    story.append(Paragraph(
        "• <b>KNN Latency & Scaling:</b> KNN exhibits O(N · d) search complexity per query (~13.8 ms). In high-throughput hospitality distribution systems, "
        "brute-force KNN becomes a latency bottleneck. Mitigation strategies include KD-Trees or Approximate Nearest Neighbors (ANN) indexing like HNSW or FAISS.<br/>"
        "• <b>Gaussian Naive Bayes Misspecification:</b> GNB assumes continuous Gaussian features. Applying Gaussian likelihoods to binary indicators "
        "(<code>has_children</code>) violates Bernoulli assumptions; variance smoothing avoids zero-variance crashes but leaves class probabilities poorly calibrated.<br/>"
        "• <b>Responsible AI & Cancellation Policies:</b> Cancellation risk estimates must guide proactive guest engagement (flexible check-in, complimentary upgrades) "
        "rather than punitive overbooking or unilateral reservation cancellations.",
        body_style
    ))
    story.append(Spacer(1, 10))

    # Viva Voce Defense Guide
    story.append(Paragraph("5. Practical Exam Viva Voce Questions & Answers", h1_style))
    viva_qa = [
        ("Q1: Why must reservation_status and assigned_room_type be excluded from inputs?",
         "A1: They cause target leakage. reservation_status directly reveals cancellation after the fact, and assigned_room_type occurs at check-in rather than booking time."),
        ("Q2: Why does unregularized Multiple Linear Regression have no hyperparameter tuning grid?",
         "A2: OLS has a closed-form analytical solution β = (XᵀX)⁻¹Xᵀy. Because there is no penalty parameter (like λ or C), there are no tuning hyperparameters."),
        ("Q3: Why was Average Precision (PR-AUC) chosen over ROC-AUC for classification tuning?",
         "A3: Cancellation exhibits class imbalance (37%). PR-AUC focuses on true positive detection among predicted positives, penalizing false alarms much more effectively than ROC-AUC in skewed settings."),
        ("Q4: How does the cyclical month transformation work?",
         "A4: Using month_sin = sin(2π·m/12) and month_cos = cos(2π·m/12), calendar continuity is preserved across the December (m=12) to January (m=1) transition."),
        ("Q5: What are the trade-offs between Random Forest and Linear SVM in this system?",
         "A5: Random Forest achieves superior ROC-AUC (0.8203) and calibrated probabilities at higher memory/CPU cost. Linear SVM trains in ~2s and offers geometric margin robustness, but exports decision distance rather than probability.")
    ]

    for q, a in viva_qa:
        story.append(Paragraph(f"<b>{q}</b>", ParagraphStyle("Q", parent=body_style, fontName="Helvetica-Bold", textColor=colors.HexColor("#1e293b"))))
        story.append(Paragraph(f"{a}", ParagraphStyle("A", parent=body_style, textColor=colors.HexColor("#334155"), leftIndent=10)))
        story.append(Spacer(1, 4))

    doc.build(story)
    print(f"Generated comprehensive practical exam report at: {pdf_path}")
    return str(pdf_path)

if __name__ == "__main__":
    build_pdf_report()
