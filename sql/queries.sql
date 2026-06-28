-- ─────────────────────────────────────────────
-- Telco Customer Churn - SQL Queries
-- Database: SQLite (churn.db)
-- Table: telco
-- ─────────────────────────────────────────────


-- ── 1. Overall Churn Rate ──
SELECT
    COUNT(*)                                        AS total_customers,
    SUM(Churn_Flag)                                 AS churned,
    ROUND(SUM(Churn_Flag) * 100.0 / COUNT(*), 2)   AS churn_rate_pct
FROM telco;


-- ── 2. Churn Rate by Contract Type ──
SELECT
    Contract,
    COUNT(*)                                        AS customers,
    SUM(Churn_Flag)                                 AS churned,
    ROUND(SUM(Churn_Flag) * 100.0 / COUNT(*), 2)   AS churn_rate_pct
FROM telco
GROUP BY Contract
ORDER BY churn_rate_pct DESC;


-- ── 3. Churn Rate by Internet Service ──
SELECT
    InternetService,
    COUNT(*)                                        AS customers,
    ROUND(SUM(Churn_Flag) * 100.0 / COUNT(*), 2)   AS churn_rate_pct
FROM telco
GROUP BY InternetService
ORDER BY churn_rate_pct DESC;


-- ── 4. Churn Rate by Payment Method ──
SELECT
    PaymentMethod,
    COUNT(*)                                        AS customers,
    ROUND(SUM(Churn_Flag) * 100.0 / COUNT(*), 2)   AS churn_rate_pct
FROM telco
GROUP BY PaymentMethod
ORDER BY churn_rate_pct DESC;


-- ── 5. Average Tenure and Charges by Churn ──
SELECT
    Churn,
    ROUND(AVG(tenure), 2)           AS avg_tenure,
    ROUND(AVG(MonthlyCharges), 2)   AS avg_monthly_charges,
    ROUND(AVG(TotalCharges), 2)     AS avg_total_charges
FROM telco
GROUP BY Churn;


-- ── 6. Churn Rate by Senior Citizen ──
SELECT
    SeniorCitizen,
    COUNT(*)                                        AS customers,
    ROUND(SUM(Churn_Flag) * 100.0 / COUNT(*), 2)   AS churn_rate_pct
FROM telco
GROUP BY SeniorCitizen;


-- ── 7. High Risk Customers (Month-to-month, < 12 months, high charges) ──
SELECT
    COUNT(*)                                        AS high_risk_customers,
    ROUND(SUM(Churn_Flag) * 100.0 / COUNT(*), 2)   AS churn_rate_pct
FROM telco
WHERE Contract = 'Month-to-month'
  AND tenure < 12
  AND MonthlyCharges > 60;


-- ── 8. Churn Rate by Paperless Billing ──
SELECT
    PaperlessBilling,
    COUNT(*)                                        AS customers,
    ROUND(SUM(Churn_Flag) * 100.0 / COUNT(*), 2)   AS churn_rate_pct
FROM telco
GROUP BY PaperlessBilling;


-- ── 9. Average Charges by Contract Type ──
SELECT
    Contract,
    ROUND(AVG(MonthlyCharges), 2)   AS avg_monthly_charges,
    ROUND(AVG(TotalCharges), 2)     AS avg_total_charges
FROM telco
GROUP BY Contract;


-- ── 10. Top 5 High Churn Segments (Contract + Internet Service) ──
SELECT
    Contract,
    InternetService,
    COUNT(*)                                        AS customers,
    ROUND(SUM(Churn_Flag) * 100.0 / COUNT(*), 2)   AS churn_rate_pct
FROM telco
GROUP BY Contract, InternetService
HAVING customers > 50
ORDER BY churn_rate_pct DESC
LIMIT 5;
