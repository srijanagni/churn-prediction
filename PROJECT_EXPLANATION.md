# Project Explanation — E-commerce Customer Churn Analysis

This document explains every step of the project in plain English so you can describe it confidently to anyone — an interviewer, a recruiter, or a colleague.

---

## What is this project about?

A company wants to know: **which customers are going to stop buying from us (churn) before they actually leave?** If the business can identify these customers early, it can offer discounts, improve service, or re-engage them.

We take a dataset of 5,600+ e-commerce customers, analyse their behaviour, and then build a machine learning model that predicts whether a customer will churn or not.

---

## Step-by-Step Explanation

---

### Step 1 — Load the Data

```python
df = pd.read_csv('data/ecommerce_churn.csv')
```

We load the CSV file into a pandas DataFrame.

- `df.shape` → tells us how many rows (customers) and columns (features) we have
- `df.isnull().sum()` → shows which columns have missing values
- `df["Churn"].value_counts()` → shows how many customers churned vs did not

**Why this matters:** Before doing any analysis, you need to understand what data you have and what problems exist in it.

---

### Step 2 — Clean the Data

**2a. Fill missing numeric values with median**
```python
df[col] = df[col].fillna(df[col].median())
```
Some columns like `Tenure`, `WarehouseToHome`, `OrderAmountHikeFromlastYear` have missing values. We fill them with the **median** (not the mean) because the median is not affected by extreme values (outliers). For example, if 99 customers have tenure of 1–12 months and 1 customer has 200 months, the mean is inflated; the median stays realistic.

**2b. Drop duplicate rows**
```python
df = df.drop_duplicates()
```
Removes any rows that appear more than once, which can distort statistics.

**2c. Standardize column names**
```python
df.columns = df.columns.str.strip().str.replace(" ", "_")
```
Converts column names like `"Day Since Last Order"` to `"DaySinceLastOrder"`. This avoids errors when referring to column names in code (spaces break Python syntax in some contexts).

**2d. Encode the Churn column**
```python
if df["Churn"].dtype == object:
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
```
Machine learning models work with numbers, not text. If the Churn column contains "Yes"/"No" strings, we convert them to 1/0.

---

### Step 3 — Exploratory Data Analysis (EDA)

EDA means "look at the data visually to find patterns."

**Chart 1 — Churn Distribution**
A bar chart showing how many customers churned vs did not. This is the first thing any analyst checks. If only 1% of customers churn, the problem is harder to model (class imbalance). This dataset has roughly 16–17% churn, which is workable.

**Chart 2 — Tenure Distribution by Churn**
A histogram where churned and non-churned customers are shown in different colours. You will see that **churned customers cluster heavily in the first 1–3 months**. New customers leave quickly if they don't find value. Long-term customers rarely churn.

**Chart 3 — Order Amount Hike by Churn**
A box plot showing the range of order amount increases for churned vs non-churned customers. Box plots show the median, upper/lower quartile, and outliers at once.

**Chart 4 — Churn Rate by Login Device**
Customers who log in via a mobile phone churn at a different rate than those who use a computer. This tells us which platform the business should focus on.

**Chart 5 — Churn Rate by City Tier**
City Tier 1 = major metro, Tier 2 = mid-size city, Tier 3 = small town. Different tiers have different churn rates, possibly because of delivery time, product availability, or service quality.

**Chart 6 — Churn Rate by Complaint**
This is usually the most striking chart. Customers who raised a complaint have a **much higher churn rate** than those who didn't. This is a direct signal: unresolved complaints drive customers away.

**Chart 7 — Correlation Heatmap**
A grid where each cell shows how strongly two columns are related (values range from -1 to +1). Values close to +1 or -1 mean strong relationship. This helps us decide which features to use in the model.

---

### Step 4 — Statistical Analysis

Here we compare churned vs non-churned customers using numbers instead of charts:

```python
churned     = df[df["Churn"] == 1]
not_churned = df[df["Churn"] == 0]
```

We then compare:
- **Average Tenure** — churned customers have much shorter tenure (confirms the histogram)
- **Complaint Rate** — what % of churned customers had complaints vs non-churned
- **Satisfaction Score** — are churned customers less satisfied? (usually yes)

**Top Correlations with Churn:**
We sort all columns by how strongly they correlate with the Churn column. This tells us which features matter most for prediction. High positive correlation means: when this feature increases, churn increases. High negative correlation means: when this feature increases, churn decreases.

---

### Step 5 — SQL Analysis

We load the cleaned DataFrame into a local SQLite database and run 10 SQL queries:

```python
conn = sqlite3.connect("data/churn.db")
df.to_sql("churn", conn, if_exists="replace", index=False)
```

**Why use SQL here?** Because real companies store customer data in databases (not CSV files). Running SQL on this data shows interviewers that you can work in a database environment, not just in Python.

**Sample query — High-risk customers:**
```sql
SELECT COUNT(*), ROUND(SUM(Churn)*100.0/COUNT(*), 2) AS churn_rate_pct
FROM churn
WHERE Tenure < 3 AND Complain = 1;
```
This finds customers who are new (less than 3 months) AND complained. This group almost certainly has the highest churn rate. A business analyst would flag this group for immediate intervention.

---

### Step 6 — Feature Engineering and Model Preparation

**Choosing Features:**
```python
feature_cols = ["Tenure", "CityTier", "WarehouseToHome", "NumberOfDeviceRegistered",
                "SatisfactionScore", "NumberOfAddress", "Complain",
                "OrderAmountHikeFromlastYear", "CouponUsed", "OrderCount",
                "DaySinceLastOrder", "CashbackAmount"]
feature_cols = [c for c in feature_cols if c in df.columns]
```

These are the 12 numerical columns that describe customer behaviour. We skip text columns like `PreferredLoginDevice` (for now) because they need a separate step called "encoding."

The line `[c for c in feature_cols if c in df.columns]` is a safety check — if your version of the dataset has slightly different column names, it won't crash. It simply uses whichever columns exist.

**Train/Test Split:**
```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
```

We split the data into:
- **Training set (80%)** — the model learns from this
- **Test set (20%)** — the model is tested on data it has never seen

`stratify=y` means both sets have the same proportion of churned customers. Without stratify, you might accidentally put all the churned customers in training and none in testing.

`random_state=42` makes the split reproducible — anyone running the code gets the same split.

**Feature Scaling:**
```python
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)
```

Logistic regression is sensitive to the scale of features. `Tenure` ranges from 0–61, while `CityTier` ranges from 1–3. Without scaling, the model would give more weight to features with large numbers. StandardScaler converts everything to have mean=0 and standard deviation=1.

**Why `fit_transform` on training but only `transform` on test?**
The scaler must learn the mean and standard deviation from the **training data only**. If you fit on the test data too, you "leak" information about the test set into your model — this is called data leakage and it inflates your accuracy score artificially.

---

### Step 7 — Logistic Regression Model

```python
model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train_scaled, y_train)
```

Logistic regression is the standard starting model for classification problems (predicting Yes/No, 0/1, True/False). It is interpretable, fast, and well-understood by business stakeholders.

`max_iter=1000` — the algorithm needs enough iterations to converge (find the best parameters). The default of 100 sometimes fails for larger datasets.

---

### Step 8 — Model Evaluation

**Accuracy:**
```python
accuracy_score(y_test, y_pred)
```
The percentage of customers correctly classified as churned or not. ~85% accuracy means 85 out of 100 predictions are correct. But accuracy alone can be misleading if classes are imbalanced.

**Confusion Matrix:**
```
                Predicted: Not Churned    Predicted: Churned
Actual: Not Churned        TN                    FP
Actual: Churned            FN                    TP
```
- **TP (True Positive):** Correctly predicted a churner → business can act
- **TN (True Negative):** Correctly predicted a loyal customer → no action needed
- **FP (False Positive):** Wrongly flagged a loyal customer as likely to churn → waste of retention budget
- **FN (False Negative):** Missed a real churner → the customer leaves and the business loses money

For churn prediction, **FN is more costly** — you missed a customer who needed attention.

**ROC Curve and AUC:**
The ROC curve plots True Positive Rate vs False Positive Rate at every possible threshold. AUC (Area Under Curve) summarises this in one number:
- AUC = 1.0 → perfect model
- AUC = 0.5 → random guessing
- AUC = 0.85 → very good model (our typical result)

**Feature Importance:**
```python
importance = pd.Series(model.coef_[0], index=feature_cols)
```
Logistic regression assigns a coefficient to each feature. Larger coefficient = stronger influence on prediction. Positive coefficient = increases churn probability. Negative = decreases churn probability.

This is highly valuable in business — you can say: "Tenure is the biggest predictor. Customers who complain are 2.3x more likely to churn."

---

### Step 9 — Export Results

```python
df.to_csv("data/cleaned_churn.csv", index=False)
results.to_csv("data/churn_predictions.csv", index=False)
```

`cleaned_churn.csv` → the clean version of the data, ready for Power BI or other BI tools.

`churn_predictions.csv` → the test set with three added columns:
- `Actual_Churn` — what actually happened
- `Predicted_Churn` — what the model predicted
- `Churn_Probability` — the model's confidence (e.g. 0.87 = 87% likely to churn)

This file is useful for building a dashboard that shows which customers the model flagged as high risk.

---

## Common Errors and How to Fix Them

| Error | Cause | Fix |
|-------|-------|-----|
| `FileNotFoundError: data/ecommerce_churn.csv` | You haven't downloaded the dataset or placed it in the right folder | Download from Kaggle and save as `data/ecommerce_churn.csv` |
| `KeyError: 'Churn'` | Column is named differently in your version of the dataset | Print `df.columns` to see actual column names |
| `KeyError: 'NumberOfOrders'` | Your dataset uses a different column name | Check `df.columns` and update the script |
| `ValueError: could not convert string to float` | A numeric column contains text values | Check with `df[col].unique()` and either encode or drop |
| `ConvergenceWarning: lbfgs failed to converge` | `max_iter` is too low | Already set to 1000 in our code — no action needed |
| `ValueError: Input contains NaN` | Missing values still exist when model runs | Make sure the cleaning step ran before the model step |

---

## How This Project is Different from Project 1

| | Project 1 (Online Retail) | Project 2 (Churn) |
|---|---|---|
| **Goal** | Understand past sales performance | Predict future customer behaviour |
| **Type of analysis** | Descriptive (what happened) | Predictive (what will happen) |
| **Key technique** | RFM Segmentation | Logistic Regression |
| **SQL focus** | Revenue trends, window functions (LAG) | Customer risk profiling |
| **Output** | Revenue reports, customer segments | Churn probability per customer |

---

## Interview Talking Points

1. **"Why logistic regression and not a more complex model?"**
   Logistic regression is interpretable — business stakeholders can understand what's driving churn. For a first model, it's always better to start simple and explain it clearly than to use a black-box model nobody understands.

2. **"What is AUC and why does it matter here?"**
   AUC measures how well the model separates churners from non-churners at every possible threshold. For churn, the threshold might not be 0.5 — a business might want to flag anyone above 0.3 probability to act aggressively on retention. AUC tells you how reliable the model is regardless of which threshold you pick.

3. **"What would you do to improve this model?"**
   Include categorical features (login device, payment method) by one-hot encoding. Try Random Forest or XGBoost. Add class_weight='balanced' to handle class imbalance. Tune the probability threshold for business goals.

4. **"What does the complaint data tell us?"**
   Customers who complained have significantly higher churn rates. This means the business has a window of opportunity — when a complaint is filed, that's the moment to prioritize resolution to prevent churn.

5. **"How did you handle missing data?"**
   Filled numeric nulls with the median because median is robust to outliers, unlike mean. I also documented which columns had missing values so a stakeholder would know where the data quality could be improved.

---

## Resume Descriptions

### One line:
Built a customer churn prediction model using Python and SQL on 5,600+ e-commerce records; logistic regression achieved ~85% accuracy and identified tenure and complaints as top churn drivers.

### Two lines:
Analysed e-commerce customer churn using Python (pandas, scikit-learn) and SQL; performed statistical EDA across 5,600+ records to identify key churn drivers. Built a logistic regression model (~85% accuracy, AUC 0.85), evaluated with confusion matrix and ROC curve, and exported churn probability scores for business reporting.

### Bullet points (recommended for resume):
- Cleaned and analysed 5,600+ e-commerce customer records using Python (pandas, seaborn), identifying tenure, complaints, and satisfaction as primary churn drivers
- Built a logistic regression model in scikit-learn with ~85% accuracy and ROC-AUC of 0.85; evaluated using confusion matrix and classification report
- Wrote 10 SQL queries in SQLite to profile high-risk customer segments, including customers with short tenure and unresolved complaints
- Exported churn probability scores per customer for downstream business reporting and dashboard integration
