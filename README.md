# Predicting Factors of Student Depression

**I310D: Intro to Human-Centered Data Science, UT Austin**
**Team Python Warriors:** Hannah Harper, Dhatri Jayanth, Riva Naidu, Hanna Vo

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1-s1ByVdBCQHB6o6SqljhFnt8kL417QLW?usp=sharing)

This repository holds the code we used to find which factors in university students' lives are most associated with depression, and to train a machine learning model that predicts whether a student reports depression.

> ⚠️ This is a class research project. The model is **not** a diagnostic tool and should not be used to make decisions about individual students.

---

## Table of Contents
1. [Repository Structure](#repository-structure)
2. [Dataset](#dataset)
3. [Requirements](#requirements)
4. [How to Run (Google Colab, recommended)](#how-to-run-google-colab-recommended)
5. [How to Run (Locally with Jupyter)](#how-to-run-locally-with-jupyter)
6. [What the Notebook Does](#what-the-notebook-does)
7. [Expected Outputs](#expected-outputs)
8. [Results](#results)
9. [Limitations](#limitations)
10. [Troubleshooting](#troubleshooting)
11. [Team Contributions](#team-contributions)
12. [References](#references)

---

## Repository Structure

```
├── Python_Warriors_Depression_Model.ipynb   # All analysis code: cleaning, EDA, modeling, interpretation
├── requirements.txt                          # Python libraries needed to run the notebook
├── .gitignore                                # Keeps the dataset and saved model out of the repo
└── README.md                                 # This file
```

The dataset is **not included** in this repo. Download it yourself (see below).

---

## Dataset

**Student Depression Detection Dataset**: Haque, Obaidul; Alom, Samiul (2026), Mendeley Data, V2.
DOI: [10.17632/xn9cb5zpgg.2](https://data.mendeley.com/datasets/xn9cb5zpgg/2)

- **4,464** Google Forms survey responses from university students in Dhaka, Bangladesh
- **12 input features:**

| Type | Features |
|---|---|
| Numeric | `Age`, `Current_semester`, `CGPA`, `Cost_without_study` |
| Categorical | `Gender`, `Family_background`, `Relationship_status`, `Marital_status`, `Living_style`, `friend_circle`, `Health_condition`, `Home_division` |

- **Target:** `Depression` (Yes/No). 1,201 students (26.9%) answered Yes and 3,263 (73.1%) answered No.
- There are no missing values and no exact duplicate rows.

We used the Mendeley version (V2) instead of the Kaggle copy because the authors document there how the data was collected.

### Getting the dataset
1. Go to https://data.mendeley.com/datasets/xn9cb5zpgg/2
2. Click **Download All** and unzip the download.
3. Find the CSV file and rename it to exactly **`Student_Depression_Dataset.csv`**. The notebook loads it by this name.

---

## Requirements

- Python 3.9 or newer
- The libraries in `requirements.txt`:

| Library | Used for |
|---|---|
| `pandas`, `numpy` | Loading, cleaning and transforming the data |
| `matplotlib`, `seaborn` | Charts |
| `scikit-learn` | Preprocessing, models, cross-validation, metrics, permutation importance |
| `lime` | Explaining individual predictions |
| `pickle` | Saving the trained model (built into Python) |

Google Colab already has everything except `lime`, and the notebook's first cell installs `lime` automatically.

---

## How to Run (Google Colab, recommended)

1. Open our notebook in Colab: **[Python Warriors notebook](https://colab.research.google.com/drive/1-s1ByVdBCQHB6o6SqljhFnt8kL417QLW?usp=sharing)**. Click **File → Save a copy in Drive** so you can run and edit your own copy.
   - Or go to https://colab.research.google.com, choose **File → Upload notebook**, and upload `Python_Warriors_Depression_Model.ipynb` from this repo.
2. Click the **folder icon** in Colab's left sidebar, then **Upload**, and upload `Student_Depression_Dataset.csv`.
   - Colab deletes uploaded files when the session ends, so you'll need to re-upload the CSV each new session.
3. Choose **Runtime → Run all**.
4. The whole notebook takes about **1–3 minutes**. Most of that is cross-validation and permutation importance.

No GPU is needed. The default CPU runtime is fine.

---

## How to Run (Locally with Jupyter)

```bash
# 1. Clone the repo
git clone <this-repo-url>
cd <repo-folder>

# 2. (Optional) create a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install the libraries
pip install -r requirements.txt
pip install notebook

# 4. Put Student_Depression_Dataset.csv in this same folder

# 5. Start Jupyter and open the notebook
jupyter notebook Python_Warriors_Depression_Model.ipynb
```

Then choose **Kernel → Restart & Run All**.

---

## What the Notebook Does

Run the sections in order, because each one uses variables from the one before.

| Section | What it does |
|---|---|
| **1. Setup** | Installs `lime` if needed, imports libraries, sets `RANDOM_STATE = 42` so results are the same every run, and loads the CSV |
| **2. Clean and preprocess** | Standardizes column names and text (e.g., `"male"` → `"Male"`), converts `Depression` from Yes/No to 1/0, checks missing values, removes exact duplicates, and splits columns into numeric and categorical |
| **3. Explore the data** | Bar chart of how many students reported depression (shows the class imbalance) |
| **4. Prepare features and split** | 80/20 **stratified** train/test split, plus a preprocessing `Pipeline`: numeric features are median-imputed and scaled with `StandardScaler`; categorical features are mode-imputed and one-hot encoded with `OneHotEncoder` |
| **5. Train and compare models** | Trains a **Dummy baseline** (always predicts "No"), **Logistic Regression**, **Decision Tree**, **Random Forest** and **MLP neural network**. The real models use `class_weight="balanced"` because of the imbalance. Uses 5-fold stratified cross-validation on the training set, picks the best model by **F1**, then scores every model on the test set |
| **6. Choosing a cut-off** | Shows how precision and recall change at different probability thresholds (0.3–0.7) |
| **7. Which factors matter most?** | **7.1 Permutation importance:** how much ROC-AUC drops when each feature is shuffled. **7.2 Logistic Regression coefficients:** which specific answers raise or lower risk |
| **8. LIME explanations** | Explains three real test students: one correctly flagged, one missed and one correctly not flagged |
| **9. Bias check** | Compares recall, precision and flag rate across `Gender`, `Living_style` and `Home_division` |
| **10. Predict for a new student** | `predict_student()` returns a risk probability for any set of answers |
| **11. Save the model** | Saves the best model to `depression_model.pkl` with `pickle` |

### Why these choices?
- **Stratified split, class weighting and F1:** only ~27% of students said Yes, so a model that always says "No" already scores ~73% accuracy. We judge models on recall, F1 and ROC-AUC instead of accuracy alone.
- **Pipeline:** the same cleaning steps apply to training data, test data and new students automatically, which prevents data leakage.
- **Fixed random seed (42):** anyone running the notebook gets the same split and the same results.

---

## Expected Outputs

If everything runs correctly, you should see:
- `Shape: (4464, 13)` after loading the data
- `Best model by cross-validated F1: Random Forest`
- A test-set results table matching the one below
- A permutation importance chart with **Health_condition** at the top
- A coefficient chart with **Health_condition_Critical** as the largest positive bar
- Three LIME explanation charts
- Bias tables for Gender, Living_style and Home_division
- A file named `depression_model.pkl` in the working folder

To reload the saved model later:
```python
import pickle
saved = pickle.load(open("depression_model.pkl", "rb"))
model, features = saved["model"], saved["features"]
model.predict_proba(new_data[features])
```

---

## Results

Test-set performance (893 students, the 20% held out):

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Baseline (always "No") | 0.731 | 0.000 | 0.000 | 0.000 | 0.500 |
| Logistic Regression | 0.969 | 0.927 | 0.958 | 0.943 | 0.993 |
| Decision Tree | 0.961 | 0.890 | 0.975 | 0.930 | 0.992 |
| **Random Forest (best)** | **0.989** | **0.991** | **0.967** | **0.979** | **0.999** |
| MLP (Neural Net) | 0.981 | 0.974 | 0.954 | 0.964 | 0.996 |

### Key findings
- **Health Condition** was by far the most important factor. Shuffling it dropped ROC-AUC by about 0.42. A critical or abnormal health condition was strongly linked to depression.
- **Relationship Status** came second. Single students were at higher risk than students in a relationship or married.
- **Friend Circle** came third. Students with no friend circle were at higher risk.
- Age, gender, living style and home division had almost no effect.
- **Bias check:** the model performed similarly across groups. Recall was 0.95 for women and 0.96 for men, and stayed between 0.89 and 1.00 across living styles and home divisions.

---

## Limitations

- **One location:** all data comes from one university in Dhaka, Bangladesh, so results may not generalize to other campuses (such as UT Austin).
- **Self-reported label:** depression is a Yes/No survey answer, not a clinical diagnosis.
- **Possible overlap:** `Health_condition` predicts depression almost perfectly. Students may have counted their mental health when they rated their health, which would explain the very high scores. Future work should test the model without this feature.
- **Association, not causation:** these factors are linked to depression but not proven to cause it.
- **Ethics:** using a model to flag real students would require consent, anonymity and an opt-in approach.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `FileNotFoundError: Student_Depression_Dataset.csv` | Upload the CSV to Colab's Files panel (or the notebook's folder) and check the name matches exactly, including capitals |
| `ModuleNotFoundError: No module named 'lime'` | Run `!pip install lime` in a cell (Colab) or `pip install lime` (local), then restart the runtime |
| LIME chart doesn't show | Newer IPython versions break LIME's HTML view. The notebook falls back to a matplotlib chart, and the printed weights above the chart still show the explanation |
| `NameError` partway through | Sections depend on earlier ones. Use **Run all** instead of running cells out of order |
| Slightly different LIME weights between runs | Normal. LIME uses random sampling, so exact weights can vary a little |

---

## Team Contributions

| Member | Role |
|---|---|
| Hannah Harper | Data cleaning and preprocessing, dividing work, dataset overview |
| Dhatri Jayanth | Designated submitter, results, college health support and conclusion |
| Riva Naidu | Project goal, audience, purpose and context, methodology |
| Hanna Vo | Proposed method and dataset, code checker |

Every member checked one another's work.

---

## References

- Haque, Obaidul; Alom, Samiul (2026), "Student Depression Detection Dataset", Mendeley Data, V2, doi: 10.17632/xn9cb5zpgg.2
- Pedregosa et al. (2011), *Scikit-learn: Machine Learning in Python*, JMLR 12, pp. 2825–2830
- Ribeiro, Singh & Guestrin (2016), *"Why Should I Trust You?": Explaining the Predictions of Any Classifier* (LIME), KDD 2016
