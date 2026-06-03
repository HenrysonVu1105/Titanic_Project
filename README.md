# Titanic Survival Prediction
> Predicting passenger survival from the Titanic dataset using engineered 
> features and gradient boosting — with honest evaluation and deployment 
> reasoning.

## Results at a Glance
- Test accuracy: 80.5% on held-out data (179 passengers, never seen during training)
- Cross-validated accuracy: 84.6% ± 1.6% (5-fold stratified CV)
- Baselines beaten: majority class (61.6%), sex-only rule (~78%)
- Best model: Gradient Boosting Classifier with engineered features
- Notable engineering decision: removed the "Title" feature after analysis 
  showed it added no predictive value over Sex + Age (demonstrates that 
  feature engineering includes knowing when to remove features)

## Problem
Binary classification: predict whether each passenger survived the Titanic
disaster from demographic and ticketing data (891 passengers, 12 raw features).

## Key Findings from EDA
- Sex dominates survival: women survived at 74% vs men at 19% — a 55-point gap
- Class modifies it: a third-class woman (50% survival) had a higher chance 
  than a first-class man (37%) — sex outweighs class, but class matters within 
  each sex group
- Family size has a U-shape: solo travelers (30%) and large families (16%) 
  fared worse than medium families (58%) — a non-linear pattern that linear 
  correlation analysis misses entirely
- Missingness is signal: 77% of `Cabin` values were missing, but the 
  presence/absence of a cabin assignment itself correlated with survival 
  (HasCabin=1: 67% survival vs HasCabin=0: 30%)

[Insert 2 of your best plots here, e.g., sur_by_sex_and_class.png and family_size.png]

## Feature Engineering
Eight features after engineering (down from 12 raw columns):

| Feature | Source | Rationale |
|---|---|---|
| Sex | original | Strongest single predictor |
| Pclass | original | Captures socioeconomic class |
| Age | imputed by title-group median | Better than global imputation |
| LogFare | log-transform of Fare | Reduced skew from 4.79 to 0.39 |
| FamilyBucket | binned SibSp+Parch+1 | Captures non-linear U-shape |
| HasCabin | boolean from missingness | Missingness itself is informative |
| Embarked | mode-filled | Port of embarkation |

Title was engineered but removed after analysis: cross-validation showed 
identical accuracy with or without it, while variance was slightly lower 
without it. The information Title carried (sex + age) was fully reconstructable 
from existing features.

## Modeling Approach
1. Pipeline architecture: `ColumnTransformer` + classifier in a single 
   sklearn `Pipeline`, ensuring no preprocessing leakage between train and test.
2. Cross-validation: 5-fold stratified CV for honest performance estimates.
3. Models compared (all on identical preprocessor):
   | Model | CV Accuracy |
   |---|---|
   | Logistic Regression | 83.1% ± 1.3% |
   | Random Forest | 81.8% ± 1.7% |
   | Gradient Boosting | 84.6% ± 1.6% |
4. Hyperparameter tuning (GridSearchCV): both LR and GB landed on defaults — 
   suggesting the engineered features were well-suited and no major tuning gain 
   was available.

## Final Evaluation
| Metric | Value |
|---|---|
| Test accuracy | 80.5% |
| Precision (survived) | 81% |
| Recall (survived) | 64% |
| F1 (survived) | 72% |

The model is conservative: it predicts death by default when uncertain (25 false 
negatives vs 10 false positives on the test set), consistent with the majority-class 
bias from the 62/38 class imbalance.

[Insert feature importance plot here]

## Deployment Considerations
The default 0.5 threshold optimizes balanced accuracy, but the right threshold 
depends on the cost of each error type:
- For an academic/historical analysis, the default threshold and F1 metric 
  are appropriate.
- For a search-and-rescue scenario (hypothetical generalization), I'd lower 
  the threshold to ~0.4 to favor recall on survivors — the cost of a false 
  negative (missing a real survivor) far exceeds the cost of a false positive 
  (searching an empty area).

## Honest Discussion of Limitations
- Small test set (179 samples): the 4-point gap between CV (84.6%) and test 
  (80.5%) is likely a mix of test-set noise and mild CV optimism from extensive 
  experimentation.
- Class imbalance not aggressively addressed: I relied on stratified splits 
  and the natural BCE loss. For a higher-stakes deployment, I'd test class 
  weights and SMOTE.
- No external validation: results are from a single dataset. True 
  generalization would require evaluating on an independent ship-disaster 
  dataset, which doesn't exist.

## What I'd Do Next
- Test class weights and SMOTE for handling imbalance
- Try permutation importance for more rigorous feature contribution analysis
- Build a simple Streamlit demo for interactive prediction
- Compare to XGBoost / LightGBM (often top performers on tabular data)

## Repository Structure
\`\`\`
titanic_project/
├── titanic_data/
|   |__ titanic_cleaned.csv              # raw + cleaned CSVs
├── notebooks/
│   ├── titanic_eda.ipynb      # exploration and feature engineering
│   └── titanic_modeling.ipynb # pipeline, CV, tuning, final evaluation
└── README.md
\`\`\`

## Tech Stack
Python, pandas, scikit-learn, matplotlib, seaborn