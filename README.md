# Customer Churn Predictor

A beginner-friendly Machine Learning and Streamlit project for a mobile service provider churn case study.

## Project files

- `app.py` – Streamlit dashboard.
- `model.py` – data preparation, model comparison, model training, lift and simple explanations.
- `analysis.py` – data checks, EDA charts, model comparison and test evaluation.
- `churn.csv` – teaching dataset used in this project.
- `Solution_Report.pdf` – written case-study report (the presentation is intentionally not included).
- `Data_Feature_Analysis.md` – EDA and feature notes.
- `Evaluation_and_Decision_Plan.md` – metrics, budget logic, campaign test and privacy plan.
- `Campaign_Tracking_Template.csv` – blank template for tracking real campaign outcomes.

## 1. Install packages

Open Terminal in this folder and run:

```bash
python -m pip install -r requirements.txt
```

## 2. Run the analysis

```bash
python analysis.py
```

The program prints the data checks and model results. It saves charts and result tables inside the `outputs` folder.

## 3. Start the Streamlit app

```bash
streamlit run app.py
```

A local browser tab should open with the dashboard.

## How the project works

1. Read the customer CSV file.
2. Convert the churn label into 1 (left) and 0 (stayed).
3. Remove identifiers and repeated charge columns.
4. Compare Logistic Regression, Decision Tree and Random Forest.
5. Choose the model with the best average precision in cross-validation.
6. Test the chosen model on data it did not train on.
7. Rank sample customers and calculate an illustrative offer budget.

## Important limitations

- The supplied dataset has no dates. It cannot establish a real 30-day or next-month churn forecast window.
- The ranked list is made from a held-out sample in this teaching dataset. A real operator would score its current active customers.
- The save rate, gross margin and months of customer value are assumptions, not measured facts.
- Model reasons are indicative explanations, not causal proof.
- A randomized control group is needed to measure whether offers actually prevent additional churn.
- The dataset is a public teaching dataset, not a real operator's private customer file.

## Beginner note

The code uses small functions with clear names and comments. You can read `model.py` from top to bottom to understand each step.
