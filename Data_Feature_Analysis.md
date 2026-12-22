# Data and Feature Analysis

## 1. Dataset used

- File: `churn.csv`
- Records: 3,333 customers
- Original columns: 21
- Target column: `Churn?`
- Customers labelled as churned: 483
- Customers labelled as stayed: 2,850
- Historical churn share: 483 / 3,333 = **14.5%**
- Missing values: 0
- Duplicate rows: 0

The dataset is a public telecom teaching dataset. It is useful for demonstrating classification, but it is not supplied by a named mobile operator and does not contain dates.

## 2. Target label

The `Churn?` column is converted into a numeric target:

- `1` = the record is labelled as churned (`True.`)
- `0` = the record is labelled as stayed (`False.`)

The data does not tell us the exact date when a customer left or the number of days before leaving. Therefore, this project classifies the historical label. It cannot prove a next-month or 30-day prediction.

## 3. Preprocessing

1. Read the CSV with Pandas.
2. Convert the churn label to 0 and 1.
3. Convert `Int'l Plan` and `VMail Plan` from yes/no text into 1/0.
4. Remove `Phone` because it is an identifier, not a useful customer behaviour measurement.
5. Remove `State` and `Area Code` from the model to avoid relying on location-like identifiers in this basic demonstration.
6. Remove `Churn?` from the input features because it is the answer the model is trying to predict.
7. Remove charge columns because the charges repeat information already represented by minutes. Keep their sum separately as an estimated monthly bill for the campaign calculation.
8. Split the data into 80% training and 20% test data, using stratification so the churn share stays similar in both sets.

No rows need to be removed for missing values or duplicate records because neither was found in this dataset.

## 4. Feature groups

| Feature group | Example columns | Why they may help |
|---|---|---|
| Account | Account Length | Shows how long the account has existed. |
| Day usage | Day Mins, Day Calls | Shows daytime service use. |
| Evening usage | Eve Mins, Eve Calls | Shows evening service use. |
| Night usage | Night Mins, Night Calls | Shows night service use. |
| International usage | Intl Mins, Intl Calls, Int'l Plan | Shows international calling needs and plan status. |
| Voicemail | VMail Plan, VMail Message | Shows voicemail plan use. |
| Service experience | CustServ Calls | Shows how often the customer contacted support. |

## 5. Simple EDA observations

The following are descriptive patterns in this sample, not proof of cause:

- The overall historical churn share is 14.5%.
- Customers labelled as churned had higher average daytime minutes (206.91) than customers who stayed (175.18).
- Customers labelled as churned had more average customer-service calls (2.23) than customers who stayed (1.45).
- The international plan was present in 28% of churned customers compared with 7% of customers who stayed.
- Voicemail plan use was lower among churned customers (17%) than among customers who stayed (30%).

These patterns can help a marketing team decide what to investigate. They do not mean that changing a feature will automatically prevent churn.

## 6. Feature limitations

- The dataset has no event dates, so time-based churn windows and time-based train/test splits are not possible.
- The dataset does not contain campaign offers, offer acceptance, actual retention after an offer, customer lifetime value, or treatment/control assignment.
- Some feature relationships may be specific to this older teaching dataset.
- The monthly bill is estimated by adding the four charge columns. The business value calculation is illustrative and must be replaced with the operator's real revenue and margin data.

## 7. EDA chart

Run `python analysis.py` to create `outputs/eda_charts.png`. The chart shows the churn label balance, churn rate by customer-service calls, churn rate by international-plan status, and daytime-minute distributions.
