# Evaluation and Decision Plan

## 1. Model comparison

The three models are compared using five-fold stratified cross-validation on the training data. The final test set is not used to select the model.

| Model | Average precision | ROC-AUC | Precision | Recall |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.462 | 0.818 | 0.554 | 0.210 |
| Decision Tree | 0.779 | 0.894 | 0.826 | 0.676 |
| Random Forest | **0.851** | **0.916** | **0.920** | 0.650 |

**Selected model: Random Forest.** It has the highest average precision and ROC-AUC in cross-validation. Average precision is useful here because churn is the smaller class (14.5% of the sample), and the marketing team needs a useful ranked list of likely churners.

### Why this model and not the alternatives?

- **Logistic Regression:** It is simple and easier to explain, but its average precision and recall were much lower in this comparison. It may miss too many churners for this use case.
- **Decision Tree:** It is easier to explain as a set of rules and performed much better than Logistic Regression. However, it had lower average precision than Random Forest.
- **Random Forest:** It combines many decision trees and performed best on average precision. Its trade-off is that the full model is harder to explain than one small tree. The app therefore shows feature importance and an indicative per-customer reason, with a clear warning that these are not causal explanations.

The model choice is based on this dataset and this split. A real operator should repeat validation on recent, representative customer data before deployment.

## 2. Test-set evaluation

The final 20% test sample contains 667 rows. At a 50% probability threshold:

- Churn precision: 0.88
- Churn recall: 0.58
- Churn F1-score: 0.70
- ROC-AUC: 0.896
- PR-AUC / average precision: 0.792
- Confusion matrix: 562 true negatives, 8 false positives, 41 false negatives, 56 true positives.

**Plain meaning:** Of customers predicted to churn, about 88% were labelled as churned in this test sample. The model found about 58% of all churners in the test sample. It missed 41 of 97 churners at the default 50% threshold.

Precision matters because contacting a customer who would stay anyway can waste an offer. Recall matters because missing a customer who is about to leave may lose a retention opportunity. The threshold should be selected with the campaign budget and the cost of missed churn in mind, not automatically fixed at 50%.

## 3. Lift and campaign size

| Ranked group | Customers selected | Churners found | Precision | Recall | Lift |
|---|---:|---:|---:|---:|---:|
| Top 5% | 33 | 32 | 97% | 33% | 6.67x |
| Top 10% | 67 | 58 | 87% | 60% | 5.95x |
| Top 20% | 133 | 79 | 59% | 81% | 4.08x |
| Top 30% | 200 | 81 | 40% | 84% | 2.78x |
| Top 50% | 334 | 85 | 25% | 88% | 1.75x |

Lift compares the churn rate in the selected group with the overall churn rate in the test sample. For example, 6.67x lift means the top 5% group contains churners at about 6.67 times the overall test-sample rate.

A smaller target group gives higher precision but finds fewer total churners. A larger target group finds more churners but includes more customers who may stay anyway. The campaign team should choose the group size that fits its budget and offer capacity.

## 4. Budget and customer-value logic

The app uses the following illustrative calculation:

**Expected net gain per offer** = (churn probability × assumed save rate × monthly bill × gross margin × months of value) − offer cost.

Example assumptions:

- Churn probability = 80% (0.80)
- Assumed offer save rate = 30% (0.30)
- Monthly bill = $60
- Gross margin = 60% (0.60)
- Months of value = 24
- Offer cost = $20

Estimated value saved = 0.80 × 0.30 × $60 × 0.60 × 24 = **$207.36**.

Estimated net gain = $207.36 − $20 = **$187.36**.

This is a worked example, not a measured result. The assumed save rate, margin and value period must be replaced with values supplied by the operator. The app only considers offers with positive estimated gain and limits the number of offers to the budget divided by the cost per offer.

## 5. Avoiding unnecessary discounts

The model should not automatically give a discount to every customer with a high churn probability. The app ranks customers using estimated net gain and only selects positive-gain cases within the budget. In a real campaign, the business should also compare the offer with lower-cost actions such as a service callback, plan review or support follow-up. A discount should be used only when the expected incremental value is greater than the total cost and the customer is eligible.

## 6. Churn window and assumptions

### What the current data supports

The `Churn?` column contains a historical True/False label. No date, churn event timestamp, observation date, or defined forecast horizon is supplied. Therefore, this model is a historical churn classification demonstration. It must not be described as a validated next-30-day churn predictor.

### Proposed operational definition for a future real deployment

For a real operator dataset, define a fixed observation date and use only information available on or before that date. A possible business definition is: **a customer is churned if their service is disconnected within the next 30 days after the observation date**. This is a proposed future definition, not a label that can be reconstructed from the current CSV.

The operator should confirm how voluntary cancellation, non-payment disconnection, temporary suspension, number transfer and reactivation are treated. Build features from the prior 60–90 days and label churn in the following 30 days. Use older periods for training and a later period for testing to avoid time leakage.

### Assumptions used in this classroom demonstration

1. The CSV's `True.` label means churned and `False.` means stayed.
2. The historical label is suitable for a classification exercise.
3. The four charge columns can be summed to estimate a monthly bill.
4. Gross margin, offer save rate and months of value are adjustable assumptions.
5. A positive expected net gain is a screening rule, not a guarantee of profit.
6. The sample dataset is not a live customer list and contains no campaign outcomes.

## 7. Campaign impact measurement plan

1. Score eligible customers using a model trained only on past information.
2. Group customers by risk band and important customer segments.
3. Randomly assign eligible customers within each band to an offer group and a no-offer control group (for example, 50% / 50%).
4. Record offer type, offer cost, assignment date, acceptance, contact result and service status after the agreed follow-up period.
5. Compare churn rates in the offer and control groups. The difference estimates incremental retention, subject to sound random assignment and adequate sample size.
6. Calculate incremental value after offer cost, contact cost and any discount given to customers who would have stayed anyway.
7. Monitor complaints, opt-outs and fairness across customer groups.

The included `Campaign_Tracking_Template.csv` is a blank starting point. Do not fill it with invented campaign outcomes.

## 8. Privacy and risk plan

- Use only data needed for the churn task. Do not include phone numbers or direct identifiers in model inputs or exported offer lists.
- Keep raw customer data in an approved, access-controlled location. Limit access to authorized staff.
- Use secure transfer and storage, and follow the operator's retention and deletion rules.
- Show customer identifiers only to staff who need them to carry out an approved contact.
- Do not expose personal records in screenshots, public demos or GitHub repositories.
- Check model performance across relevant customer segments for uneven errors before operational use.
- Provide a human review step before offers are sent. The model should support staff, not make final customer decisions by itself.
- Log model version, score date, offer decision and outcome so results can be audited.
- Do not treat feature importance or the app's main reason as proof of cause.

## 9. Risks and mitigations

| Risk | Why it matters | Practical mitigation |
|---|---|---|
| Old or unrepresentative data | Customer behaviour changes over time. | Validate on recent operator data and monitor drift. |
| No churn dates | Forecast horizon cannot be verified. | Build dated observation and outcome windows before deployment. |
| False positives | Offers may go to customers who would stay. | Use lift, positive-gain screening and control-group testing. |
| False negatives | Some likely churners are missed. | Review threshold and campaign capacity together. |
| Unproven save rate | Expected profit may be overstated. | Estimate incremental save rate through a randomized test. |
| Privacy exposure | Customer data may be misused. | Minimize data, restrict access and audit exports. |
| Model explanation misunderstood | Correlation may be mistaken for cause. | Label explanations as indicative and require human review. |

## 10. Final recommendation

Use Random Forest as the best-performing model in this classroom comparison, with the ranked list as a decision-support tool. Do not launch real discounts from this sample alone. First obtain dated, current operator data, define the 30-day churn label, validate on a later time period, replace financial assumptions with approved business values, and run a controlled campaign test.
