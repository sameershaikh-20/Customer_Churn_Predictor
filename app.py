"""A simple Streamlit dashboard for the Customer Churn Predictor."""

import pandas as pd
import streamlit as st
from sklearn.metrics import confusion_matrix

from model import (
    choose_and_train_model,
    compare_models,
    explain_main_reason,
    load_data,
    make_lift_table,
    split_data,
)

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📶", layout="wide")

# Map a model reason to a simple customer-service action.
SUGGESTED_ACTIONS = {
    "CustServ Calls": "Call the customer and resolve the service issue",
    "Int'l Plan": "Review the international plan and explain suitable options",
    "Day Mins": "Check whether a daytime usage bundle would help",
    "Eve Mins": "Check whether an evening usage bundle would help",
    "Intl Mins": "Review international calling needs",
    "Intl Calls": "Review international calling needs",
    "VMail Plan": "Offer a voicemail feature trial if suitable",
    "VMail Message": "Explain voicemail features and support",
}


@st.cache_resource(show_spinner="Preparing the data and training the models...")
def prepare_project():
    """Load data, compare models, and train the best one."""
    data, features, target, monthly_bill = load_data()
    X_train, X_test, y_train, y_test = split_data(features, target)
    comparison = compare_models(X_train, y_train)
    best_name, best_model = choose_and_train_model(X_train, y_train, comparison)
    probabilities = best_model.predict_proba(X_test)[:, 1]
    reasons = explain_main_reason(best_model, X_test, X_train.median())
    return (
        data, features, target, monthly_bill, X_train, X_test,
        y_test, comparison, best_name, best_model, probabilities, reasons,
    )


(
    data, features, target, monthly_bill, X_train, X_test,
    y_test, comparison, best_name, model, probabilities, reasons,
) = prepare_project()

st.title("📶 Customer Churn Predictor")
st.write(
    "This beginner-friendly demo estimates which customers have a higher churn risk "
    "and helps a marketing team plan a limited retention campaign."
)
st.info(
    "Demo limitation: the supplied dataset has no dates. Its label is historical; "
    "this app does not prove that a customer will leave in the next 30 days. "
    "The ranked list uses held-out sample rows, not a live operator customer list."
)

st.sidebar.header("Campaign assumptions")
gross_margin = st.sidebar.slider("Gross margin (%)", 20, 90, 60) / 100
months_kept = st.sidebar.slider("Months of value kept", 6, 36, 24)
save_rate = st.sidebar.slider("Assumed offer save rate (%)", 5, 60, 30) / 100
offer_cost = st.sidebar.number_input("Cost of one offer ($)", 1, 200, 20)
budget = st.sidebar.number_input("Total campaign budget ($)", 0, 20000, 2000, step=100)


def calculate_expected_gain(churn_probability, monthly_bill):
    """Estimate value saved by an offer, minus the offer cost."""
    expected_value_saved = (
        churn_probability * save_rate * monthly_bill * gross_margin * months_kept
    )
    return expected_value_saved - offer_cost


offer_tab, customer_tab, data_tab, model_tab = st.tabs(
    ["Suggested offer list", "Check one customer", "Data insights", "Model results"]
)

with offer_tab:
    offer_list = pd.DataFrame({
        "Sample customer row": X_test.index,
        "Churn probability": probabilities,
        "Main model reason": reasons.values,
        "Monthly bill ($)": monthly_bill.loc[X_test.index].values,
    })
    offer_list["Expected gain ($)"] = calculate_expected_gain(
        offer_list["Churn probability"], offer_list["Monthly bill ($)"]
    )

    # Only show customers with positive estimated gain, within the budget.
    affordable_offers = int(budget // offer_cost) if offer_cost > 0 else 0
    selected_offers = offer_list[offer_list["Expected gain ($)"] > 0]
    selected_offers = selected_offers.sort_values(
        "Expected gain ($)", ascending=False
    ).head(affordable_offers).copy()
    selected_offers["Suggested action"] = selected_offers["Main model reason"].map(
        SUGGESTED_ACTIONS
    ).fillna("Offer a friendly loyalty check-in")

    first, second, third = st.columns(3)
    first.metric("Customers selected", len(selected_offers))
    second.metric("Estimated offer spend", f"${len(selected_offers) * offer_cost:,.0f}")
    third.metric("Estimated net gain", f"${selected_offers['Expected gain ($)'].sum():,.0f}")

    st.dataframe(
        selected_offers.style.format({
            "Churn probability": "{:.0%}",
            "Monthly bill ($)": "${:.2f}",
            "Expected gain ($)": "${:.2f}",
        }),
        hide_index=True,
        use_container_width=True,
    )
    st.download_button(
        "Download suggested offer list (CSV)",
        selected_offers.to_csv(index=False),
        "suggested_offer_list.csv",
        "text/csv",
    )
    st.caption(
        "Financial results are estimates based on the sidebar assumptions. "
        "A controlled campaign test is needed to measure actual extra customers saved."
    )

with customer_tab:
    st.subheader("Enter a sample customer profile")
    st.write("Change the values below to see how the model responds.")
    left, right = st.columns(2)
    customer = X_train.median().copy()
    customer["Account Length"] = left.slider("Account length (months)", 1, 250, 100)
    customer["Day Mins"] = left.slider("Daytime minutes", 0, 360, 180)
    customer["Eve Mins"] = left.slider("Evening minutes", 0, 370, 200)
    customer["Intl Mins"] = left.slider("International minutes", 0, 20, 10)
    customer["CustServ Calls"] = right.slider("Customer service calls", 0, 9, 1)
    customer["Int'l Plan"] = int(right.checkbox("Has international plan"))
    customer["VMail Plan"] = int(right.checkbox("Has voicemail plan"))
    customer["VMail Message"] = 25 if customer["VMail Plan"] else 0
    monthly_bill_input = right.slider("Estimated monthly bill ($)", 20, 100, 60)

    customer_frame = pd.DataFrame([customer])
    risk = model.predict_proba(customer_frame)[0, 1]
    main_reason = explain_main_reason(model, customer_frame, X_train.median()).iloc[0]
    expected_gain = calculate_expected_gain(risk, monthly_bill_input)

    st.metric("Estimated churn risk", f"{risk:.0%}")
    st.write(f"**Main model reason:** {main_reason}")
    if expected_gain > 0:
        action = SUGGESTED_ACTIONS.get(main_reason, "Offer a friendly loyalty check-in")
        st.success(f"Suggested action: {action}. Estimated net gain: ${expected_gain:.2f}.")
    else:
        st.info("No offer suggested: the estimated value is lower than the offer cost.")
    st.caption(
        "The reason is an indicative model explanation, not proof that this feature caused churn."
    )

with data_tab:
    st.subheader("Dataset overview")
    st.write(f"Rows: **{len(data):,}** | Columns: **{data.shape[1]}**")
    st.write(f"Historical churn rate: **{target.mean():.1%}**")
    st.write(f"Missing values: **{data.isna().sum().sum()}**")
    st.write(f"Duplicate rows: **{data.duplicated().sum()}**")
    left, right = st.columns(2)
    left.subheader("Churn rate by service calls")
    left.bar_chart(target.groupby(features["CustServ Calls"]).mean())
    right.subheader("Churn rate by international plan")
    right.bar_chart(target.groupby(features["Int'l Plan"]).mean())
    st.subheader("Average feature values: stayed vs. left")
    st.dataframe(features.groupby(target.rename("Churned")).mean().T.round(2))

with model_tab:
    st.subheader(f"Selected model: {best_name}")
    st.write("Models are compared with five-fold cross-validation on training data.")
    st.dataframe(comparison, use_container_width=True)
    st.subheader("Lift on the held-out test sample")
    st.dataframe(make_lift_table(y_test, probabilities), hide_index=True)
    st.subheader("Confusion matrix at a 50% threshold")
    matrix = confusion_matrix(y_test, probabilities >= 0.50)
    st.dataframe(pd.DataFrame(
        matrix,
        index=["Actual stayed", "Actual left"],
        columns=["Predicted stayed", "Predicted left"],
    ))
    st.subheader("Features used by the selected model")
    if hasattr(model, "feature_importances_"):
        st.bar_chart(pd.Series(model.feature_importances_, index=features.columns).sort_values())
    st.caption(
        "Feature importance shows which inputs the model used most. It does not show cause and effect."
    )
