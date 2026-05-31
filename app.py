import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="Employee Attrition Dashboard",
    page_icon="📊",
    layout="wide"
)

# ==========================================
# LOAD MODEL AND DATA
# ==========================================

model = joblib.load("employee_attrition_model.pkl")
scaler = joblib.load("scaler.pkl")

df = pd.read_csv("palo_alto_networks.csv")

# Clean column names
df.columns = df.columns.str.strip()
df.columns = df.columns.str.replace(" ", "")

# ==========================================
# MAIN TITLE
# ==========================================

st.markdown("""
# 📊 Employee Attrition Prediction Dashboard

### AI-Powered HR Analytics & Risk Scoring System
""")

st.divider()

# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("📌 Dashboard Navigation")

section = st.sidebar.radio(
    "Select Section",
    [
        "🏢 Company Analytics",
        "👤 Individual Employee Profile",
        "📈 Prediction Results"
    ]
)

# ==========================================
# COMPANY ANALYTICS SECTION
# ==========================================

if section == "🏢 Company Analytics":

    st.header("🏢 Company Analytics Dashboard")

    # KPI Metrics

    total_employees = len(df)

    attrition_rate = df['Attrition'].mean() * 100

    avg_income = df['MonthlyIncome'].mean()

    col1, col2, col3 = st.columns(3)

    col1.metric("👨‍💼 Total Employees", total_employees)

    col2.metric("📉 Attrition Rate", f"{attrition_rate:.2f}%")

    col3.metric("💰 Average Income", f"${avg_income:.0f}")

    st.divider()

    # Dataset Preview

    st.subheader("📂 Employee Dataset")

    with st.expander("View Dataset"):
        st.write(df.head(20))

    st.divider()

    # Attrition Pie Chart

    st.subheader("📉 Employee Attrition Distribution")

    attrition_counts = df['Attrition'].value_counts()

    fig1, ax1 = plt.subplots(figsize=(5,5))

    ax1.pie(
        attrition_counts,
        labels=['No Attrition', 'Attrition'],
        autopct='%1.1f%%'
    )

    st.pyplot(fig1)

    st.divider()

    # Department Count

    st.subheader("🏢 Department Wise Employee Count")

    fig2, ax2 = plt.subplots(figsize=(8,5))

    sns.countplot(
        data=df,
        x='Department',
        ax=ax2
    )

    plt.xticks(rotation=15)

    st.pyplot(fig2)

    st.divider()

    # Job Satisfaction

    st.subheader("😊 Job Satisfaction Levels")

    fig3, ax3 = plt.subplots(figsize=(7,5))

    sns.countplot(
        data=df,
        x='JobSatisfaction',
        ax=ax3
    )

    st.pyplot(fig3)

    st.divider()

    # Monthly Income

    st.subheader("💰 Monthly Income Distribution")

    fig4, ax4 = plt.subplots(figsize=(8,5))

    sns.histplot(
        df['MonthlyIncome'],
        bins=20,
        kde=True,
        ax=ax4
    )

    st.pyplot(fig4)

    st.divider()

    # Overtime Analysis

    st.subheader("⏰ OverTime vs Attrition")

    fig5, ax5 = plt.subplots(figsize=(8,5))

    sns.countplot(
        data=df,
        x='OverTime',
        hue='Attrition',
        ax=ax5
    )

    st.pyplot(fig5)

    st.divider()

    # Work Life Balance

    st.subheader("⚖️ Work Life Balance")

    fig6, ax6 = plt.subplots(figsize=(7,5))

    sns.countplot(
        data=df,
        x='WorkLifeBalance',
        ax=ax6
    )

    st.pyplot(fig6)

    st.divider()

    # Correlation Heatmap

    st.subheader("🔥 Correlation Heatmap")

    numeric_df = df.select_dtypes(include=np.number)

    fig7, ax7 = plt.subplots(figsize=(12,8))

    sns.heatmap(
        numeric_df.corr(),
        cmap='coolwarm',
        ax=ax7
    )

    st.pyplot(fig7)

# ==========================================
# EMPLOYEE PROFILE SECTION
# ==========================================

elif section == "👤 Individual Employee Profile":

    st.header("👤 Individual Employee Profile")

    # Employee Selection

    employee_index = st.selectbox(
        "Select Employee Index",
        df.index
    )

    employee = df.iloc[employee_index]

    st.divider()

    # Employee Information

    st.subheader("🧾 Employee Information")

    col1, col2 = st.columns(2)

    with col1:
        st.info(f"👤 Age: {employee['Age']}")
        st.info(f"🏢 Department: {employee['Department']}")
        st.info(f"💼 Job Role: {employee['JobRole']}")
        st.info(f"💰 Monthly Income: ${employee['MonthlyIncome']}")

    with col2:
        st.info(f"📅 Total Working Years: {employee['TotalWorkingYears']}")
        st.info(f"🏢 Years At Company: {employee['YearsAtCompany']}")
        st.info(f"⚖️ Work Life Balance: {employee['WorkLifeBalance']}")
        st.info(f"⏰ OverTime: {employee['OverTime']}")

    st.divider()

    # Employee Performance Analysis

    st.subheader("📊 Employee Performance Analysis")

    employee_metrics = {
        'Job Satisfaction': employee['JobSatisfaction'],
        'Environment Satisfaction': employee['EnvironmentSatisfaction'],
        'Work Life Balance': employee['WorkLifeBalance'],
        'Job Involvement': employee['JobInvolvement'],
        'Relationship Satisfaction': employee['RelationshipSatisfaction']
    }

    fig8, ax8 = plt.subplots(figsize=(8,5))

    ax8.bar(
        employee_metrics.keys(),
        employee_metrics.values()
    )

    plt.xticks(rotation=15)

    st.pyplot(fig8)

    st.divider()

    # Salary vs Experience

    st.subheader("💼 Salary vs Experience")

    fig9, ax9 = plt.subplots(figsize=(7,5))

    ax9.scatter(
        employee['TotalWorkingYears'],
        employee['MonthlyIncome'],
        s=300
    )

    ax9.set_xlabel("Total Working Years")

    ax9.set_ylabel("Monthly Income")

    st.pyplot(fig9)

    st.divider()

    # Employee vs Company Average

    st.subheader("⚖️ Employee vs Company Average")

    company_avg_income = df['MonthlyIncome'].mean()

    company_avg_experience = df['TotalWorkingYears'].mean()

    comparison_df = pd.DataFrame({
        'Category': ['Income', 'Experience'],
        'Employee': [
            employee['MonthlyIncome'],
            employee['TotalWorkingYears']
        ],
        'Company Average': [
            company_avg_income,
            company_avg_experience
        ]
    })

    fig10, ax10 = plt.subplots(figsize=(8,5))

    x = np.arange(len(comparison_df['Category']))

    width = 0.35

    ax10.bar(
        x - width/2,
        comparison_df['Employee'],
        width,
        label='Employee'
    )

    ax10.bar(
        x + width/2,
        comparison_df['Company Average'],
        width,
        label='Company Average'
    )

    ax10.set_xticks(x)

    ax10.set_xticklabels(comparison_df['Category'])

    ax10.legend()

    st.pyplot(fig10)

# ==========================================
# PREDICTION SECTION
# ==========================================

elif section == "📈 Prediction Results":

    st.header("📈 Employee Attrition Prediction")

    # Employee Selection

    employee_index = st.selectbox(
        "Select Employee Index",
        df.index
    )

    employee = df.iloc[employee_index]

    # Prepare Data

    input_df = pd.DataFrame([employee])

    categorical_cols = input_df.select_dtypes(
        include=['object', 'string']
    ).columns

    for col in categorical_cols:
        input_df[col] = input_df[col].astype('category').cat.codes

    # Feature Engineering

    input_df['IncomeExperienceRatio'] = (
        input_df['MonthlyIncome'] /
        (input_df['TotalWorkingYears'] + 1)
    )

    input_df['PromotionDelay'] = (
        input_df['YearsSinceLastPromotion'] > 3
    ).astype(int)

    input_df['EngagementScore'] = (
        input_df['JobSatisfaction'] +
        input_df['EnvironmentSatisfaction'] +
        input_df['RelationshipSatisfaction'] +
        input_df['WorkLifeBalance']
    )

    input_df['WorkStress'] = (
        (input_df['OverTime'] == 1) &
        (input_df['WorkLifeBalance'] <= 2)
    ).astype(int)

    # Remove Target

    if 'Attrition' in input_df.columns:
        input_df = input_df.drop('Attrition', axis=1)

    # Scale Data

    scaled_data = scaler.transform(input_df)

    # Prediction

    prediction = model.predict(scaled_data)[0]

    probability = model.predict_proba(scaled_data)[0][1]

    # Risk Category

    if probability < 0.3:
        risk = "Low Risk"

    elif probability < 0.6:
        risk = "Medium Risk"

    else:
        risk = "High Risk"

    st.divider()

    # Prediction Result

    st.subheader("🤖 Prediction Result")

    st.write("Attrition Prediction:", prediction)

    st.write(
        "Attrition Probability:",
        round(probability * 100, 2),
        "%"
    )

    st.divider()

    # Risk Meter

    st.subheader("🚨 Employee Attrition Risk Meter")

    st.progress(float(probability))

    st.write("Risk Category:", risk)

    st.divider()

    # Risk Status

    if probability < 0.3:
        st.success("✅ Employee is likely to stay")

    elif probability < 0.6:
        st.warning("⚠️ Employee has medium attrition risk")

    else:
        st.error("🚨 Employee has high attrition risk")

    st.divider()

    # Feature Importance

    st.subheader("📊 Feature Importance")

    importance = model.feature_importances_

    features = input_df.columns

    importance_df = pd.DataFrame({
        'Feature': features,
        'Importance': importance
    })

    importance_df = importance_df.sort_values(
        by='Importance',
        ascending=False
    )

    fig11, ax11 = plt.subplots(figsize=(10,6))

    sns.barplot(
        data=importance_df.head(10),
        x='Importance',
        y='Feature',
        ax=ax11
    )

    st.pyplot(fig11)