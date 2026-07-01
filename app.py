import streamlit as st
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf

# ---------------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------------

st.set_page_config(
    page_title="Adult Income Prediction Dashboard",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------
# LOAD MODEL
# ---------------------------------------------------------

model = tf.keras.models.load_model("model.keras")
preprocessor = joblib.load("preprocessor.pkl")
df = pd.read_csv("adult.csv")

# ---------------------------------------------------------
# CUSTOM CSS
# ---------------------------------------------------------

st.markdown("""
<style>

.stApp{
background:linear-gradient(to right,#0f2027,#203a43,#2c5364);
color:white;
}

h1,h2,h3,h4,h5{
color:white;
text-align:center;
}

[data-testid="stSidebar"]{
background:#17202A;
}

.block-container{
padding-top:1rem;
}

.card{
background:#1E2A38;
padding:20px;
border-radius:15px;
box-shadow:0px 0px 15px rgba(255,255,255,0.1);
margin-bottom:15px;
}

.metric{
background:#273746;
padding:15px;
border-radius:12px;
text-align:center;
font-size:20px;
font-weight:bold;
color:white;
}

.prediction{
background:#145A32;
padding:20px;
border-radius:15px;
font-size:28px;
text-align:center;
font-weight:bold;
color:white;
}

.footer{
text-align:center;
color:white;
font-size:15px;
padding:10px;
}

</style>
""",unsafe_allow_html=True)

# ---------------------------------------------------------
# ANIMATIONS
# ---------------------------------------------------------

st.markdown("""
<div style="font-size:40px;text-align:center;">
🐦 🍃 🌿 🐦 🍃 🌿 🐦
</div>
""",unsafe_allow_html=True)

# ---------------------------------------------------------
# TITLE
# ---------------------------------------------------------

st.title("💼 Adult Income Prediction Dashboard")

st.markdown(
"""
Predict whether an individual's annual income is

# **>50K** or **<=50K**

using an Artificial Neural Network.
"""
)

# ---------------------------------------------------------
# DASHBOARD METRICS
# ---------------------------------------------------------

col1,col2,col3,col4=st.columns(4)

with col1:
    st.metric("Rows",df.shape[0])

with col2:
    st.metric("Columns",df.shape[1])

with col3:
    st.metric("Features",14)

with col4:
    st.metric("Target","Income")
    # ---------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------

st.sidebar.header("📋 Enter Employee Details")

age = st.sidebar.slider("Age", 17, 90, 30)

workclass = st.sidebar.selectbox(
    "Workclass",
    [
        'Federal-gov',
        'Local-gov',
        'Never-worked',
        'Private',
        'Self-emp-inc',
        'Self-emp-not-inc',
        'State-gov',
        'Without-pay'
    ]
)

fnlwgt = st.sidebar.number_input(
    "Final Weight (fnlwgt)",
    10000,
    1500000,
    200000
)

education = st.sidebar.selectbox(
    "Education",
    [
        '10th','11th','12th','1st-4th','5th-6th',
        '7th-8th','9th','Assoc-acdm','Assoc-voc',
        'Bachelors','Doctorate','HS-grad',
        'Masters','Preschool','Prof-school',
        'Some-college'
    ]
)

education_num = st.sidebar.slider(
    "Education Number",
    1,
    16,
    10
)

marital_status = st.sidebar.selectbox(
    "Marital Status",
    [
        'Divorced',
        'Married-AF-spouse',
        'Married-civ-spouse',
        'Married-spouse-absent',
        'Never-married',
        'Separated',
        'Widowed'
    ]
)

occupation = st.sidebar.selectbox(
    "Occupation",
    [
        'Adm-clerical',
        'Armed-Forces',
        'Craft-repair',
        'Exec-managerial',
        'Farming-fishing',
        'Handlers-cleaners',
        'Machine-op-inspct',
        'Other-service',
        'Priv-house-serv',
        'Prof-specialty',
        'Protective-serv',
        'Sales',
        'Tech-support',
        'Transport-moving'
    ]
)

relationship = st.sidebar.selectbox(
    "Relationship",
    [
        'Husband',
        'Not-in-family',
        'Other-relative',
        'Own-child',
        'Unmarried',
        'Wife'
    ]
)

race = st.sidebar.selectbox(
    "Race",
    [
        'Amer-Indian-Eskimo',
        'Asian-Pac-Islander',
        'Black',
        'Other',
        'White'
    ]
)

sex = st.sidebar.radio(
    "Gender",
    ['Female','Male']
)

capital_gain = st.sidebar.number_input(
    "Capital Gain",
    0,
    100000,
    0
)

capital_loss = st.sidebar.number_input(
    "Capital Loss",
    0,
    5000,
    0
)

hours_per_week = st.sidebar.slider(
    "Hours per Week",
    1,
    99,
    40
)
# ---------------------------------------------------------
# NATIVE COUNTRY
# ---------------------------------------------------------

native_country = st.sidebar.selectbox(
    "Native Country",
    [
        'Cambodia','Canada','China','Columbia','Cuba',
        'Dominican-Republic','Ecuador','El-Salvador',
        'England','France','Germany','Greece',
        'Guatemala','Haiti','Holand-Netherlands',
        'Honduras','Hong','Hungary','India',
        'Iran','Ireland','Italy','Jamaica','Japan',
        'Laos','Mexico','Nicaragua',
        'Outlying-US(Guam-USVI-etc)',
        'Peru','Philippines','Poland','Portugal',
        'Puerto-Rico','Scotland','South',
        'Taiwan','Thailand',
        'Trinadad&Tobago',
        'United-States',
        'Vietnam',
        'Yugoslavia'
    ]
)

# ---------------------------------------------------------
# CREATE INPUT DATAFRAME
# ---------------------------------------------------------

input_df = pd.DataFrame({
    "age":[age],
    "workclass":[workclass],
    "fnlwgt":[fnlwgt],
    "education":[education],
    "education.num":[education_num],
    "marital.status":[marital_status],
    "occupation":[occupation],
    "relationship":[relationship],
    "race":[race],
    "sex":[sex],
    "capital.gain":[capital_gain],
    "capital.loss":[capital_loss],
    "hours.per.week":[hours_per_week],
    "native.country":[native_country]
})

# ---------------------------------------------------------
# SHOW INPUT
# ---------------------------------------------------------

st.subheader("📋 Input Details")

st.dataframe(input_df, use_container_width=True)

# ---------------------------------------------------------
# DATASET PREVIEW
# ---------------------------------------------------------

with st.expander("📂 View Dataset"):

    st.dataframe(df.head())

# ---------------------------------------------------------
# PREDICTION BUTTON
# ---------------------------------------------------------

predict = st.button("🚀 Predict Income")

# ---------------------------------------------------------
# PREDICTION
# ---------------------------------------------------------

if predict:

    X = preprocessor.transform(input_df)

    probability = model.predict(X, verbose=0)[0][0]

    prediction = 1 if probability >= 0.5 else 0

    st.balloons()

    st.success("Prediction Completed Successfully!")

    st.markdown("""
    <div style="font-size:50px;text-align:center;">
    🍃 🍂 🍃 🍂 🍃 🍂 🍃
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div style="font-size:45px;text-align:center;">
    🐦 &nbsp;&nbsp; 🐦 &nbsp;&nbsp; 🐦
    </div>
    """, unsafe_allow_html=True)

    if prediction == 1:

        st.markdown("""
        <div class="prediction">
        💰 Income Prediction : >50K
        </div>
        """, unsafe_allow_html=True)

    else:

        st.markdown("""
        <div class="prediction">
        💼 Income Prediction : <=50K
        </div>
        """, unsafe_allow_html=True)

    st.subheader("Prediction Confidence")

    st.progress(float(probability))

    st.write(f"Probability : **{probability*100:.2f}%**")

# ---------------------------------------------------------
# DATASET INFORMATION
# ---------------------------------------------------------

st.markdown("---")

c1, c2, c3 = st.columns(3)

with c1:
    st.info(f"Dataset Shape : {df.shape}")

with c2:
    st.info(f"Missing Values : {df.isnull().sum().sum()}")

with c3:
    st.info("Model : Artificial Neural Network")

# ---------------------------------------------------------
# FEATURE INFORMATION
# ---------------------------------------------------------

st.subheader("📊 Feature Information")

st.write(df.describe())

# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------

st.markdown("---")

st.markdown(
"""
<div class="footer">

❤️ Adult Income Prediction Dashboard

Built using Streamlit • TensorFlow • Scikit-Learn

</div>
""",
unsafe_allow_html=True
)

