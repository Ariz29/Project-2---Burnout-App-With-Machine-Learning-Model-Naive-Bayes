import streamlit as st
import pandas as pd
import joblib

# =========================
# PAGE CONFIG
# =========================

st.set_page_config(
    page_title="Prediksi Burnout - Ariz Fadilah Tanjung",
    page_icon="🧠",
    layout="wide"
)

# =========================
# CUSTOM CSS
# =========================

st.markdown("""
<style>

.main {
    background-color: #0E1117;
}

.stApp {
    background-color: #0E1117;
    color: white;
}

.title {
    font-size: 40px;
    font-weight: bold;
    color: #4CAFEF;
}

.subtitle {
    font-size: 18px;
    color: #B0B0B0;
}

</style>
""", unsafe_allow_html=True)

# =========================
# LOAD FILES
# =========================

feature_columns = joblib.load(
    'models/feature_columns.pkl'
)

scaler = joblib.load(
    'models/scaler.pkl'
)

model = joblib.load(
    'models/nb_model.pkl'
)

# =========================
# HEADER
# =========================

st.markdown(
    '<p class="title">🧠 Prediksi Burnout With Machine Learning</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">Aplikasi prediksi tingkat burnout menggunakan Machine Learning (Naive Bayes)</p>',
    unsafe_allow_html=True
)

st.divider()

# =========================
# SIDEBAR
# =========================

with st.sidebar:

    st.header("📌 Informasi")

    st.info("""
    Model yang digunakan:
    - Naive Bayes
    """)

    st.warning("""
    Hasil prediksi hanya digunakan
    untuk kebutuhan edukasi dan penelitian.
    """)

# =========================
# INPUT LAYOUT
# =========================


col1, col2 = st.columns(2)

with col1:

    age = st.number_input(
        "Age",
        min_value=20.0,
        max_value=44.0,
        value=None,
        placeholder="Input age"
    )

    experience_years = st.number_input(
        "Experience Years",
        min_value=0.0,
        max_value=50.0,
        value=None,
        placeholder="Input experience years"
    )

    daily_work_hours = st.number_input(
        "Daily Work Hours",
        min_value=0.0,
        max_value=24.0,
        value=None,
        placeholder="Input daily work hours"
    )

    sleep_hours = st.number_input(
        "Sleep Hours",
        min_value=0.0,
        max_value=24.0,
        value=None,
        placeholder="Input sleep hours"
    )

    caffeine_intake = st.number_input(
        "Caffeine Intake",
        min_value=0.0,
        max_value=20.0,
        value=None,
        placeholder="Input caffeine intake"
    )

    bugs_per_day = st.number_input(
        "Bugs Per Day",
        min_value=0.0,
        max_value=20.0,
        value=None,
        placeholder="Input bugs per day"
    )

with col2:

    commits_per_day = st.number_input(
        "Commits Per Day",
        min_value=0.0,
        max_value=50.0,
        value=None,
        placeholder="Input commits per day"
    )

    meetings_per_day = st.number_input(
        "Meetings Per Day",
        min_value=0.0,
        max_value=10.0,
        value=None,
        placeholder="Input meetings per day"
    )

    screen_time = st.number_input(
        "Screen Time (Hours)",
        min_value=0.0,
        max_value=24.0,
        value=None,
        placeholder="Input screen time"
    )

    exercise_hours = st.number_input(
        "Exercise Hours",
        min_value=0.0,
        max_value=24.0,
        value=None,
        placeholder="Input exercise hours"
    )

    stress_level = st.number_input(
        "Stress Level",
        min_value=0.0,
        max_value=100.0,
        value=None,
        step=0.1,
        placeholder="Input stress level"
    )

# =========================
# BUTTON
# =========================

predict_button = st.button(
    "🔍 Predict Burnout Level",
    use_container_width=True
)

# =========================
# FUNCTION: Stress Level Indicator
# =========================
def categorize_stress(stress_value):
    if stress_value <= 34.99:
        return "Low"
    elif 35.0 <= stress_value <= 69.99:
        return "Medium"
    elif 70.0 <= stress_value <= 100.0:
        return "High"
    else:
        return "Invalid"

# =========================
# PREDICTION
# =========================
if predict_button:

    # CREATE INPUT DATA
    input_dict = {
        'age': age,
        'experience_years': experience_years,
        'daily_work_hours': daily_work_hours,
        'sleep_hours': sleep_hours,
        'caffeine_intake': caffeine_intake,
        'bugs_per_day': bugs_per_day,
        'commits_per_day': commits_per_day,
        'meetings_per_day': meetings_per_day,
        'screen_time': screen_time,
        'exercise_hours': exercise_hours,
        'stress_level': stress_level
    }

    input_data = pd.DataFrame([input_dict])
    input_data = input_data[feature_columns]

    # SCALING
    input_scaled = scaler.transform(input_data)

    # MODEL PREDICTION
    prediction = model.predict(input_scaled)[0]
    probabilities = model.predict_proba(input_scaled)[0]

    # STRESS LEVEL CATEGORY
    stress_category = categorize_stress(stress_level)

    st.divider()
    st.subheader("📊 Hasil Prediksi")

    # LABEL RESULT
    if prediction == 0:
        st.success("✅ Tingkat Burnout: Tidak Parah")
    elif prediction == 1:
        st.warning("⚠️ Tingkat Burnout: Cukup Parah")
    elif prediction == 2:
        st.error("🚨 Tingkat Burnout: Sangat Parah")

    # PROBABILITIES
    st.subheader("📈 Probabilitas")
    st.write("Tidak Parah")
    st.progress(float(probabilities[0]))
    st.write(f"{probabilities[0]:.2%}")

    st.write("Cukup Parah")
    st.progress(float(probabilities[1]))
    st.write(f"{probabilities[1]:.2%}")

    st.write("Sangat Parah")
    st.progress(float(probabilities[2]))
    st.write(f"{probabilities[2]:.2%}")

    # METRICS
    st.subheader("📌 Ringkasan Input")
    m1, m2, m3 = st.columns(3)
    m1.metric("Stress Level", f"{stress_level} ({stress_category})")
    m2.metric("Work Hours", daily_work_hours)
    m3.metric("Sleep Hours", sleep_hours)

    # DEBUG
    with st.expander("⚙️ Debug Input"):
        st.write(input_data)
        st.write(f"Jumlah fitur: {input_data.shape[1]}")
        st.write(feature_columns)
        

