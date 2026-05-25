from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "model"
LOGO_PATH = BASE_DIR / "assets" / "uninassau.png"

st.set_page_config(
    page_title="HealthPredict",
    page_icon="HP",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_artifacts():
    model_artifact = joblib.load(MODEL_DIR / "diabetes_model.pkl")
    scaler_artifact = joblib.load(MODEL_DIR / "scaler.pkl")
    columns_artifact = joblib.load(MODEL_DIR / "columns.pkl")
    return model_artifact, scaler_artifact, columns_artifact


model, scaler, columns = load_artifacts()

st.markdown(
    """
    <style>
        :root {
            --brand: #0f766e;
            --brand-dark: #115e59;
            --ink: #172033;
            --muted: #64748b;
            --line: #d9e2ec;
            --soft: #f4f8fb;
            --warning: #b45309;
            --danger: #b91c1c;
            --success: #15803d;
        }

        .stApp {
            background:
                linear-gradient(180deg, #f8fbfc 0%, #eef5f7 100%);
            color: var(--ink);
        }

        section[data-testid="stSidebar"] {
            background: #ffffff;
            border-right: 1px solid var(--line);
        }

        section[data-testid="stSidebar"] * {
            color: var(--ink);
        }

        section[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
        section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] * {
            color: #475569;
        }

        .block-container {
            padding-top: 4.4rem;
            padding-bottom: 2.5rem;
            max-width: 1180px;
        }

        .app-header {
            border-bottom: 1px solid var(--line);
            margin-bottom: 1.5rem;
            padding-bottom: 1.1rem;
        }

        .brand-logo {
            margin-bottom: 1.1rem;
            max-width: 360px;
        }

        .eyebrow {
            color: var(--brand-dark);
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0;
            margin-bottom: 0.35rem;
            text-transform: uppercase;
        }

        .app-title {
            color: var(--ink);
            font-size: 2.6rem;
            font-weight: 800;
            letter-spacing: 0;
            line-height: 1.05;
            margin: 0;
        }

        .app-subtitle {
            color: var(--muted);
            font-size: 1.02rem;
            line-height: 1.55;
            max-width: 760px;
            margin-top: 0.7rem;
        }

        .section-title {
            color: var(--ink);
            font-size: 1.18rem;
            font-weight: 750;
            margin: 0 0 0.25rem;
        }

        .section-copy {
            color: var(--muted);
            font-size: 0.92rem;
            line-height: 1.5;
            margin: 0 0 1rem;
        }

        .result-panel {
            background: #ffffff;
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: 1.15rem 1.2rem;
            min-height: 190px;
        }

        .result-label {
            color: var(--muted);
            font-size: 0.82rem;
            font-weight: 700;
            margin-bottom: 0.35rem;
            text-transform: uppercase;
        }

        .result-value {
            color: var(--ink);
            font-size: 2.25rem;
            font-weight: 800;
            line-height: 1.1;
            margin-bottom: 0.45rem;
        }

        .result-help {
            color: var(--muted);
            font-size: 0.92rem;
            line-height: 1.5;
            margin: 0;
        }

        .risk-low {
            color: var(--success);
        }

        .risk-high {
            color: var(--danger);
        }

        .info-strip {
            background: var(--soft);
            border: 1px solid var(--line);
            border-radius: 8px;
            color: var(--muted);
            font-size: 0.9rem;
            line-height: 1.45;
            padding: 0.9rem 1rem;
        }

        div[data-testid="stMetric"] {
            background: #ffffff;
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: 0.85rem 1rem;
        }

        div[data-testid="stMetricLabel"] p {
            color: var(--muted);
            font-size: 0.82rem;
            font-weight: 700;
        }

        div[data-testid="stMetricValue"] {
            color: var(--ink);
            font-size: 1.35rem;
        }

        .stButton > button,
        [data-testid="stFormSubmitButton"] > button {
            background: var(--brand);
            border: 1px solid var(--brand);
            border-radius: 8px;
            color: #ffffff !important;
            font-weight: 750;
            min-height: 3rem;
            width: 100%;
        }

        .stButton > button *,
        [data-testid="stFormSubmitButton"] > button * {
            color: #ffffff !important;
            font-weight: 750;
        }

        .stButton > button:hover,
        [data-testid="stFormSubmitButton"] > button:hover {
            background: var(--brand-dark);
            border-color: var(--brand-dark);
            color: #ffffff !important;
        }

        .stButton > button:hover *,
        [data-testid="stFormSubmitButton"] > button:hover * {
            color: #ffffff !important;
        }

        .stButton > button:focus,
        [data-testid="stFormSubmitButton"] > button:focus {
            background: var(--brand-dark);
            border-color: var(--brand-dark);
            color: #ffffff !important;
            box-shadow: 0 0 0 0.15rem rgba(15, 118, 110, 0.2);
        }

        [data-testid="stSelectbox"] label,
        [data-testid="stNumberInput"] label {
            color: var(--ink);
            font-weight: 650;
        }

        footer {
            visibility: hidden;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

gender_options = {
    "Feminino": "Female",
    "Masculino": "Male",
    "Outro": "Other",
}

yes_no_options = {
    "Não": 0,
    "Sim": 1,
}

smoking_options = {
    "Nunca fumou": "never",
    "Ex-fumante": "former",
    "Fumante atual": "current",
    "Não fuma atualmente": "not current",
    "Já fumou alguma vez": "ever",
    "Sem informação": "No Info",
}

with st.sidebar:
    st.image(str(LOGO_PATH), use_container_width=True)
    st.divider()
    st.markdown("### HealthPredict")
    st.caption("Triagem acadêmica para estimar risco de diabetes.")
    st.divider()
    st.markdown("**Como interpretar**")
    st.caption(
        "A previsão indica risco estatístico com base nos dados informados. "
        "Ela não substitui avaliação médica, exames ou acompanhamento profissional."
    )
    st.divider()
    st.markdown("**Modelo**")
    st.caption(f"{len(columns)} variáveis utilizadas na previsão.")

st.image(str(LOGO_PATH), width=360)

st.markdown(
    """
    <div class="app-header">
        <div class="eyebrow">Machine Learning para saúde preventiva</div>
        <h1 class="app-title">HealthPredict</h1>
        <p class="app-subtitle">
            Preencha os dados clínicos e comportamentais para estimar o risco de diabetes
            de forma rápida, organizada e transparente.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

form_col, result_col = st.columns([1.25, 0.9], gap="large")

with form_col:
    st.markdown('<h2 class="section-title">Dados do paciente</h2>', unsafe_allow_html=True)
    st.markdown(
        '<p class="section-copy">Informe os campos abaixo para gerar a previsão.</p>',
        unsafe_allow_html=True,
    )

    with st.form("prediction_form"):
        left_col, right_col = st.columns(2, gap="medium")

        with left_col:
            gender_label = st.selectbox("Sexo", list(gender_options.keys()))
            age = st.number_input("Idade", min_value=0, max_value=120, value=30)
            hypertension_label = st.selectbox(
                "Possui hipertensão?", list(yes_no_options.keys())
            )
            heart_disease_label = st.selectbox(
                "Possui doença cardíaca?", list(yes_no_options.keys())
            )

        with right_col:
            smoking_label = st.selectbox(
                "Histórico de tabagismo", list(smoking_options.keys())
            )
            bmi = st.number_input("IMC", min_value=0.0, value=25.0, step=0.1)
            hba1c_level = st.number_input(
                "Nível de HbA1c", min_value=0.0, value=5.5, step=0.1
            )
            blood_glucose_level = st.number_input(
                "Nível de glicose no sangue", min_value=0, value=100, step=1
            )

        submitted = st.form_submit_button("Calcular risco")

with result_col:
    st.markdown('<h2 class="section-title">Resultado</h2>', unsafe_allow_html=True)
    st.markdown(
        '<p class="section-copy">A previsão aparecerá aqui após o cálculo.</p>',
        unsafe_allow_html=True,
    )

    if submitted:
        dados = {
            "gender": gender_options[gender_label],
            "age": age,
            "hypertension": yes_no_options[hypertension_label],
            "heart_disease": yes_no_options[heart_disease_label],
            "smoking_history": smoking_options[smoking_label],
            "bmi": bmi,
            "HbA1c_level": hba1c_level,
            "blood_glucose_level": blood_glucose_level,
        }

        entrada = pd.DataFrame([dados])
        entrada = pd.get_dummies(entrada, drop_first=True)

        for col in columns:
            if col not in entrada.columns:
                entrada[col] = 0

        entrada = entrada[columns]
        entrada_scaled = scaler.transform(entrada)

        resultado = model.predict(entrada_scaled)
        probabilidade = model.predict_proba(entrada_scaled)[0][1]
        risk_class = "risk-high" if resultado[0] == 1 else "risk-low"
        risk_label = "Alto risco" if resultado[0] == 1 else "Baixo risco"

        st.markdown(
            f"""
            <div class="result-panel">
                <div class="result-label">Classificação</div>
                <div class="result-value {risk_class}">{risk_label}</div>
                <p class="result-help">
                    Probabilidade estimada de diabetes: <strong>{probabilidade:.2%}</strong>.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        metric_col_1, metric_col_2 = st.columns(2)
        metric_col_1.metric("Probabilidade", f"{probabilidade:.2%}")
        metric_col_2.metric("Classe prevista", "Risco alto" if resultado[0] == 1 else "Risco baixo")
    else:
        st.markdown(
            """
            <div class="result-panel">
                <div class="result-label">Aguardando dados</div>
                <div class="result-value">Previsão</div>
                <p class="result-help">
                    Após preencher o formulário, clique em Calcular risco para visualizar
                    a classificação e a probabilidade estimada.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown(
    """
    <div class="info-strip">
        Este sistema é apenas um MVP acadêmico e não substitui avaliação médica profissional.
        Em caso de sintomas, alterações em exames ou dúvidas clínicas, procure um profissional de saúde.
    </div>
    """,
    unsafe_allow_html=True,
)
