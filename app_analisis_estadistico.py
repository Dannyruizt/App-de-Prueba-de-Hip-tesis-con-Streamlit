"""
╔══════════════════════════════════════════════════════════╗
║       LABORATORIO ESTADÍSTICO — Prueba Z Interactiva     ║
║       Probabilidad y Estadística · Streamlit App         ║
╚══════════════════════════════════════════════════════════╝
Dependencias:
    pip install streamlit pandas numpy plotly scipy google-generativeai
Uso:
    streamlit run app_estadistica.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.figure_factory as ff
from scipy import stats
import io

# ── Configuración de página ────────────────────────────────────────────────────
st.set_page_config(
    page_title="Laboratorio Estadístico",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS personalizado ──────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Serif+Display&family=Inter:wght@300;400;500;600&display=swap');

    /* ── Fondo y texto base ── */
    html, body, [data-testid="stAppViewContainer"] {
        background-color: #0d1117;
        color: #e6edf3;
    }
    [data-testid="stAppViewContainer"] > .main {
        background-color: #0d1117;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #161b22 0%, #0d1117 100%);
        border-right: 1px solid #21262d;
    }

    /* ── Tipografía ── */
    h1, h2, h3 { font-family: 'DM Serif Display', serif; }
    p, li, label, div { font-family: 'Inter', sans-serif; }
    code, .monospace { font-family: 'Space Mono', monospace; }

    /* ── Header principal ── */
    .app-header {
        background: linear-gradient(135deg, #1f2937 0%, #111827 50%, #0d1117 100%);
        border: 1px solid #30363d;
        border-radius: 16px;
        padding: 2rem 2.5rem;
        margin-bottom: 1.5rem;
        position: relative;
        overflow: hidden;
    }
    .app-header::before {
        content: '';
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: radial-gradient(circle at 30% 50%, rgba(88, 166, 255, 0.06) 0%, transparent 60%),
                    radial-gradient(circle at 80% 20%, rgba(163, 113, 247, 0.05) 0%, transparent 50%);
        pointer-events: none;
    }
    .app-header h1 {
        font-size: 2.2rem;
        background: linear-gradient(135deg, #58a6ff, #a371f7, #f78166);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0 0 0.3rem 0;
        letter-spacing: -0.02em;
    }
    .app-header p {
        color: #8b949e;
        font-size: 0.95rem;
        margin: 0;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        font-weight: 500;
    }

    /* ── Cards de métricas ── */
    .metric-card {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        transition: border-color 0.2s;
    }
    .metric-card:hover { border-color: #58a6ff; }
    .metric-label {
        font-size: 0.78rem;
        color: #8b949e;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        font-weight: 600;
        margin-bottom: 0.3rem;
    }
    .metric-value {
        font-family: 'Space Mono', monospace;
        font-size: 1.6rem;
        color: #58a6ff;
        font-weight: 700;
        line-height: 1;
    }

    /* ── Badges de decisión ── */
    .badge-reject {
        display: inline-block;
        background: linear-gradient(135deg, #da3633, #b91c1c);
        color: white;
        font-family: 'Space Mono', monospace;
        font-size: 1rem;
        font-weight: 700;
        padding: 0.6rem 1.4rem;
        border-radius: 8px;
        letter-spacing: 0.05em;
        border: 1px solid #f85149;
        box-shadow: 0 0 20px rgba(248, 81, 73, 0.3);
    }
    .badge-fail {
        display: inline-block;
        background: linear-gradient(135deg, #1a7f37, #15803d);
        color: white;
        font-family: 'Space Mono', monospace;
        font-size: 1rem;
        font-weight: 700;
        padding: 0.6rem 1.4rem;
        border-radius: 8px;
        letter-spacing: 0.05em;
        border: 1px solid #3fb950;
        box-shadow: 0 0 20px rgba(63, 185, 80, 0.3);
    }

    /* ── Sección de resultado Z ── */
    .result-box {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 1.5rem 2rem;
        margin: 1rem 0;
    }

    /* ── Chat / IA response ── */
    .ai-response {
        background: linear-gradient(135deg, #161b22, #0d1117);
        border: 1px solid #58a6ff44;
        border-left: 3px solid #58a6ff;
        border-radius: 0 12px 12px 0;
        padding: 1.5rem 2rem;
        font-size: 0.95rem;
        line-height: 1.7;
        color: #c9d1d9;
    }

    /* ── Tabs ── */
    [data-testid="stTabs"] [data-baseweb="tab-list"] {
        background: #161b22;
        border-radius: 10px;
        padding: 4px;
        gap: 4px;
        border: 1px solid #30363d;
    }
    [data-testid="stTabs"] [data-baseweb="tab"] {
        background: transparent;
        color: #8b949e;
        font-family: 'Inter', sans-serif;
        font-weight: 500;
        border-radius: 8px;
        border: none;
        padding: 0.5rem 1.2rem;
        font-size: 0.9rem;
    }
    [data-testid="stTabs"] [aria-selected="true"] {
        background: #21262d !important;
        color: #58a6ff !important;
    }

    /* ── Inputs & sliders ── */
    [data-testid="stNumberInput"] input,
    [data-testid="stTextInput"] input {
        background: #161b22 !important;
        border: 1px solid #30363d !important;
        color: #e6edf3 !important;
        border-radius: 8px !important;
        font-family: 'Space Mono', monospace !important;
    }
    [data-testid="stSelectbox"] > div > div {
        background: #161b22 !important;
        border: 1px solid #30363d !important;
        color: #e6edf3 !important;
    }

    /* ── Sidebar ── */
    .sidebar-section {
        background: #21262d;
        border: 1px solid #30363d;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin: 0.8rem 0;
    }
    .sidebar-title {
        font-family: 'Space Mono', monospace;
        font-size: 0.75rem;
        color: #8b949e;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        margin-bottom: 0.5rem;
    }

    /* ── Divisores ── */
    hr { border-color: #21262d; }

    /* ── Scrollbar ── */
    ::-webkit-scrollbar { width: 6px; height: 6px; }
    ::-webkit-scrollbar-track { background: #0d1117; }
    ::-webkit-scrollbar-thumb { background: #30363d; border-radius: 3px; }
    ::-webkit-scrollbar-thumb:hover { background: #58a6ff; }

    /* ── stMetric override ── */
    [data-testid="metric-container"] {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 1rem 1.2rem;
    }
    [data-testid="metric-container"] label { color: #8b949e !important; }
    [data-testid="metric-container"] [data-testid="stMetricValue"] {
        color: #58a6ff !important;
        font-family: 'Space Mono', monospace !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Helpers de gráficos (tema oscuro) ─────────────────────────────────────────
PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="#0d1117",
    font=dict(family="Inter, sans-serif", color="#c9d1d9"),
    xaxis=dict(gridcolor="#21262d", zerolinecolor="#30363d", linecolor="#30363d"),
    yaxis=dict(gridcolor="#21262d", zerolinecolor="#30363d", linecolor="#30363d"),
    margin=dict(t=40, b=40, l=40, r=20),
)


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown(
        "<h2 style='font-family:DM Serif Display,serif; color:#58a6ff; margin:0 0 0.2rem 0;'>🔬 Lab Estadístico</h2>"
        "<p style='color:#8b949e; font-size:0.8rem; font-family:Space Mono,monospace;'>Probabilidad & Estadística</p>",
        unsafe_allow_html=True,
    )
    st.divider()

    st.markdown("<div class='sidebar-title'>🔑 API Key Gemini</div>", unsafe_allow_html=True)
    gemini_key = st.text_input(
        "API Key",
        type="password",
        placeholder="AIza...",
        help="Obtén tu API Key en https://aistudio.google.com",
        label_visibility="collapsed",
    )
    if gemini_key:
        st.success("✓ API Key configurada", icon="🔒")
    else:
        st.info("Ingresa tu API Key para usar el Oráculo IA", icon="💡")

    st.divider()
    st.markdown("<div class='sidebar-title'>📌 Acerca de</div>", unsafe_allow_html=True)
    st.markdown(
        "<p style='font-size:0.82rem; color:#8b949e; line-height:1.6;'>"
        "Herramienta interactiva para exploración de datos y pruebas de hipótesis. "
        "Desarrollada con Streamlit, Plotly y Gemini AI.</p>",
        unsafe_allow_html=True,
    )

# ══════════════════════════════════════════════════════════════════════════════
# HEADER PRINCIPAL
# ══════════════════════════════════════════════════════════════════════════════
st.markdown(
    """
    <div class='app-header'>
        <h1>Laboratorio de Estadística Inferencial</h1>
        <p>Exploración · Prueba Z · Oráculo IA con Gemini</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ══════════════════════════════════════════════════════════════════════════════
# ESTADO DE SESIÓN
# ══════════════════════════════════════════════════════════════════════════════
if "data" not in st.session_state:
    st.session_state.data = None
if "z_result" not in st.session_state:
    st.session_state.z_result = None

# ══════════════════════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════════════════════
tab1, tab2, tab3 = st.tabs(
    ["📊  Exploración de Datos", "⚗️  Prueba Z", "🤖  Oráculo IA"]
)


# ─────────────────────────────────────────────────────────────────────────────
# TAB 1 — EXPLORACIÓN
# ─────────────────────────────────────────────────────────────────────────────
with tab1:
    st.markdown("### 📂 Fuente de Datos")

    col_src1, col_src2 = st.columns([1, 2])
    with col_src1:
        source = st.radio(
            "Selecciona la fuente:",
            ["📁 Cargar CSV", "🎲 Generar datos sintéticos"],
            horizontal=False,
        )

    data: pd.Series | None = None

    if source == "📁 Cargar CSV":
        with col_src2:
            uploaded = st.file_uploader("Sube tu archivo CSV", type=["csv"])
            if uploaded:
                df_raw = pd.read_csv(uploaded)
                st.dataframe(df_raw.head(), use_container_width=True)
                numeric_cols = df_raw.select_dtypes(include=np.number).columns.tolist()
                if numeric_cols:
                    col_sel = st.selectbox("Columna numérica a analizar:", numeric_cols)
                    data = df_raw[col_sel].dropna()
                else:
                    st.error("El CSV no contiene columnas numéricas.")
    else:
        with col_src2:
            g1, g2, g3 = st.columns(3)
            with g1:
                mu_gen = st.number_input("Media (μ)", value=100.0, step=1.0)
            with g2:
                sigma_gen = st.number_input("Desv. Est. (σ)", value=15.0, step=0.5, min_value=0.1)
            with g3:
                n_gen = st.number_input("N (muestra)", value=100, step=10, min_value=10, max_value=5000)
            if st.button("⚡ Generar datos", use_container_width=True):
                np.random.seed(42)
                data = pd.Series(np.random.normal(mu_gen, sigma_gen, int(n_gen)), name="simulado")
                st.session_state.data = data
                st.success(f"✓ {int(n_gen)} datos generados — N(μ={mu_gen}, σ={sigma_gen})")
        # persistencia
        if st.session_state.data is not None and data is None:
            data = st.session_state.data
        else:
            if data is not None:
             st.session_state.data = data

    if data is not None:
        st.session_state.data = data
        st.divider()

        # ── Estadísticas descriptivas ──────────────────────────────────────
        st.markdown("### 📈 Estadísticas Descriptivas")
        desc = data.describe()
        skew = data.skew()
        kurt = data.kurtosis()

        m1, m2, m3, m4, m5, m6 = st.columns(6)
        metrics = [
            ("N", f"{int(desc['count'])}"),
            ("Media", f"{desc['mean']:.3f}"),
            ("Mediana", f"{desc['50%']:.3f}"),
            ("Desv. Est.", f"{desc['std']:.3f}"),
            ("Asimetría", f"{skew:.3f}"),
            ("Curtosis", f"{kurt:.3f}"),
        ]
        for col, (lbl, val) in zip([m1, m2, m3, m4, m5, m6], metrics):
            col.metric(lbl, val)

        st.divider()

        # ── Gráficos ──────────────────────────────────────────────────────
        st.markdown("### 🖼️ Visualizaciones")
        viz1, viz2 = st.columns(2)

        # Histograma + KDE
        with viz1:
            st.markdown("**Histograma con KDE**")
            x_range = np.linspace(data.min(), data.max(), 300)
            kde = stats.gaussian_kde(data)

            fig_hist = go.Figure()
            fig_hist.add_trace(
                go.Histogram(
                    x=data,
                    nbinsx=30,
                    name="Frecuencia",
                    marker=dict(color="#58a6ff", opacity=0.7, line=dict(color="#0d1117", width=0.5)),
                    histnorm="probability density",
                )
            )
            fig_hist.add_trace(
                go.Scatter(
                    x=x_range,
                    y=kde(x_range),
                    mode="lines",
                    name="KDE",
                    line=dict(color="#a371f7", width=2.5),
                )
            )
            # Curva normal teórica
            norm_y = stats.norm.pdf(x_range, data.mean(), data.std())
            fig_hist.add_trace(
                go.Scatter(
                    x=x_range,
                    y=norm_y,
                    mode="lines",
                    name="Normal teórica",
                    line=dict(color="#3fb950", width=2, dash="dot"),
                )
            )
            fig_hist.update_layout(
                **PLOTLY_LAYOUT,
                legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
                height=360,
            )
            st.plotly_chart(fig_hist, use_container_width=True)

        # Boxplot
        with viz2:
            st.markdown("**Boxplot**")
            fig_box = go.Figure()
            fig_box.add_trace(
                go.Box(
                    y=data,
                    name=data.name or "datos",
                    marker_color="#58a6ff",
                    line_color="#58a6ff",
                    fillcolor="rgba(88,166,255,0.15)",
                    boxmean="sd",
                    notched=True,
                )
            )
            fig_box.update_layout(**PLOTLY_LAYOUT, height=360, showlegend=False)
            st.plotly_chart(fig_box, use_container_width=True)

        st.divider()

        # ── Checkboxes de supuestos ────────────────────────────────────────
        st.markdown("### ✅ Evaluación de Supuestos")
        chk1, chk2 = st.columns(2)

        with chk1:
            if st.checkbox("🔍 Evaluar Normalidad (Shapiro-Wilk)"):
                sample = data if len(data) <= 5000 else data.sample(5000, random_state=1)
                stat_sw, p_sw = stats.shapiro(sample)
                st.markdown(
                    f"""
                    <div class='result-box'>
                        <div class='metric-label'>Shapiro-Wilk</div>
                        <div style='margin-top:0.5rem;'>
                            <code>W = {stat_sw:.4f}</code> &nbsp;|&nbsp;
                            <code>p-value = {p_sw:.4f}</code>
                        </div>
                        <div style='margin-top:0.8rem; color:{"#3fb950" if p_sw > 0.05 else "#f85149"}; font-weight:600;'>
                            {"✓ No se rechaza normalidad (p > 0.05)" if p_sw > 0.05 else "✗ Se rechaza normalidad (p ≤ 0.05)"}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        with chk2:
            if st.checkbox("📦 Identificar Outliers (IQR)"):
                Q1 = data.quantile(0.25)
                Q3 = data.quantile(0.75)
                IQR = Q3 - Q1
                outliers = data[(data < Q1 - 1.5 * IQR) | (data > Q3 + 1.5 * IQR)]
                pct = len(outliers) / len(data) * 100
                st.markdown(
                    f"""
                    <div class='result-box'>
                        <div class='metric-label'>Método IQR (±1.5×IQR)</div>
                        <div style='margin-top:0.5rem;'>
                            <code>Q1 = {Q1:.3f}</code> &nbsp;|&nbsp;
                            <code>Q3 = {Q3:.3f}</code> &nbsp;|&nbsp;
                            <code>IQR = {IQR:.3f}</code>
                        </div>
                        <div style='margin-top:0.8rem; color:{"#f85149" if pct > 5 else "#3fb950"}; font-weight:600;'>
                            {"⚠️" if pct > 5 else "✓"} {len(outliers)} outliers detectados ({pct:.1f}% de los datos)
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
    else:
        st.info("👆 Carga un CSV o genera datos sintéticos para comenzar el análisis.", icon="📊")


# ─────────────────────────────────────────────────────────────────────────────
# TAB 2 — PRUEBA Z
# ─────────────────────────────────────────────────────────────────────────────
with tab2:
    data_z = st.session_state.get("data")

    if data_z is None:
        st.warning(
            "⚠️ Primero ve a la pestaña **Exploración de Datos** y carga o genera un conjunto de datos.",
            icon="📊",
        )
    else:
        st.markdown("### ⚗️ Configuración de la Prueba Z para la Media")

        # ── Hipótesis en LaTeX ─────────────────────────────────────────────
        col_h1, col_h2 = st.columns(2)

        with col_h1:
            mu0 = st.number_input("Media hipotética (H₀: μ₀)", value=100.0, step=0.5)
            sigma_pop = st.number_input("Desv. estándar poblacional (σ)", value=15.0, step=0.5, min_value=0.01)
            alpha = st.slider("Nivel de significancia (α)", min_value=0.01, max_value=0.20, value=0.05, step=0.01)
            tipo = st.selectbox("Tipo de prueba", ["Bilateral", "Cola Izquierda", "Cola Derecha"])

        with col_h2:
            st.markdown("**Hipótesis planteadas:**")
            if tipo == "Bilateral":
                st.latex(r"H_0 : \mu = \mu_0 \quad \text{vs} \quad H_1 : \mu \neq \mu_0")
            elif tipo == "Cola Izquierda":
                st.latex(r"H_0 : \mu \geq \mu_0 \quad \text{vs} \quad H_1 : \mu < \mu_0")
            else:
                st.latex(r"H_0 : \mu \leq \mu_0 \quad \text{vs} \quad H_1 : \mu > \mu_0")

            st.markdown("**Estadístico de prueba:**")
            st.latex(r"Z = \frac{\bar{X} - \mu_0}{\sigma / \sqrt{n}}")

        st.divider()

        # ── Cálculo ───────────────────────────────────────────────────────
        n_z = len(data_z)
        x_bar = data_z.mean()
        z_stat = (x_bar - mu0) / (sigma_pop / np.sqrt(n_z))

        if tipo == "Bilateral":
            p_value = 2 * (1 - stats.norm.cdf(abs(z_stat)))
        elif tipo == "Cola Izquierda":
            p_value = stats.norm.cdf(z_stat)
        else:
            p_value = 1 - stats.norm.cdf(z_stat)

        rechaza = p_value < alpha

        # Guardar en estado para el Oráculo
        st.session_state.z_result = {
            "n": n_z,
            "x_bar": x_bar,
            "mu0": mu0,
            "sigma": sigma_pop,
            "alpha": alpha,
            "tipo": tipo,
            "z_stat": z_stat,
            "p_value": p_value,
            "rechaza": rechaza,
        }

        # ── Métricas ──────────────────────────────────────────────────────
        st.markdown("### 📋 Resultados de la Prueba")
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("N", f"{n_z}")
        r2.metric("Media muestral (x̄)", f"{x_bar:.4f}")
        r3.metric("Estadístico Z", f"{z_stat:.4f}")
        r4.metric("p-value", f"{p_value:.4f}")

        st.markdown("<br>", unsafe_allow_html=True)

        badge_html = (
            "<span class='badge-reject'>✗ &nbsp;RECHAZAR H₀</span>"
            if rechaza
            else "<span class='badge-fail'>✓ &nbsp;NO SE RECHAZA H₀</span>"
        )
        st.markdown(
            f"""
            <div class='result-box' style='display:flex; align-items:center; gap:2rem;'>
                <div>{badge_html}</div>
                <div style='font-size:0.9rem; color:#8b949e; line-height:1.6;'>
                    <strong>p-value = {p_value:.4f}</strong> {"&lt;" if rechaza else "≥"} α = {alpha}<br>
                    {"Existe evidencia estadística suficiente para rechazar H₀." if rechaza
                     else "No existe evidencia estadística suficiente para rechazar H₀."}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.divider()

        # ── Gráfico de la distribución normal estándar ────────────────────
        st.markdown("### 📉 Distribución Normal Estándar y Región de Rechazo")

        x_plot = np.linspace(-4.5, 4.5, 600)
        y_plot = stats.norm.pdf(x_plot)

        fig_z = go.Figure()

        # Curva completa (fondo translúcido)
        fig_z.add_trace(
            go.Scatter(
                x=x_plot, y=y_plot,
                mode="lines",
                line=dict(color="#58a6ff", width=2.5),
                name="N(0,1)",
                fill="tozeroy",
                fillcolor="rgba(88,166,255,0.06)",
            )
        )

        # Región(es) de rechazo en rojo
        def fill_region(x_fill, label="Rechazo"):
            y_fill = stats.norm.pdf(x_fill)
            fig_z.add_trace(
                go.Scatter(
                    x=x_fill, y=y_fill,
                    fill="tozeroy",
                    fillcolor="rgba(248,81,73,0.35)",
                    line=dict(color="rgba(248,81,73,0.8)", width=1.5),
                    name=label,
                    showlegend=(label == "Rechazo"),
                )
            )

        z_crit_left = stats.norm.ppf(alpha / 2 if tipo == "Bilateral" else alpha)
        z_crit_right = stats.norm.ppf(1 - alpha / 2 if tipo == "Bilateral" else 1 - alpha)

        if tipo == "Bilateral":
            fill_region(x_plot[x_plot <= z_crit_left], "Rechazo")
            fill_region(x_plot[x_plot >= z_crit_right], "Rechazo")
        elif tipo == "Cola Izquierda":
            fill_region(x_plot[x_plot <= z_crit_left], "Rechazo")
        else:
            fill_region(x_plot[x_plot >= z_crit_right], "Rechazo")

        # Línea del Z calculado
        fig_z.add_vline(
            x=z_stat,
            line=dict(color="#f0e68c", width=2.5, dash="dash"),
            annotation_text=f"Z = {z_stat:.3f}",
            annotation_position="top",
            annotation=dict(font=dict(color="#f0e68c", size=13, family="Space Mono")),
        )

        fig_z.update_layout(
            **PLOTLY_LAYOUT,
            height=420,
            legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=12)),
            xaxis_title="Z",
            yaxis_title="Densidad",
        )
        st.plotly_chart(fig_z, use_container_width=True)

        # Fórmula del valor crítico
        st.markdown("**Valor(es) crítico(s):**")
        if tipo == "Bilateral":
            st.latex(rf"Z_{{\alpha/2}} = \pm {abs(z_crit_left):.4f}")
        elif tipo == "Cola Izquierda":
            st.latex(rf"Z_{{\alpha}} = {z_crit_left:.4f}")
        else:
            st.latex(rf"Z_{{\alpha}} = {z_crit_right:.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# TAB 3 — ORÁCULO IA
# ─────────────────────────────────────────────────────────────────────────────
with tab3:
    st.markdown("### 🤖 Oráculo IA — Análisis con Gemini")
    st.markdown(
        "<p style='color:#8b949e;'>Envía los resultados de la Prueba Z a Gemini para obtener "
        "una explicación pedagógica de la decisión y validación de supuestos.</p>",
        unsafe_allow_html=True,
    )

    if not gemini_key:
        st.warning("🔑 Ingresa tu API Key de Gemini en el panel lateral para continuar.", icon="⚠️")
    elif st.session_state.z_result is None:
        st.info("⚗️ Primero ejecuta la Prueba Z en la pestaña correspondiente.", icon="📊")
    else:
        zr = st.session_state.z_result

        # Vista previa del resumen
        st.markdown("#### 📝 Resumen de la Prueba (prompt enviado a Gemini)")
        prompt_text = (
            f"Se realizó una prueba Z con: media muestral = {zr['x_bar']:.4f}, "
            f"media hipotética = {zr['mu0']}, n = {zr['n']}, sigma = {zr['sigma']}, "
            f"alpha = {zr['alpha']}, tipo = {zr['tipo']}. "
            f"El estadístico Z fue = {zr['z_stat']:.4f}. "
            f"¿Se rechaza H0? Explica la decisión y si los supuestos de la prueba son razonables."
        )
        st.code(prompt_text, language="text")

        if st.button("🚀 Consultar al Oráculo", use_container_width=True, type="primary"):
            with st.spinner("🤔 Gemini está analizando tu prueba…"):
                try:
                    import google.generativeai as genai

                    genai.configure(api_key=gemini_key)
                    model_ai = genai.GenerativeModel(
                        model_name="gemini-2.0-flash",
                        system_instruction=(
                            "Eres un profesor experto en Estadística Inferencial. "
                            "Explica de forma clara, pedagógica y estructurada. "
                            "Usa secciones: 1) Decisión estadística, 2) Interpretación práctica, "
                            "3) Validación de supuestos, 4) Recomendaciones. "
                            "Responde siempre en español."
                        ),
                    )
                    response = model_ai.generate_content(prompt_text)
                    ai_text = response.text

                    st.divider()
                    st.markdown("#### 🧠 Respuesta del Oráculo")
                    st.markdown(
                        f"<div class='ai-response'>{ai_text.replace(chr(10), '<br>')}</div>",
                        unsafe_allow_html=True,
                    )

                except ImportError:
                    st.error(
                        "❌ La librería `google-generativeai` no está instalada.\n\n"
                        "Ejecuta: `pip install google-generativeai`"
                    )
                except Exception as e:
                    err = str(e)
                    if "API_KEY" in err.upper() or "invalid" in err.lower():
                        st.error("❌ API Key inválida o sin permisos. Verifica tu clave en Google AI Studio.")
                    elif "quota" in err.lower():
                        st.error("⚠️ Cuota de API agotada. Intenta más tarde.")
                    else:
                        st.error(f"❌ Error al consultar Gemini: {err}")

# ── Footer ─────────────────────────────────────────────────────────────────────
st.divider()
st.markdown(
    "<p style='text-align:center; color:#484f58; font-size:0.8rem; font-family:Space Mono,monospace;'>"
    "Laboratorio Estadístico · Streamlit + Plotly + Gemini AI"
    "</p>",
    unsafe_allow_html=True,
)
