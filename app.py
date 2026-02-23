import numpy as np
import streamlit as st
import plotly.graph_objects as go

st.set_page_config(
    page_title="Regresión lineal (Finanzas personales) — Descenso por gradiente",
    layout="wide"
)

def generar_datos(n: int, seed: int, true_w: float = 0.35, true_b: float = 2.0, ruido_std: float = 3.0):
    rng = np.random.default_rng(seed)
    X = np.linspace(8, 60, n)
    y = true_w * X + true_b + rng.normal(0, ruido_std, n)
    return X, y

def mse_cost(X, y, w, b):
    y_pred = w * X + b
    return float(np.mean((y_pred - y) ** 2))

def entrenar_gd(X, y, w0, b0, alpha, epochs, sample_every=100):
    """
    Descenso por gradiente batch para MSE (igual que en clase), con:
    - muestreo de historia de costo para no llenar memoria
    - detección de divergencia (inf/NaN)
    """
    w, b = float(w0), float(b0)
    n = len(y)

    iters_s = []
    cost_s = []

    X = X.astype(np.float64)
    y = y.astype(np.float64)

    last_finite_w, last_finite_b, last_iter = w, b, 0

    for t in range(1, int(epochs) + 1):
        y_pred = w * X + b
        error = y_pred - y

        dw = (2/n) * np.sum(error * X)
        db = (2/n) * np.sum(error)

        w -= alpha * dw
        b -= alpha * db

        cost = float(np.mean(error ** 2))

        if (t == 1) or (t == epochs) or (t % sample_every == 0):
            iters_s.append(t)
            cost_s.append(cost)

        if (not np.isfinite(cost)) or (not np.isfinite(w)) or (not np.isfinite(b)):
            return last_finite_w, last_finite_b, np.array(iters_s), np.array(cost_s), True, last_iter

        last_finite_w, last_finite_b, last_iter = w, b, t

    return w, b, np.array(iters_s), np.array(cost_s), False, int(epochs)

# -----------------------------
# Defaults
# -----------------------------
DEFAULTS = dict(
    n=3000,
    seed=42,
    w0=0.0,
    b0=0.0,
    alpha=0.001,
    epochs=5000,
)

if "params" not in st.session_state:
    st.session_state.params = DEFAULTS.copy()

if "trained" not in st.session_state:
    st.session_state.trained = False

if "results" not in st.session_state:
    st.session_state.results = {}

# -----------------------------
# UI
# -----------------------------
st.title("Regresión lineal (Finanzas personales) — Entrenamiento con descenso por gradiente")

with st.expander("Descripción del problema", expanded=True):
    st.markdown("Una **fintech** quiere predecir el **gasto mensual en tarjeta** de un cliente a partir de su **ingreso mensual**.")
    st.markdown("- **x**: ingreso mensual (miles de pesos)\n- **y**: gasto mensual en tarjeta (miles de pesos)")
    st.markdown("### Modelo")
    st.latex(r"\hat{y} = wx + b")
    st.markdown("**Interpretación:**\n- **w**: cuánto cambia el gasto esperado por cada 1 mil pesos adicionales de ingreso.\n- **b**: gasto base estimado (intercepto).")
    st.markdown("### Optimización (entrenamiento)")
    st.latex(r"\min_{w,b} J(w,b)")
    st.markdown("Función objetivo (MSE):")
    st.latex(r"J(w,b) = \frac{1}{n}\sum_{i=1}^{n}\left(\hat{y}_i-y_i\right)^2")
    st.markdown("Actualización por descenso por gradiente:")
    st.latex(r"w \leftarrow w - \alpha\frac{\partial J}{\partial w}\qquad b \leftarrow b - \alpha\frac{\partial J}{\partial b}")

st.sidebar.header("Controles")

colA, colB = st.sidebar.columns(2)
with colA:
    seed = st.number_input("Semilla (seed)", value=int(st.session_state.params["seed"]), step=1, min_value=0)
with colB:
    n = st.number_input("Número de datos (n)", value=int(st.session_state.params["n"]), step=500, min_value=1000, max_value=30000)

st.sidebar.subheader("Parámetros iniciales")
w0 = st.sidebar.number_input("w inicial", value=float(st.session_state.params["w0"]), step=0.1, format="%.4f")
b0 = st.sidebar.number_input("b inicial", value=float(st.session_state.params["b0"]), step=0.1, format="%.4f")

st.sidebar.subheader("Hiperparámetros de entrenamiento")
alpha = st.sidebar.number_input("α (learning rate)", value=float(st.session_state.params["alpha"]), min_value=0.000001, step=0.0005, format="%.6f")
epochs = st.sidebar.number_input("Iteraciones (epochs)", value=int(st.session_state.params["epochs"]), step=1000, min_value=1, max_value=100000)

btn_train = st.sidebar.button("Entrenar", type="primary")
btn_reset = st.sidebar.button("Reiniciar")

if btn_reset:
    st.session_state.params = DEFAULTS.copy()
    st.session_state.trained = False
    st.session_state.results = {}
    st.rerun()

st.session_state.params.update(dict(n=int(n), seed=int(seed), w0=float(w0), b0=float(b0), alpha=float(alpha), epochs=int(epochs)))

# Datos
X, y = generar_datos(n=int(n), seed=int(seed))

# 1) Antes
st.subheader("1) Antes de entrenar: datos + modelo inicial")
fig1 = go.Figure()
fig1.add_trace(go.Scatter(x=X, y=y, mode="markers", name="Datos (simulados)"))
fig1.add_trace(go.Scatter(x=X, y=w0*X + b0, mode="lines", name="Modelo inicial"))
fig1.update_layout(template="plotly_white",
                   xaxis_title="Ingreso mensual (miles de pesos)",
                   yaxis_title="Gasto mensual en tarjeta (miles de pesos)",
                   height=420,
                   margin=dict(l=30, r=30, t=30, b=40),
                   legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
st.plotly_chart(fig1, use_container_width=True)

# Entrenar
if btn_train:
    cost_init = mse_cost(X, y, w0, b0)
    sample_every = 100 if epochs <= 20000 else 500
    w_final, b_final, iters_s, cost_s, diverged, last_iter = entrenar_gd(X, y, w0, b0, alpha, epochs, sample_every=sample_every)
    cost_final = mse_cost(X, y, w_final, b_final)

    st.session_state.trained = True
    st.session_state.results = dict(
        w_final=w_final, b_final=b_final,
        cost_init=cost_init, cost_final=cost_final,
        iters_s=iters_s, cost_s=cost_s,
        diverged=diverged, last_iter=last_iter,
        sample_every=sample_every
    )

# Resultados + 2) costo + 3) después
if st.session_state.trained:
    r = st.session_state.results

    st.subheader("Resultados")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("w final", f"{r['w_final']:.4f}")
    c2.metric("b final", f"{r['b_final']:.4f}")
    c3.metric("Costo inicial (MSE)", f"{r['cost_init']:.4f}")
    c4.metric("Costo final (MSE)", f"{r['cost_final']:.4f}")

    if r["diverged"]:
        st.error("El entrenamiento divergió (inf/NaN). Reduce α (ej. 0.0005 o 0.0001) y vuelve a entrenar.")

    st.markdown(f"**Interpretación rápida:** por cada **1 mil pesos** extra de ingreso, el gasto esperado cambia aprox. **{r['w_final']:.3f} miles de pesos**.")

    st.table([{
        "Iteraciones solicitadas": int(st.session_state.params["epochs"]),
        "Última iteración ejecutada": int(r["last_iter"]),
        "Muestreo de costo (cada k)": int(r["sample_every"]),
        "w_final": float(r["w_final"]),
        "b_final": float(r["b_final"]),
        "MSE_final": float(r["cost_final"]),
    }])

    st.subheader("2) Evolución del costo (MSE)")
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=r["iters_s"], y=r["cost_s"], mode="lines", name="MSE (muestreado)"))
    fig2.update_layout(template="plotly_white",
                       xaxis_title="Iteración",
                       yaxis_title="Costo (MSE)",
                       height=340,
                       margin=dict(l=30, r=30, t=30, b=40),
                       legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
    st.plotly_chart(fig2, use_container_width=True)

    st.subheader("3) Después de entrenar: datos + modelo entrenado")
    fig3 = go.Figure()
    fig3.add_trace(go.Scatter(x=X, y=y, mode="markers", name="Datos (simulados)"))
    fig3.add_trace(go.Scatter(x=X, y=r["w_final"]*X + r["b_final"], mode="lines", name="Modelo entrenado"))
    fig3.update_layout(template="plotly_white",
                       xaxis_title="Ingreso mensual (miles de pesos)",
                       yaxis_title="Gasto mensual en tarjeta (miles de pesos)",
                       height=420,
                       margin=dict(l=30, r=30, t=30, b=40),
                       legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
    st.plotly_chart(fig3, use_container_width=True)

st.caption("Tip: si el costo sube o aparece NaN, reduce α (learning rate).")
