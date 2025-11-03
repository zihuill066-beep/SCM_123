import streamlit as st
from pathlib import Path
import pandas as pd, numpy as np, altair as alt
from statsmodels.tsa.holtwinters import ExponentialSmoothing, SimpleExpSmoothing
from scipy.stats import norm

st.set_page_config(page_title="SCM供应链系统", page_icon="📦", layout="wide")
alt.renderers.set_embed_options(renderer='svg')

BASE_DIR = Path().resolve()
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
DATA_PATH = DATA_DIR / "demand_data.csv"

with st.sidebar:
    st.header("数据与参数")
    use_demo = st.toggle("使用示例数据（104周）", value=True)
    up = st.file_uploader("或上传CSV(列包括:date,demand)", type=["csv"])
    K = st.number_input("固定订货成本K", value=500.0, step=10.0)
    h = st.number_input("单位持有成本h(每期)", value=2.0, step=0.1)
    L = st.number_input("提前期L(期)", min_value=0, value=2, step=1)
    service_level = st.slider("目标服务水平", 0.50, 0.999, value=0.95)
    periods_per_year = st.number_input("一年包含的期数(如52)", min_value=1, value=52, step=1)

if use_demo:
    rng = pd.date_range("2023-01-01", periods=104, freq="W")
    season = 20 + 5 * np.sin(2 * np.pi * (np.arange(104) / 52))
    y = 50 + season + np.random.normal(0, 2, size=104)
    df = pd.DataFrame({"date": rng, "demand": y})
else:
    if up is not None:
        df = pd.read_csv(up)
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date")
    elif DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH)
        df["date"] = pd.to_datetime(df["date"])
    else:
        st.warning("请上传CSV或使用示例数据")
        st.stop()

df.to_csv(DATA_PATH, index=False)

st.title("📦 SCM 供应链系统")
st.caption("核心功能：需求预测（Naive / MA / SES / Holt-Winters）与库存优化（EOQ / ROP）。")

tab1, tab2 = st.tabs(["📈 需求预测（核心）", "📦 库存优化（核心）"])

with tab1:
    st.subheader("📊 需求预测")
    horizon = st.number_input("预测步数（期）", min_value=1, value=12, step=1)
    valid_size = st.number_input("留出评估集大小（期）", min_value=0, value=min(12, len(df)//5), step=1)
    method = st.selectbox("方法", ["Naive", "MA(移动平均)", "SES", "Holt-Winters"], index=0)

    y = df["demand"].astype(float).reset_index(drop=True)
    y_train = y.iloc[:-valid_size] if valid_size > 0 else y.copy()
    y_valid = y.iloc[-valid_size:] if valid_size > 0 else pd.Series(dtype=float)

    if method == "Naive":
        fcst = np.repeat(y_train.iloc[-1], horizon)
    elif method == "MA(移动平均)":
        window = st.number_input("MA窗口", min_value=2, value=4, step=1)
        ma_val = y_train.rolling(window).mean().iloc[-1]
        fcst = np.repeat(ma_val, horizon)
    elif method == "SES":
        model = SimpleExpSmoothing(y_train, initialization_method="heuristic").fit(optimized=True)
        fcst = model.forecast(horizon).values
    elif method == "Holt-Winters":
        sp = st.number_input("季节周期", min_value=2, value=12, step=1)
        model = ExponentialSmoothing(y_train, trend="add", seasonal="add", seasonal_periods=sp).fit(optimized=True)
        fcst = model.forecast(horizon).values

    if valid_size > 0 and valid_size <= horizon:
        y_true = y_valid.values
        y_pred = fcst[:valid_size]
        mae = np.mean(np.abs(y_true - y_pred))
        mape = np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), 1e-8))) * 100
        st.write({"MAE": float(mae), "MAPE(%)": float(mape)})

    idx_train = np.arange(len(y_train))
    idx_valid = np.arange(len(y_train), len(y_train) + len(y_valid))
    idx_fcst = np.arange(len(y_train), len(y_train) + len(fcst))
    df_plot = pd.DataFrame({
        "idx": list(idx_train) + list(idx_valid) + list(idx_fcst),
        "value": list(y_train.values) + list(y_valid.values) + list(fcst),
        "type": (["Train"]*len(idx_train)) + (["Test"]*len(idx_valid)) + (["Forecast"]*len(idx_fcst))
    })
    chart = alt.Chart(df_plot).mark_line().encode(
        x=alt.X("idx:Q", title="period"),
        y=alt.Y("value:Q", title="demand"),
        color="type:N"
    ).properties(title="需求预测结果（SVG）").interactive()
    st.altair_chart(chart, use_container_width=True)

with tab2:
    st.subheader("📦 库存优化（EOQ 与再订货点）")
    y = df["demand"].astype(float)
    mean_demand = y.mean()
    std_demand = y.std(ddof=0)
    annual_demand = mean_demand * periods_per_year
    EOQ = np.sqrt(2 * K * annual_demand / h) if h > 0 else np.nan
    z = float(norm.ppf(service_level))
    sigma_L = std_demand * np.sqrt(L)
    ROP = mean_demand * L + z * sigma_L

    col1, col2 = st.columns(2)
    with col1:
        st.metric("平均需求", f"{mean_demand:.2f}")
        st.metric("需求标准差", f"{std_demand:.2f}")
        st.metric("年化需求估计", f"{annual_demand:.1f}")
    with col2:
        st.metric("EOQ (经济订货量)", f"{EOQ:.2f}")
        st.metric(f"ROP (再订货点) @SL={service_level:.2f}", f"{ROP:.2f}")

    st.caption("公式：ROP = 平均需求×提前期 + z×σₗ，其中σₗ = σ×√L。EOQ 按 Wilson 模型计算。")

st.markdown("---")
st.caption("✅ 本系统实现：需求预测 + EOQ/ROP 库存优化，符合SCM课程作业要求。")
