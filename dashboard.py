"""Sales Forecasting Dashboard — Run: streamlit run dashboard.py"""
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import requests
import streamlit as st

API  = "http://127.0.0.1:8000"
BASE = Path(__file__).parent

st.set_page_config(page_title="Sales Forecast Dashboard", page_icon="📈", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
html,body,[class*="css"]{font-family:'Inter',sans-serif;}
.kpi{background:linear-gradient(135deg,#1e2130,#252836);border:1px solid #2d3148;border-radius:12px;padding:16px 20px;margin:4px 0;}
.kpi-val{font-size:26px;font-weight:700;color:#60a5fa;}
.kpi-lbl{font-size:12px;color:#9ca3af;margin-top:4px;}
.sec{font-size:18px;font-weight:700;color:#f1f5f9;margin:14px 0 6px 0;}
[data-testid="stSidebar"]{background:#1a1d2e;}
</style>""", unsafe_allow_html=True)

# ─────────────────────── helpers ──────────────────────────────────────────────
@st.cache_data(ttl=60)
def api_get(path):
    try:
        r = requests.get(f"{API}{path}", timeout=120)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        return {"error": str(e)}

@st.cache_data(ttl=300)
def load_state_data():
    from src.data_loader import DataLoader
    from src.preprocessing import Preprocessor
    return Preprocessor().process(DataLoader().load())

@st.cache_data(ttl=300)
def load_metrics():
    p = BASE / "models" / "metrics" / "summary.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame()

@st.cache_data(ttl=300)
def load_registry():
    p = BASE / "models" / "best_model_registry.json"
    return json.load(open(p)) if p.exists() else {}

STATE_COORDS = {
    "Maharashtra":(19.076,72.877),"Karnataka":(12.971,77.594),
    "Tamil Nadu":(13.082,80.270),"Delhi":(28.613,77.209),
    "Gujarat":(23.022,72.571),"Rajasthan":(26.912,75.787),
    "Uttar Pradesh":(26.847,80.947),"West Bengal":(22.572,88.363),
    "Telangana":(17.385,78.486),"Kerala":(8.524,76.936),
}

DARK = dict(template="plotly_dark", plot_bgcolor="#1e2130",
            paper_bgcolor="#1e2130", margin=dict(l=10,r=10,t=10,b=10))

# ─────────────────────── sidebar ──────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📈 Forecast Dashboard")
    st.markdown("---")
    health = api_get("/")
    if "error" in health:
        st.error(f"API offline.\n\nRun: `python main.py serve`")
        st.stop()
    states     = sorted(health.get("available_states", []))
    registry   = load_registry()
    sel_state  = st.selectbox("🗺️ Select State", states)
    best_model = registry.get(sel_state, "ARIMA")
    st.markdown("---")
    st.markdown(f"**Best Model:** `{best_model}`")
    if st.button("🔄 Clear Cache"):
        st.cache_data.clear(); st.rerun()

# ─────────────────────── data ─────────────────────────────────────────────────
try:
    state_data = load_state_data()
    series     = state_data[sel_state]
except Exception as e:
    st.error(f"Dataset load error: {e}"); st.stop()

metrics_df = load_metrics()

# ─────────────────────── header ───────────────────────────────────────────────
st.markdown(f"<h1 style='color:#f1f5f9;font-size:30px;margin-bottom:0'>📈 Sales Forecasting — {sel_state}</h1>", unsafe_allow_html=True)
st.markdown(f"<p style='color:#9ca3af;margin-top:2px'>8-Week Ahead Forecast | Best Model: <b style='color:#60a5fa'>{best_model}</b></p>", unsafe_allow_html=True)
st.markdown("---")

# ─────────────────────── KPIs ─────────────────────────────────────────────────
c1,c2,c3,c4 = st.columns(4)
recent = series.iloc[-8:]; prev = series.iloc[-16:-8]
growth = ((recent.mean()-prev.mean())/prev.mean()*100) if len(prev)>0 else 0
with c1:
    st.markdown(f'<div class="kpi"><div class="kpi-val">{series.iloc[-1]:,.0f}</div><div class="kpi-lbl">Last Week Sales</div></div>',unsafe_allow_html=True)
with c2:
    st.markdown(f'<div class="kpi"><div class="kpi-val">{recent.mean():,.0f}</div><div class="kpi-lbl">8-Week Avg</div></div>',unsafe_allow_html=True)
with c3:
    col="#10b981" if growth>=0 else "#ef4444"; arr="▲" if growth>=0 else "▼"
    st.markdown(f'<div class="kpi"><div class="kpi-val" style="color:{col}">{arr} {abs(growth):.1f}%</div><div class="kpi-lbl">8-Week Growth</div></div>',unsafe_allow_html=True)
with c4:
    rmse_val = "N/A"
    if not metrics_df.empty:
        r = metrics_df[(metrics_df["state"]==sel_state)&(metrics_df["model"]==best_model)]
        if not r.empty: rmse_val = f"{r['RMSE'].values[0]:,.0f}"
    st.markdown(f'<div class="kpi"><div class="kpi-val">{rmse_val}</div><div class="kpi-lbl">Best RMSE</div></div>',unsafe_allow_html=True)

st.markdown("")

# ─────────────────────── forecast chart ───────────────────────────────────────
st.markdown('<div class="sec">📊 8-Week Forecast Chart</div>', unsafe_allow_html=True)

resp = api_get(f"/forecast/{sel_state}")

if "error" in resp:
    st.error(f"API error: {resp['error']}")
else:
    fc_items = resp.get("forecast", [])
    model_used = resp.get("model_used", best_model)

    # Build plain Python lists — no numpy, no pandas, no type issues
    fc_x = [str(item["date"]) for item in fc_items]
    fc_y = [float(item["forecast"]) for item in fc_items]

    hist = series.iloc[-60:]
    hx   = [str(d.date()) for d in hist.index]
    hy   = [float(v) for v in hist.values]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hx, y=hy, name="Historical Sales",
                             line=dict(color="#60a5fa", width=2), mode="lines"))
    fig.add_trace(go.Scatter(x=fc_x, y=fc_y, name=f"{model_used} Forecast",
                             line=dict(color="#f97316", width=2.5, dash="dot"),
                             mode="lines+markers", marker=dict(size=8)))
    # Note: add_vline with string dates causes Plotly int+str error — using shape instead
    if hx:
        fig.add_shape(type="line", x0=hx[-1], x1=hx[-1], y0=0, y1=1,
                      xref="x", yref="paper",
                      line=dict(color="#6b7280", width=1, dash="dash"))
    fig.update_layout(**DARK, height=420,
                      legend=dict(orientation="h", yanchor="bottom", y=1.02),
                      xaxis=dict(gridcolor="#2d3148"),
                      yaxis=dict(gridcolor="#2d3148", title="Weekly Sales"))
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("📋 Forecast Table"):
        st.dataframe(pd.DataFrame({
            "Date":     fc_x,
            "Forecast": [f"{v:,.2f}" for v in fc_y],
        }), use_container_width=True, hide_index=True)

# ─────────────────────── map + leaderboard ────────────────────────────────────
col_m, col_l = st.columns([1.2, 1])

with col_m:
    st.markdown('<div class="sec">🗺️ State-wise Forecast Growth</div>', unsafe_allow_html=True)
    try:
        rows=[]
        for s,ser in state_data.items():
            r8=ser.iloc[-8:].mean(); p8=ser.iloc[-16:-8].mean()
            g=((r8-p8)/p8*100) if p8>0 else 0
            lat,lon=STATE_COORDS.get(s,(20,78))
            rows.append({"State":s,"Growth%":round(float(g),2),"lat":lat,"lon":lon,"AvgSales":round(float(r8),0)})
        mdf=pd.DataFrame(rows)
        fm=px.scatter_geo(mdf,lat="lat",lon="lon",color="Growth%",size="AvgSales",
                          hover_name="State",color_continuous_scale="RdYlGn",size_max=42,
                          scope="asia",center={"lat":20.5,"lon":78.9})
        fm.update_geos(bgcolor="#1e2130",landcolor="#252836",countrycolor="#374151",
                       showland=True,lataxis_range=[6,38],lonaxis_range=[66,98])
        fm.update_layout(**DARK, height=360)
        st.plotly_chart(fm, use_container_width=True)
    except Exception as e:
        st.warning(f"Map error: {e}")

with col_l:
    st.markdown('<div class="sec">🏆 Model Leaderboard</div>', unsafe_allow_html=True)
    if not metrics_df.empty:
        sm=metrics_df[metrics_df["state"]==sel_state].dropna(subset=["RMSE"]).sort_values("RMSE").reset_index(drop=True)
        for i,row in sm.iterrows():
            border="2px solid #10b981" if i==0 else "1px solid #2d3148"
            label=f"#{i+1} {row['model']}" + (" ✅ BEST" if i==0 else "")
            rs=f"{row['RMSE']:,.0f}" if pd.notna(row['RMSE']) else "N/A"
            ms=f"{row['MAE']:,.0f}"  if pd.notna(row['MAE'])  else "N/A"
            ps=f"{row['MAPE']:.1f}%" if pd.notna(row['MAPE']) else "N/A"
            st.markdown(
                f"<div style='background:#1e2130;border:{border};border-radius:10px;padding:10px 14px;margin:4px 0'>"
                f"<b style='color:#f1f5f9'>{label}</b><br>"
                f"<span style='color:#9ca3af;font-size:12px'>"
                f"RMSE:<b style='color:#60a5fa'> {rs}</b> | MAE:<b style='color:#60a5fa'> {ms}</b> | MAPE:<b style='color:#60a5fa'> {ps}</b>"
                f"</span></div>", unsafe_allow_html=True)
    else:
        st.info("Run `python main.py evaluate` first.")

# ─────────────────────── model comparison ─────────────────────────────────────
if not metrics_df.empty:
    st.markdown('<div class="sec">📉 Model Comparison</div>', unsafe_allow_html=True)
    sm=metrics_df[metrics_df["state"]==sel_state].dropna(subset=["RMSE"])
    if not sm.empty:
        fc2=go.Figure()
        for metric,color in [("MAE","#60a5fa"),("RMSE","#f97316"),("MAPE","#10b981")]:
            if metric in sm.columns:
                fc2.add_trace(go.Bar(name=metric, x=list(sm["model"]), y=list(sm[metric]),
                                     marker_color=color,
                                     text=[round(float(v),1) for v in sm[metric]],
                                     textposition="outside"))
        fc2.update_layout(**DARK, barmode="group", height=300,
                          yaxis=dict(gridcolor="#2d3148"),
                          legend=dict(orientation="h",yanchor="bottom",y=1.02))
        st.plotly_chart(fc2, use_container_width=True)

# ─────────────────────── anomaly detection ────────────────────────────────────
st.markdown('<div class="sec">⚠️ Anomaly Detection</div>', unsafe_allow_html=True)
try:
    from src.anomaly_detection import AnomalyDetector
    anom_df = AnomalyDetector().detect(sel_state, series)
    flagged = anom_df[anom_df["is_anomaly"]]

    ca, cb = st.columns([2,1])
    with ca:
        ax=[str(d.date()) for d in anom_df.index]
        ay=[float(v) for v in anom_df["sales"]]
        am=[float(v) for v in anom_df["rolling_mean"].fillna(anom_df["sales"])]
        fa=go.Figure()
        fa.add_trace(go.Scatter(x=ax,y=ay,name="Sales",line=dict(color="#60a5fa",width=1.5)))
        fa.add_trace(go.Scatter(x=ax,y=am,name="8w Mean",line=dict(color="#f97316",width=1,dash="dash")))
        if not flagged.empty:
            fa.add_trace(go.Scatter(
                x=[str(d.date()) for d in flagged.index],
                y=[float(v) for v in flagged["sales"]],
                name="Anomaly",mode="markers",marker=dict(color="#ef4444",size=10,symbol="x")))
        fa.update_layout(**DARK,height=270,yaxis=dict(gridcolor="#2d3148"))
        st.plotly_chart(fa,use_container_width=True)
    with cb:
        st.markdown(f"**{len(flagged)} anomalous weeks** found")
        if not flagged.empty:
            st.dataframe(pd.DataFrame({
                "Date":   [str(d.date()) for d in flagged.index],
                "Sales":  [f"{float(v):,.0f}" for v in flagged["sales"]],
                "Z-Score":[f"{float(v):.2f}" for v in flagged["z_score"]],
            }), use_container_width=True, hide_index=True)
except Exception as e:
    st.warning(f"Anomaly error: {e}")

# ─────────────────────── SHAP ─────────────────────────────────────────────────
st.markdown('<div class="sec">🔍 SHAP Feature Importance (XGBoost)</div>', unsafe_allow_html=True)
try:
    from src.explainability import ForecastExplainer
    shap_items = ForecastExplainer().explain(sel_state, series, top_n=12)
    if shap_items:
        sdf=pd.DataFrame(shap_items).assign(abs=lambda d: d["shap_value"].abs()).sort_values("abs",ascending=True)
        colors=["#10b981" if d=="increases_sales" else "#ef4444" for d in sdf["direction"]]
        fs=go.Figure(go.Bar(x=[float(v) for v in sdf["shap_value"]],
                            y=list(sdf["feature"]),orientation="h",marker_color=colors))
        fs.add_vline(x=0,line_color="#6b7280",line_width=1)
        fs.update_layout(**DARK,height=360,
                         xaxis=dict(title="SHAP Value",gridcolor="#2d3148"),
                         yaxis=dict(gridcolor="#2d3148"))
        st.plotly_chart(fs,use_container_width=True)
        st.caption("🟢 Green = increases forecast  |  🔴 Red = decreases forecast")
except Exception as e:
    st.info(f"SHAP unavailable: {e}")

st.markdown("---")
st.markdown("<p style='text-align:center;color:#6b7280;font-size:12px'>Time Series Forecasting | ARIMA · XGBoost · LSTM · Ensemble</p>",unsafe_allow_html=True)
