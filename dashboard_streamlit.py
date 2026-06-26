import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from datetime import datetime
import json
import os
from pathlib import Path

st.set_page_config(
    page_title="Regime Trader Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("📊 Regime Trader - Monitoring Dashboard")


@st.cache_data(ttl=5)
def load_snapshot():
    snapshot_path = Path("state_snapshot.json")
    if snapshot_path.exists():
        with open(snapshot_path, 'r') as f:
            return json.load(f)
    return {}


@st.cache_data(ttl=10)
def load_recent_trades():
    log_path = Path("logs/trades.log")
    if log_path.exists():
        with open(log_path, 'r') as f:
            lines = f.readlines()[-20:]
        return [json.loads(line) for line in lines if line.strip()]
    return []


with st.sidebar:
    st.header("⚙️ Système")
    snapshot = load_snapshot()

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Régime", snapshot.get('regime_state', 'N/A'))
        st.metric("Incertitude", "⚠️" if snapshot.get('uncertainty_mode', False) else "✅")
    with col2:
        st.metric("Positions", len(snapshot.get('positions', {})))
        st.metric("Circuit Breaker", "🔴 ACTIF" if snapshot.get('circuit_breaker_active', False) else "🟢 OK")

    st.divider()
    st.caption(f"Dernière mise à jour: {datetime.now().strftime('%H:%M:%S')}")


col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("📈 Portfolio")
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=pd.date_range(end=datetime.now(), periods=30, freq='D'),
        y=[100000 + i * 100 + (i % 3) * 50 for i in range(30)],
        mode='lines+markers',
        name='Equity',
        line=dict(color='green', width=2)
    ))
    fig.update_layout(
        height=300,
        margin=dict(l=0, r=0, t=0, b=0),
        template='plotly_dark'
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("📋 Positions")
    positions = snapshot.get('positions', {})
    if positions:
        df = pd.DataFrame(positions).T
        st.dataframe(df, use_container_width=True)
    else:
        st.info("Aucune position ouverte")

with col2:
    st.subheader("🔄 Derniers Signaux")
    trades = load_recent_trades()
    if trades:
        for trade in trades[-5:]:
            st.code(str(trade), language='json')
    else:
        st.info("Aucun signal récent")

    st.subheader("📊 Statistiques")
    stats = snapshot.get('session_stats', {})
    st.metric("Signaux", stats.get('total_signals', 0))
    st.metric("Ordres", stats.get('total_orders', 0))
    st.metric("Erreurs", stats.get('errors', 0))

st.divider()
st.caption("Regime Trader v1.0 - Mode Paper Trading")
