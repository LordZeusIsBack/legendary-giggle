# PROMPT: Create the real-time Streamlit dashboard (app.py) for the Retail Store Intelligence platform. It must display key store metrics, plot the conversion funnel, render zone heatmaps, display active anomaly warnings with suggested actions, and auto-refresh dynamically to showcase real-time event updates.
# CHANGES MADE: Developed full Streamlit UI connecting directly to FastAPI. Configured auto-polling via st.empty loops. Added Plotly visual charts for the 4-stage funnel and zone popularity/dwell. Structured anomaly alert blocks with dynamic color-coding based on severity.

import os
import time
import requests
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(
    page_title="Apex Retail Store Intelligence",
    page_icon="📊",
    layout="wide"
)

# API endpoint configuration
API_URL = os.getenv("API_URL", "http://localhost:8000")

st.title("📹 Apex Retail - Store Intelligence Platform")
st.markdown("Real-time computer vision-driven physical store operations & analytics dashboard.")

# Sidebar for controls
st.sidebar.header("Navigation & Settings")
store_id = st.sidebar.selectbox(
    "Select Store",
    ["STORE_BLR_002", "STORE_DEL_001"],
    index=0
)

refresh_rate = st.sidebar.slider(
    "Auto-refresh interval (seconds)",
    min_value=2,
    max_value=15,
    value=3
)

# Initialize placeholder containers
metrics_placeholder = st.empty()
anomaly_placeholder = st.empty()
col1, col2 = st.columns(2)
funnel_placeholder = col1.empty()
heatmap_placeholder = col2.empty()
health_placeholder = st.sidebar.empty()

def fetch_data(endpoint: str) -> Optional[Dict[str, Any]]:
    try:
        response = requests.get(f"{API_URL}{endpoint}", timeout=2)
        if response.status_code == 200:
            return response.json()
        return None
    except Exception:
        return None

# Infinite refresh loop to simulate real-time updates
while True:
    # 1. Fetch metrics
    metrics = fetch_data(f"/stores/{store_id}/metrics")
    funnel = fetch_data(f"/stores/{store_id}/funnel")
    heatmap = fetch_data(f"/stores/{store_id}/heatmap")
    anomalies = fetch_data(f"/stores/{store_id}/anomalies")
    health = fetch_data("/health")

    # 2. Render System Health in Sidebar
    with health_placeholder.container():
        st.sidebar.markdown("---")
        st.sidebar.subheader("System Diagnostics")
        if health:
            status = health.get("status", "UNKNOWN")
            db = health.get("database", "DOWN")
            if status == "OK":
                st.sidebar.success(f"API: Online | DB: {db}")
            elif status == "WARN":
                st.sidebar.warning("API: Warning | Lagging Feed")
            else:
                st.sidebar.error("API: Offline")

            # Store feeds info
            feeds = health.get("store_feeds", {})
            if feeds:
                st.sidebar.markdown("**Active Feeds:**")
                for s_id, f_data in feeds.items():
                    lag = f_data.get("lag_seconds")
                    status_lbl = f_data.get("status", "OK")
                    if status_lbl == "STALE_FEED":
                        st.sidebar.error(f"{s_id}: Lag {lag}s (STALE)")
                    else:
                        st.sidebar.success(f"{s_id}: Lag {lag}s")
        else:
            st.sidebar.error("API & Database: Offline")

    # 3. Render Top Metrics Row
    with metrics_placeholder.container():
        if metrics:
            m_col1, m_col2, m_col3, m_col4 = st.columns(4)

            # Format conversion rate as percentage
            conv_rate_pct = f"{round(metrics.get('conversion_rate', 0.0) * 100, 2)}%"
            abandon_rate_pct = f"{round(metrics.get('abandonment_rate', 0.0) * 100, 2)}%"

            m_col1.metric(
                label="👥 Unique Visitors (Today)",
                value=metrics.get("unique_visitors", 0)
            )
            m_col2.metric(
                label="📈 Store Conversion Rate",
                value=conv_rate_pct,
                help="Visitors completing checkout vs total visitors"
            )
            m_col3.metric(
                label="🚶 Billing Queue Depth",
                value=metrics.get("queue_depth", 0),
                delta=f"Active" if metrics.get("queue_depth", 0) > 0 else "Empty"
            )
            m_col4.metric(
                label="🚪 Queue Abandonment Rate",
                value=abandon_rate_pct,
                help="Visitors who left queue without shopping"
            )
        else:
            st.warning(f"Could not connect to API at {API_URL}. Check if the FastAPI service is running.")

    # 4. Render Active Anomalies Section
    with anomaly_placeholder.container():
        if anomalies:
            st.subheader("⚠️ Active Operational Anomalies")
            for a in anomalies:
                severity = a.get("severity", "INFO")
                a_type = a.get("anomaly_type", "ANOMALY")
                msg = a.get("message", "")
                action = a.get("suggested_action", "")

                if severity == "CRITICAL":
                    st.error(f"**CRITICAL [{a_type}]**: {msg}\n\n👉 **Suggested Action**: `{action}`")
                elif severity == "WARN":
                    st.warning(f"**WARNING [{a_type}]**: {msg}\n\n👉 **Suggested Action**: `{action}`")
                else:
                    st.info(f"**INFO [{a_type}]**: {msg}\n\n👉 **Suggested Action**: `{action}`")
        else:
            st.subheader("✅ Active Operational Anomalies")
            st.success("No operational anomalies detected. All stores running optimally.")

    # 5. Render Funnel Chart
    with funnel_placeholder.container():
        st.subheader("🛒 Conversion Funnel")
        if funnel and funnel.get("funnel_stages"):
            stages_data = funnel["funnel_stages"]
            df_funnel = pd.DataFrame(stages_data)

            # Generate Funnel Chart using Plotly
            fig = go.Figure(go.Funnel(
                y=df_funnel["stage_name"],
                x=df_funnel["count"],
                textinfo="value+percent initial",
                marker={"color": ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]}
            ))
            fig.update_layout(
                margin=dict(l=10, r=10, t=10, b=10),
                height=320,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)"
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Waiting for funnel stage events...")

    # 6. Render Heatmap Data
    with heatmap_placeholder.container():
        st.subheader("🗺️ Store Zone Heatmap & Dwell Analysis")
        if heatmap and heatmap.get("heatmap"):
            h_data = heatmap["heatmap"]
            confidence = heatmap.get("data_confidence", True)
            session_count = heatmap.get("session_count", 0)

            if not confidence:
                st.caption(f"⚠️ Low confidence heatmap data: only {session_count}/20 sessions tracked in window.")

            # Formulate dataframe for plotting
            zones = list(h_data.keys())
            popularity = [h_data[z]["popularity_score"] for z in zones]
            dwell = [round(h_data[z]["avg_dwell_ms"] / 1000, 1) for z in zones]

            df_heat = pd.DataFrame({
                "Zone": zones,
                "Popularity Score (0-100)": popularity,
                "Avg Dwell (Seconds)": dwell
            })

            # Create bar chart
            fig_heat = px.bar(
                df_heat,
                x="Zone",
                y="Popularity Score (0-100)",
                text="Avg Dwell (Seconds)",
                color="Popularity Score (0-100)",
                color_continuous_scale="Viridis",
                labels={"Popularity Score (0-100)": "Popularity", "text": "Dwell (s)"}
            )
            fig_heat.update_layout(
                margin=dict(l=10, r=10, t=10, b=10),
                height=320,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)"
            )
            fig_heat.update_traces(texttemplate='%{text}s', textposition='outside')
            st.plotly_chart(fig_heat, use_container_width=True)
        else:
            st.info("Waiting for zone dwell activity events...")

    # Sleep and re-poll
    time.sleep(refresh_rate)
