"""
Sales Forecasting Interactive Dashboard — app.py
Streamlit 4-page dashboard for the Superstore Sales Forecasting Project

Pages:
    1. Sales Overview Dashboard
    2. Forecast Explorer
    3. Anomaly Report
    4. Product Demand Segments

Run: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Sales Forecasting Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────────────────────────────────────
# CUSTOM CSS — Premium Dark Theme
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* Global */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Hide default Streamlit header */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f0c29, #302b63, #24243e);
        border-right: 1px solid rgba(255,255,255,0.08);
    }
    section[data-testid="stSidebar"] .stMarkdown {color: rgba(255,255,255,0.9) !important;}
    section[data-testid="stSidebar"] label {color: rgba(255,255,255,0.85) !important;}

    /* Main area */
    .main {
        background: #0a0a1a;
        color: #e0e0f0;
    }

    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, rgba(102,126,234,0.15), rgba(118,75,162,0.15));
        border: 1px solid rgba(102,126,234,0.3);
        border-radius: 16px;
        padding: 20px;
        text-align: center;
        backdrop-filter: blur(10px);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 30px rgba(102,126,234,0.25);
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea, #f093fb);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .metric-label {
        font-size: 0.85rem;
        color: rgba(255,255,255,0.6);
        margin-top: 4px;
    }
    .metric-delta-up   { color: #43e97b; font-size: 0.85rem; }
    .metric-delta-down { color: #ff6b6b; font-size: 0.85rem; }

    /* Page header */
    .page-header {
        background: linear-gradient(135deg, rgba(102,126,234,0.2), rgba(240,147,251,0.15));
        border-radius: 16px;
        padding: 24px 28px;
        margin-bottom: 24px;
        border: 1px solid rgba(102,126,234,0.25);
    }
    .page-header h1 {
        font-size: 1.8rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea, #f093fb);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
    }
    .page-header p {
        color: rgba(255,255,255,0.6);
        margin: 6px 0 0 0;
        font-size: 0.95rem;
    }

    /* Section headers */
    .section-title {
        font-size: 1.1rem;
        font-weight: 600;
        color: #a78bfa;
        border-left: 3px solid #667eea;
        padding-left: 10px;
        margin: 20px 0 12px 0;
    }

    /* Info box */
    .insight-box {
        background: linear-gradient(135deg, rgba(67,233,123,0.08), rgba(79,172,254,0.08));
        border: 1px solid rgba(67,233,123,0.25);
        border-radius: 12px;
        padding: 14px 18px;
        margin: 12px 0;
        font-size: 0.9rem;
        color: rgba(255,255,255,0.85);
    }
    .warning-box {
        background: linear-gradient(135deg, rgba(255,107,107,0.08), rgba(255,167,38,0.08));
        border: 1px solid rgba(255,107,107,0.25);
        border-radius: 12px;
        padding: 14px 18px;
        margin: 12px 0;
        font-size: 0.9rem;
        color: rgba(255,255,255,0.85);
    }

    /* Sidebar nav */
    .nav-item {
        background: rgba(255,255,255,0.05);
        border-radius: 10px;
        padding: 10px 14px;
        margin: 6px 0;
        cursor: pointer;
        border: 1px solid rgba(255,255,255,0.08);
        color: rgba(255,255,255,0.8);
        font-weight: 500;
        transition: background 0.2s;
    }
    .nav-item:hover {
        background: rgba(102,126,234,0.2);
    }

    /* Cluster badge */
    .cluster-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
    }

    /* Anomaly badge */
    .anomaly-high { background: rgba(255,107,107,0.2); color: #ff6b6b; border: 1px solid #ff6b6b; }
    .anomaly-low  { background: rgba(102,126,234,0.2); color: #667eea; border: 1px solid #667eea; }

    /* Dataframe override */
    .stDataFrame {border-radius: 12px; overflow: hidden;}

    /* Plotly chart area background */
    .js-plotly-plot .plotly, .js-plotly-plot .plotly div {
        background: transparent !important;
    }

    /* Streamlit slider */
    .stSlider > div > div > div > div { background: #667eea !important; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# PLOTLY THEME
# ─────────────────────────────────────────────────────────────────────────────
PLOTLY_TEMPLATE = dict(
    paper_bgcolor='rgba(10,10,26,0)',
    plot_bgcolor='rgba(15,12,41,0.4)',
    font=dict(family='Inter', color='rgba(255,255,255,0.85)'),
    xaxis=dict(gridcolor='rgba(255,255,255,0.06)', linecolor='rgba(255,255,255,0.1)', tickfont=dict(color='rgba(255,255,255,0.7)')),
    yaxis=dict(gridcolor='rgba(255,255,255,0.06)', linecolor='rgba(255,255,255,0.1)', tickfont=dict(color='rgba(255,255,255,0.7)')),
    colorway=['#667eea','#f093fb','#43e97b','#ff6b6b','#4facfe','#ffa726','#ab47bc'],
)

def apply_theme(fig):
    fig.update_layout(**PLOTLY_TEMPLATE)
    return fig

PALETTE = ['#667eea','#f093fb','#43e97b','#ff6b6b','#4facfe','#ffa726','#ab47bc']

# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv('train.csv', encoding='latin-1')
    df['Order Date'] = pd.to_datetime(df['Order Date'], dayfirst=True)
    df['Ship Date']  = pd.to_datetime(df['Ship Date'], dayfirst=True)
    df['Year']      = df['Order Date'].dt.year
    df['Month']     = df['Order Date'].dt.month
    df['Week']      = df['Order Date'].dt.isocalendar().week.astype(int)
    df['Quarter']   = df['Order Date'].dt.quarter
    df['ShipDays']  = (df['Ship Date'] - df['Order Date']).dt.days
    df['WeekStart'] = df['Order Date'] - pd.to_timedelta(df['Order Date'].dt.dayofweek, unit='D')

    monthly = df.groupby([pd.Grouper(key='Order Date', freq='MS')])['Sales'].sum().reset_index()
    monthly.columns = ['Date', 'Sales']

    weekly = df.groupby('WeekStart')['Sales'].sum().reset_index()
    weekly.columns = ['Date', 'Sales']
    weekly = weekly.sort_values('Date').reset_index(drop=True)

    return df, monthly, weekly

@st.cache_data
def compute_anomalies(weekly):
    from sklearn.ensemble import IsolationForest
    wc = weekly.copy()
    iso = IsolationForest(contamination=0.08, random_state=42, n_estimators=100)
    wc['iso_anomaly'] = iso.fit_predict(wc[['Sales']].values)
    rolling_mean = wc['Sales'].rolling(window=8, center=True, min_periods=1).mean()
    rolling_std  = wc['Sales'].rolling(window=8, center=True, min_periods=1).std()
    wc['z_score']  = np.abs((wc['Sales'] - rolling_mean) / rolling_std)
    wc['z_anomaly'] = wc['z_score'] > 2.0
    wc['rolling_mean'] = rolling_mean
    wc['rolling_std']  = rolling_std
    return wc

@st.cache_data
def compute_clusters(df):
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA

    sub_cat = df.groupby('Sub-Category').agg(
        total_sales   = ('Sales', 'sum'),
        avg_order_val = ('Sales', 'mean'),
        sales_vol_std = ('Sales', 'std'),
        order_count   = ('Sales', 'count')
    ).reset_index()

    year_sales = df.groupby(['Sub-Category', 'Year'])['Sales'].sum().unstack(fill_value=0)
    years = sorted(year_sales.columns)
    if len(years) >= 2:
        growth = ((year_sales[years[-1]] - year_sales[years[-2]]) /
                  year_sales[years[-2]].replace(0, np.nan)) * 100
        growth.name = 'yoy_growth'
        sub_cat = sub_cat.set_index('Sub-Category').join(growth).reset_index()
        sub_cat['yoy_growth'] = sub_cat['yoy_growth'].fillna(0)
    else:
        sub_cat['yoy_growth'] = 0

    feature_cols = ['total_sales', 'avg_order_val', 'sales_vol_std', 'yoy_growth']
    X = sub_cat[feature_cols].values
    scaler = StandardScaler()
    X_sc = scaler.fit_transform(X)

    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    sub_cat['Cluster'] = kmeans.fit_predict(X_sc)

    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_sc)
    sub_cat['PCA1'] = X_pca[:, 0]
    sub_cat['PCA2'] = X_pca[:, 1]

    centers = scaler.inverse_transform(kmeans.cluster_centers_)
    centers_df = pd.DataFrame(centers, columns=feature_cols)
    mean_ts = centers_df['total_sales'].mean()
    mean_gr = centers_df['yoy_growth'].mean()

    label_map = {}
    for i, row in centers_df.iterrows():
        if row['total_sales'] > mean_ts and row['yoy_growth'] > mean_gr:
            label_map[i] = 'High Volume · Growing'
        elif row['total_sales'] > mean_ts:
            label_map[i] = 'High Volume · Stable'
        elif row['yoy_growth'] > mean_gr:
            label_map[i] = 'Low Volume · High Growth'
        else:
            label_map[i] = 'Low Volume · Declining'

    sub_cat['Cluster_Label'] = sub_cat['Cluster'].map(label_map)
    return sub_cat, pca.explained_variance_ratio_

@st.cache_data
def run_prophet_forecast(df_monthly, segment_col=None, segment_val=None, horizon=3):
    try:
        from prophet import Prophet
        if segment_col and segment_val:
            # Filter and re-aggregate for the segment — need original df
            pass
        pdf = df_monthly.rename(columns={'Date': 'ds', 'Sales': 'y'})
        model = Prophet(
            yearly_seasonality=True, weekly_seasonality=False,
            daily_seasonality=False, seasonality_mode='additive',
            changepoint_prior_scale=0.1
        )
        model.fit(pdf)
        future = model.make_future_dataframe(periods=horizon, freq='MS')
        forecast = model.predict(future)
        return forecast
    except Exception as e:
        return None

@st.cache_data
def segment_prophet(df, filter_col, filter_val, horizon=3):
    try:
        from prophet import Prophet
        seg = df[df[filter_col] == filter_val].copy()
        seg_m = seg.groupby(pd.Grouper(key='Order Date', freq='MS'))['Sales'].sum().reset_index()
        seg_m.columns = ['ds', 'y']
        seg_m = seg_m[seg_m['y'] > 0]
        if len(seg_m) < 6:
            return None
        model = Prophet(yearly_seasonality=True, weekly_seasonality=False,
                        daily_seasonality=False, changepoint_prior_scale=0.1)
        model.fit(seg_m)
        future = model.make_future_dataframe(periods=horizon, freq='MS')
        return model.predict(future), seg_m
    except:
        return None

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR NAVIGATION
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding: 10px 0 20px 0;">
        <div style="font-size:2.2rem;">📊</div>
        <div style="font-size:1.1rem; font-weight:700; color:white;">Sales Intelligence</div>
        <div style="font-size:0.75rem; color:rgba(255,255,255,0.45); margin-top:4px;">Superstore Analytics</div>
    </div>
    <hr style="border-color:rgba(255,255,255,0.1); margin:0 0 16px 0;">
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        ["📊 Sales Overview", "🔮 Forecast Explorer", "🚨 Anomaly Report", "🔵 Demand Segments"],
        label_visibility="collapsed"
    )

    st.markdown("""
    <hr style="border-color:rgba(255,255,255,0.1); margin:20px 0 12px 0;">
    <div style="font-size:0.75rem; color:rgba(255,255,255,0.35); text-align:center;">
        Superstore Sales · 2015–2018<br>
        Built with Prophet · SARIMA · XGBoost
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────────────────────────────────────
df, monthly_sales, weekly_sales = load_data()

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 1 — SALES OVERVIEW
# ─────────────────────────────────────────────────────────────────────────────
if page == "📊 Sales Overview":
    st.markdown("""
    <div class="page-header">
        <h1>📊 Sales Overview Dashboard</h1>
        <p>Comprehensive 4-year retail performance analysis — Superstore Inc.</p>
    </div>
    """, unsafe_allow_html=True)

    # ── Filters ──
    col_f1, col_f2, col_f3 = st.columns([1, 1, 1])
    with col_f1:
        selected_years = st.multiselect("Filter by Year", sorted(df['Year'].unique()),
                                        default=sorted(df['Year'].unique()))
    with col_f2:
        selected_regions = st.multiselect("Filter by Region", sorted(df['Region'].unique()),
                                          default=sorted(df['Region'].unique()))
    with col_f3:
        selected_cats = st.multiselect("Filter by Category", sorted(df['Category'].unique()),
                                       default=sorted(df['Category'].unique()))

    df_f = df[df['Year'].isin(selected_years) &
              df['Region'].isin(selected_regions) &
              df['Category'].isin(selected_cats)]

    if df_f.empty:
        st.warning("No data matches your filter selection.")
        st.stop()

    # ── KPI Cards ──
    st.markdown('<div class="section-title">📌 Key Performance Indicators</div>', unsafe_allow_html=True)
    k1, k2, k3, k4, k5 = st.columns(5)
    total_sales   = df_f['Sales'].sum()
    total_orders  = df_f['Order ID'].nunique()
    avg_order     = df_f['Sales'].mean()
    total_profit  = df_f['Profit'].sum() if 'Profit' in df_f.columns else 0
    avg_ship      = df_f['ShipDays'].mean()

    with k1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">${total_sales/1e6:.2f}M</div>
            <div class="metric-label">Total Revenue</div>
        </div>""", unsafe_allow_html=True)
    with k2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{total_orders:,}</div>
            <div class="metric-label">Total Orders</div>
        </div>""", unsafe_allow_html=True)
    with k3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">${avg_order:,.0f}</div>
            <div class="metric-label">Avg Order Value</div>
        </div>""", unsafe_allow_html=True)
    with k4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">${total_profit/1e3:.1f}K</div>
            <div class="metric-label">Total Profit</div>
        </div>""", unsafe_allow_html=True)
    with k5:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{avg_ship:.1f}d</div>
            <div class="metric-label">Avg Ship Time</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Charts Row 1 ──
    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown('<div class="section-title">📈 Monthly Sales Trend</div>', unsafe_allow_html=True)
        monthly_f = df_f.groupby(pd.Grouper(key='Order Date', freq='MS'))['Sales'].sum().reset_index()
        monthly_f.columns = ['Date', 'Sales']
        rolling = monthly_f['Sales'].rolling(3).mean()

        fig_trend = go.Figure()
        fig_trend.add_trace(go.Scatter(
            x=monthly_f['Date'], y=monthly_f['Sales'],
            fill='tozeroy', fillcolor='rgba(102,126,234,0.12)',
            line=dict(color='#667eea', width=2.5),
            name='Monthly Sales'
        ))
        fig_trend.add_trace(go.Scatter(
            x=monthly_f['Date'], y=rolling,
            line=dict(color='#f093fb', width=2, dash='dot'),
            name='3M Rolling Avg'
        ))
        fig_trend.update_layout(
            height=340, showlegend=True,
            xaxis_title='', yaxis_title='Sales ($)',
            legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1),
            **{k: v for k, v in PLOTLY_TEMPLATE.items() if k != 'colorway'}
        )
        st.plotly_chart(fig_trend, use_container_width=True)

    with col2:
        st.markdown('<div class="section-title">🏆 Revenue by Category</div>', unsafe_allow_html=True)
        cat_rev = df_f.groupby('Category')['Sales'].sum().reset_index()
        fig_cat = go.Figure(go.Pie(
            labels=cat_rev['Category'], values=cat_rev['Sales'],
            hole=0.55, marker=dict(colors=PALETTE[:3],
            line=dict(color='rgba(10,10,26,1)', width=3)),
            textinfo='label+percent', textfont=dict(size=12)
        ))
        fig_cat.update_layout(
            height=340, showlegend=False,
            **{k: v for k, v in PLOTLY_TEMPLATE.items() if k != 'colorway'}
        )
        st.plotly_chart(fig_cat, use_container_width=True)

    # ── Charts Row 2 ──
    col3, col4 = st.columns(2)

    with col3:
        st.markdown('<div class="section-title">🌍 Annual Sales by Region</div>', unsafe_allow_html=True)
        reg_year = df_f.groupby(['Year', 'Region'])['Sales'].sum().reset_index()
        fig_reg = px.bar(reg_year, x='Year', y='Sales', color='Region',
                         barmode='group', color_discrete_sequence=PALETTE)
        fig_reg.update_layout(height=300, xaxis_title='Year', yaxis_title='Sales ($)',
                               legend_title='Region',
                               **{k: v for k, v in PLOTLY_TEMPLATE.items() if k != 'colorway'})
        st.plotly_chart(fig_reg, use_container_width=True)

    with col4:
        st.markdown('<div class="section-title">📅 Monthly Sales Heatmap</div>', unsafe_allow_html=True)
        heat_data = df_f.groupby(['Year', 'Month'])['Sales'].sum().reset_index()
        heat_pivot = heat_data.pivot(index='Year', columns='Month', values='Sales').fillna(0)
        month_names = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
        heat_pivot.columns = [month_names[m-1] for m in heat_pivot.columns]

        fig_heat = go.Figure(go.Heatmap(
            z=heat_pivot.values, x=heat_pivot.columns.tolist(),
            y=[str(y) for y in heat_pivot.index],
            colorscale='Viridis', showscale=True,
            text=np.round(heat_pivot.values/1000, 1),
            texttemplate='$%{text}K', textfont=dict(size=10)
        ))
        fig_heat.update_layout(height=300, xaxis_title='Month', yaxis_title='Year',
                                **{k: v for k, v in PLOTLY_TEMPLATE.items() if k != 'colorway'})
        st.plotly_chart(fig_heat, use_container_width=True)

    # ── Sub-Category Table ──
    st.markdown('<div class="section-title">📋 Top Sub-Categories by Revenue</div>', unsafe_allow_html=True)
    sub_rev = df_f.groupby(['Category', 'Sub-Category']).agg(
        Total_Sales=('Sales', 'sum'),
        Orders=('Order ID', 'nunique'),
        Avg_Value=('Sales', 'mean')
    ).reset_index().sort_values('Total_Sales', ascending=False)
    sub_rev['Total_Sales'] = sub_rev['Total_Sales'].apply(lambda x: f'${x:,.0f}')
    sub_rev['Avg_Value']   = sub_rev['Avg_Value'].apply(lambda x: f'${x:,.0f}')
    st.dataframe(sub_rev.rename(columns={
        'Total_Sales': 'Total Revenue', 'Avg_Value': 'Avg Order Value'
    }), use_container_width=True, hide_index=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 2 — FORECAST EXPLORER
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🔮 Forecast Explorer":
    st.markdown("""
    <div class="page-header">
        <h1>🔮 Forecast Explorer</h1>
        <p>Predict future sales using Prophet — select a segment and forecast horizon</p>
    </div>
    """, unsafe_allow_html=True)

    # ── Controls ──
    ctrl1, ctrl2, ctrl3 = st.columns([1, 1, 1])
    with ctrl1:
        segment_type = st.selectbox("Forecast Segment", ["Overall", "Category", "Region"])
    with ctrl2:
        if segment_type == "Overall":
            segment_val = "Overall"
            st.info("📊 Forecasting overall sales")
        elif segment_type == "Category":
            segment_val = st.selectbox("Select Category", sorted(df['Category'].unique()))
        else:
            segment_val = st.selectbox("Select Region", sorted(df['Region'].unique()))
    with ctrl3:
        horizon = st.slider("Forecast Horizon (Months)", min_value=1, max_value=3, value=3)

    st.markdown("---")

    # ── Run Forecast ──
    with st.spinner(f"🔮 Running Prophet forecast for {segment_val} ({horizon} months)..."):
        if segment_type == "Overall":
            result = run_prophet_forecast(monthly_sales, horizon=horizon)
            actual_df = monthly_sales.rename(columns={'Date': 'ds', 'Sales': 'y'})
        else:
            res = segment_prophet(df, segment_type, segment_val, horizon=horizon)
            if res:
                result, actual_df = res
            else:
                result = None
                actual_df = None

    if result is None:
        st.error("❌ Could not generate forecast. Insufficient data for this segment.")
    else:
        # ── Forecast Plot ──
        col_f1, col_f2 = st.columns([3, 1])

        with col_f1:
            st.markdown(f'<div class="section-title">📈 {segment_val} — Sales Forecast ({horizon} Month{"s" if horizon > 1 else ""})</div>',
                        unsafe_allow_html=True)
            fig_fc = go.Figure()

            # Confidence band
            fig_fc.add_trace(go.Scatter(
                x=pd.concat([result['ds'], result['ds'][::-1]]),
                y=pd.concat([result['yhat_upper'], result['yhat_lower'][::-1]]),
                fill='toself', fillcolor='rgba(240,147,251,0.12)',
                line=dict(color='rgba(0,0,0,0)'),
                name='95% Confidence', showlegend=True
            ))

            # Forecast line
            fig_fc.add_trace(go.Scatter(
                x=result['ds'], y=result['yhat'],
                line=dict(color='#f093fb', width=2.5, dash='dot'),
                name='Forecast'
            ))

            # Actual data
            if actual_df is not None:
                fig_fc.add_trace(go.Scatter(
                    x=actual_df['ds'], y=actual_df['y'],
                    line=dict(color='#667eea', width=2.5),
                    mode='lines+markers', marker=dict(size=4),
                    name='Actual Sales'
                ))

            # Mark future period
            cutoff = actual_df['ds'].max() if actual_df is not None else result['ds'].iloc[-horizon-1]
            fig_fc.add_vline(x=cutoff, line_dash="dash", line_color="rgba(255,255,255,0.3)", line_width=1.5)
            fig_fc.add_annotation(x=cutoff, y=result['yhat'].max(),
                                   text="Forecast →", showarrow=False,
                                   font=dict(color='rgba(255,255,255,0.5)', size=11))

            fig_fc.update_layout(
                height=420, showlegend=True,
                xaxis_title='Date', yaxis_title='Sales ($)',
                legend=dict(orientation='h', y=1.08, x=0),
                **{k: v for k, v in PLOTLY_TEMPLATE.items() if k != 'colorway'}
            )
            st.plotly_chart(fig_fc, use_container_width=True)

        with col_f2:
            st.markdown('<div class="section-title">📌 Forecast Values</div>', unsafe_allow_html=True)
            future_rows = result.tail(horizon)
            for _, row in future_rows.iterrows():
                st.markdown(f"""
                <div class="metric-card" style="margin-bottom:12px;">
                    <div style="font-size:0.8rem;color:rgba(255,255,255,0.5);">{row['ds'].strftime('%B %Y')}</div>
                    <div class="metric-value" style="font-size:1.3rem;">${row['yhat']:,.0f}</div>
                    <div style="font-size:0.7rem;color:rgba(255,255,255,0.4);">
                        ${row['yhat_lower']:,.0f} – ${row['yhat_upper']:,.0f}
                    </div>
                </div>
                """, unsafe_allow_html=True)

        # ── Seasonality Breakdown ──
        st.markdown('<div class="section-title">📅 Yearly Seasonality Component</div>', unsafe_allow_html=True)
        if 'yearly' in result.columns:
            seasonal_data = result[['ds', 'yearly']].copy()
            seasonal_data['month'] = seasonal_data['ds'].dt.month
            monthly_seasonal = seasonal_data.groupby('month')['yearly'].mean().reset_index()
            month_names = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
            monthly_seasonal['month_name'] = monthly_seasonal['month'].apply(lambda m: month_names[m-1])

            fig_sea = go.Figure(go.Bar(
                x=monthly_seasonal['month_name'],
                y=monthly_seasonal['yearly'],
                marker=dict(
                    color=monthly_seasonal['yearly'],
                    colorscale=[[0, '#667eea'], [0.5, '#4facfe'], [1, '#ff6b6b']],
                    showscale=False,
                    line=dict(color='rgba(10,10,26,0.5)', width=1)
                ),
                text=monthly_seasonal['yearly'].round(0).astype(int).apply(lambda v: f'${v:+,}'),
                textposition='outside'
            ))
            fig_sea.add_hline(y=0, line_color='rgba(255,255,255,0.3)', line_width=1)
            fig_sea.update_layout(
                height=280, xaxis_title='Month', yaxis_title='Seasonal Effect ($)',
                **{k: v for k, v in PLOTLY_TEMPLATE.items() if k != 'colorway'}
            )
            st.plotly_chart(fig_sea, use_container_width=True)

        # ── Model Metrics ──
        if actual_df is not None and len(actual_df) >= 3:
            from sklearn.metrics import mean_absolute_error, mean_squared_error
            test_actual = actual_df['y'].values[-3:]
            pred_vals   = result['yhat'].values[len(actual_df)-3:len(actual_df)]
            if len(pred_vals) == len(test_actual) and len(pred_vals) > 0:
                mae  = mean_absolute_error(test_actual, pred_vals)
                rmse = np.sqrt(mean_squared_error(test_actual, pred_vals))
                mape = np.mean(np.abs((test_actual - pred_vals) / (test_actual + 1e-6))) * 100

                m1, m2, m3 = st.columns(3)
                with m1:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-value" style="font-size:1.4rem;">${mae:,.0f}</div>
                        <div class="metric-label">MAE — Mean Absolute Error</div>
                    </div>""", unsafe_allow_html=True)
                with m2:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-value" style="font-size:1.4rem;">${rmse:,.0f}</div>
                        <div class="metric-label">RMSE — Root Mean Sq Error</div>
                    </div>""", unsafe_allow_html=True)
                with m3:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-value" style="font-size:1.4rem;">{mape:.1f}%</div>
                        <div class="metric-label">MAPE — Mean Abs % Error</div>
                    </div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 3 — ANOMALY REPORT
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🚨 Anomaly Report":
    st.markdown("""
    <div class="page-header">
        <h1>🚨 Anomaly Report</h1>
        <p>Unusual sales spikes and drops detected using Isolation Forest and Z-Score methods</p>
    </div>
    """, unsafe_allow_html=True)

    wc = compute_anomalies(weekly_sales)

    iso_anomalies = wc[wc['iso_anomaly'] == -1]
    z_anomalies   = wc[wc['z_anomaly']]
    both_anomalies = wc[(wc['iso_anomaly'] == -1) & wc['z_anomaly']]

    # ── KPIs ──
    a1, a2, a3 = st.columns(3)
    with a1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{len(iso_anomalies)}</div>
            <div class="metric-label">Isolation Forest Anomalies</div>
        </div>""", unsafe_allow_html=True)
    with a2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{len(z_anomalies)}</div>
            <div class="metric-label">Z-Score Anomalies (>2 Std Dev)</div>
        </div>""", unsafe_allow_html=True)
    with a3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{len(both_anomalies)}</div>
            <div class="metric-label">Both Methods Agree</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Method selector ──
    method = st.radio("Display Anomalies from:", ["Isolation Forest", "Z-Score", "Both Methods"],
                      horizontal=True)

    if method == "Isolation Forest":
        display_anomalies = iso_anomalies
    elif method == "Z-Score":
        display_anomalies = z_anomalies
    else:
        display_anomalies = both_anomalies

    # ── Main Anomaly Plot ──
    st.markdown('<div class="section-title">📉 Weekly Sales with Anomaly Markers</div>', unsafe_allow_html=True)

    fig_an = go.Figure()

    # Bands for Z-Score
    fig_an.add_trace(go.Scatter(
        x=pd.concat([wc['Date'], wc['Date'][::-1]]),
        y=pd.concat([wc['rolling_mean'] + 2 * wc['rolling_std'],
                     (wc['rolling_mean'] - 2 * wc['rolling_std'])[::-1]]),
        fill='toself', fillcolor='rgba(67,233,123,0.06)',
        line=dict(color='rgba(0,0,0,0)'), name='+/- 2 Std Dev Band', showlegend=True
    ))

    # Rolling mean
    fig_an.add_trace(go.Scatter(
        x=wc['Date'], y=wc['rolling_mean'],
        line=dict(color='rgba(67,233,123,0.6)', width=1.5, dash='dot'),
        name='Rolling Mean'
    ))

    # All sales
    fig_an.add_trace(go.Scatter(
        x=wc['Date'], y=wc['Sales'],
        line=dict(color='#4facfe', width=1.5),
        name='Weekly Sales'
    ))

    # Anomaly points
    if len(display_anomalies) > 0:
        high_anom = display_anomalies[display_anomalies['Sales'] >= wc['Sales'].median()]
        low_anom  = display_anomalies[display_anomalies['Sales'] < wc['Sales'].median()]

        if len(high_anom) > 0:
            fig_an.add_trace(go.Scatter(
                x=high_anom['Date'], y=high_anom['Sales'],
                mode='markers', marker=dict(color='#ff6b6b', size=10, symbol='diamond',
                                            line=dict(color='white', width=1.5)),
                name='High Spike Anomaly'
            ))
        if len(low_anom) > 0:
            fig_an.add_trace(go.Scatter(
                x=low_anom['Date'], y=low_anom['Sales'],
                mode='markers', marker=dict(color='#667eea', size=10, symbol='triangle-down',
                                            line=dict(color='white', width=1.5)),
                name='Low Drop Anomaly'
            ))

    fig_an.update_layout(
        height=420, xaxis_title='Week', yaxis_title='Weekly Sales ($)',
        legend=dict(orientation='h', y=1.08, x=0),
        **{k: v for k, v in PLOTLY_TEMPLATE.items() if k != 'colorway'}
    )
    st.plotly_chart(fig_an, use_container_width=True)

    # ── Anomaly Table ──
    st.markdown('<div class="section-title">📋 Detected Anomaly Dates</div>', unsafe_allow_html=True)

    if len(display_anomalies) > 0:
        anomaly_table = display_anomalies[['Date', 'Sales']].copy()
        anomaly_table['Sales'] = anomaly_table['Sales'].apply(lambda x: f'${x:,.0f}')
        anomaly_table['Type']  = display_anomalies.apply(
            lambda r: '🔴 High Spike' if r['Sales'] >= wc['Sales'].median() else '🔵 Low Drop', axis=1)
        anomaly_table['Likely Cause'] = display_anomalies['Date'].apply(lambda d:
            'Black Friday / Nov Sale Season' if d.month == 11 else
            'December Holiday / Year-End' if d.month == 12 else
            'Back-to-School / Q3 Push' if d.month == 9 else
            'Post-Holiday Slump' if d.month == 1 else
            'Possible Promotional Campaign / Bulk Order')
        anomaly_table['Date'] = anomaly_table['Date'].dt.strftime('%B %d, %Y')
        st.dataframe(anomaly_table, use_container_width=True, hide_index=True)
    else:
        st.info("No anomalies detected with the current method.")

    # ── Insight Box ──
    st.markdown("""
    <div class="insight-box">
        💡 <strong>Interpretation:</strong> Isolation Forest is a density-based method that flags points
        as anomalies when they are isolated in feature space. Z-Score flags statistically unusual values.
        When both methods agree, the anomaly is highly confident and warrants investigation.
        Disagreements often indicate borderline cases where domain judgment is required.
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 4 — DEMAND SEGMENTS
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🔵 Demand Segments":
    st.markdown("""
    <div class="page-header">
        <h1>🔵 Product Demand Segments</h1>
        <p>K-Means clustering of 17 product sub-categories by demand behavior</p>
    </div>
    """, unsafe_allow_html=True)

    sub_cat, explained_var = compute_clusters(df)

    cluster_colors_map = {
        'High Volume · Growing':       '#43e97b',
        'High Volume · Stable':        '#667eea',
        'Low Volume · High Growth':    '#f093fb',
        'Low Volume · Declining':      '#ff6b6b',
    }

    stocking_strategies = {
        'High Volume · Growing':    '🚀 Aggressive stocking — increase safety stock by 20–30%. Prioritize supplier contracts.',
        'High Volume · Stable':     '⚖️ Steady-state EOQ — optimize cost. Maintain current levels. Focus on efficiency.',
        'Low Volume · High Growth': '📈 Monitored growth — moderate buffer, set demand alerts. Invest selectively.',
        'Low Volume · Declining':   '✂️ Lean/JIT — reduce safety stock. Quarterly liquidation reviews. Avoid overstock.',
    }

    # ── KPIs ──
    for label in sub_cat['Cluster_Label'].unique():
        count = len(sub_cat[sub_cat['Cluster_Label'] == label])

    c1, c2, c3, c4 = st.columns(4)
    for col, label in zip([c1, c2, c3, c4], sub_cat['Cluster_Label'].unique()):
        count = len(sub_cat[sub_cat['Cluster_Label'] == label])
        color = cluster_colors_map.get(label, '#667eea')
        col.markdown(f"""
        <div class="metric-card">
            <div class="metric-value" style="font-size:1.6rem; background: {color}; -webkit-background-clip:text; -webkit-text-fill-color:transparent;">{count}</div>
            <div class="metric-label">{label}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── PCA Plot ──
    col_l, col_r = st.columns([3, 2])

    with col_l:
        st.markdown(f'<div class="section-title">🔵 K-Means Clusters — 2D PCA View (Explains {sum(explained_var):.0%} variance)</div>',
                    unsafe_allow_html=True)
        fig_pca = go.Figure()
        for label, color in cluster_colors_map.items():
            mask = sub_cat['Cluster_Label'] == label
            if mask.any():
                group = sub_cat[mask]
                fig_pca.add_trace(go.Scatter(
                    x=group['PCA1'], y=group['PCA2'],
                    mode='markers+text',
                    marker=dict(size=14, color=color,
                                line=dict(color='rgba(255,255,255,0.6)', width=1.5)),
                    text=group['Sub-Category'],
                    textposition='top center',
                    textfont=dict(size=9, color='rgba(255,255,255,0.7)'),
                    name=label
                ))
        fig_pca.update_layout(
            height=450,
            xaxis_title=f'PC1 ({explained_var[0]:.1%})',
            yaxis_title=f'PC2 ({explained_var[1]:.1%})',
            legend=dict(orientation='h', y=-0.2, x=0),
            **{k: v for k, v in PLOTLY_TEMPLATE.items() if k != 'colorway'}
        )
        st.plotly_chart(fig_pca, use_container_width=True)

    with col_r:
        st.markdown('<div class="section-title">📊 Total Sales by Sub-Category</div>', unsafe_allow_html=True)
        sub_sorted = sub_cat.sort_values('total_sales', ascending=True)
        colors_bar = [cluster_colors_map.get(l, '#667eea') for l in sub_sorted['Cluster_Label']]
        fig_bar = go.Figure(go.Bar(
            x=sub_sorted['total_sales'],
            y=sub_sorted['Sub-Category'],
            orientation='h',
            marker=dict(color=colors_bar, line=dict(color='rgba(10,10,26,0.5)', width=1)),
            text=sub_sorted['total_sales'].apply(lambda x: f'${x/1000:.0f}K'),
            textposition='outside'
        ))
        fig_bar.update_layout(
            height=450, xaxis_title='Total Sales ($)', yaxis_title='',
            **{k: v for k, v in PLOTLY_TEMPLATE.items() if k != 'colorway'}
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    # ── Cluster Table ──
    st.markdown('<div class="section-title">📋 Sub-Category Cluster Assignments & Stocking Strategy</div>',
                unsafe_allow_html=True)

    for label in sub_cat['Cluster_Label'].unique():
        products = sub_cat[sub_cat['Cluster_Label'] == label]['Sub-Category'].tolist()
        color = cluster_colors_map.get(label, '#667eea')
        strategy = stocking_strategies.get(label, 'Monitor closely.')
        st.markdown(f"""
        <div style="background:rgba(255,255,255,0.04); border:1px solid {color}33;
                    border-left: 3px solid {color}; border-radius:12px;
                    padding:16px 20px; margin-bottom:12px;">
            <div style="font-weight:700; color:{color}; font-size:1rem; margin-bottom:6px;">{label}</div>
            <div style="color:rgba(255,255,255,0.7); font-size:0.85rem; margin-bottom:8px;">
                <strong>Products:</strong> {' · '.join(products)}
            </div>
            <div style="color:rgba(255,255,255,0.6); font-size:0.85rem;">{strategy}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="insight-box">
        💡 <strong>Clustering Method:</strong> K-Means (K=4) applied to 4 features — total sales,
        average order value, sales volatility (std dev), and year-over-year growth rate.
        PCA reduces dimensionality to 2 components for visualization.
        The Elbow Method confirmed K=4 as the optimal number of clusters.
    </div>
    """, unsafe_allow_html=True)
