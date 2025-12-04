"""
Dashboard Prediksi Curah Hujan Pemicu Banjir - Kota Bandung
Menggunakan XGBoost + SHAP untuk interpretasi model
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
from pathlib import Path
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta

# Konfigurasi halaman
st.set_page_config(
    page_title="Rainfall Prediction Dashboard - Bandung",
    page_icon="🌧️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 1rem;
    }
    .sub-header {
        text-align: center;
        color: #555;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .stAlert {
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)

# ==================== LOAD MODEL & DATA ====================
@st.cache_resource
def load_model_artifacts():
    """Load model, scaler, dan metadata"""
    try:
        model = joblib.load('artifacts/deployment/xgb_model_final.joblib')
        scaler = joblib.load('artifacts/deployment/scaler_X_final.pkl')
        
        with open('artifacts/deployment/feature_names.json', 'r') as f:
            features = json.load(f)
        
        with open('artifacts/results/model_metadata.json', 'r') as f:
            metadata = json.load(f)
        
        return model, scaler, features, metadata
    except Exception as e:
        st.error(f"❌ Error loading model: {e}")
        return None, None, None, None

@st.cache_data
def load_test_data():
    """Load data testing untuk evaluasi"""
    try:
        X_test = pd.read_csv('artifacts/deployment/X_test_unscaled.csv', index_col=0, parse_dates=True)
        y_test = pd.read_csv('artifacts/deployment/y_test.csv', index_col=0, parse_dates=True).squeeze()
        X_test_scaled = pd.read_csv('artifacts/deployment/X_test_scaled.csv', index_col=0, parse_dates=True)
        return X_test, y_test, X_test_scaled
    except Exception as e:
        st.warning(f"⚠️ Data testing tidak tersedia: {e}")
        return None, None, None

# Load artifacts
model, scaler, feature_names, metadata = load_model_artifacts()
X_test, y_test, X_test_scaled = load_test_data()

# ==================== HEADER ====================
st.markdown('<h1 class="main-header">🌧️ Rainfall Prediction Dashboard</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Prediksi Curah Hujan Pemicu Banjir - Kota Bandung</p>', unsafe_allow_html=True)

# ==================== SIDEBAR ====================
with st.sidebar:
    st.image("https://via.placeholder.com/150x150.png?text=BMKG", width=150)
    st.title("⚙️ Navigation")
    
    page = st.radio(
        "Pilih Halaman:",
        ["🏠 Overview", "🔮 Prediction", "📊 Model Analysis", "📈 Historical Data", "ℹ️ About"],
        label_visibility="collapsed"
    )
    
    st.divider()
    
    # Model info
    if metadata:
        st.subheader("📋 Model Info")
        st.metric("Model", metadata['best_model']['name'].split('(')[0].strip())
        st.metric("RMSE", f"{metadata['best_model']['rmse']:.4f}")
        st.metric("R² Score", f"{metadata['best_model']['r2']:.4f}")
        st.metric("Data Period", metadata['dataset_info']['total_samples'])

# ==================== PAGE: OVERVIEW ====================
if page == "🏠 Overview":
    st.header("📊 Dashboard Overview")
    
    if metadata:
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                "Total Samples",
                f"{metadata['dataset_info']['total_samples']:,}",
                delta="Train + Test"
            )
        
        with col2:
            st.metric(
                "RMSE Score",
                f"{metadata['best_model']['rmse']:.4f}",
                delta=f"-{metadata['best_model']['improvement_over_baseline_pct']:.1f}% vs Baseline",
                delta_color="inverse"
            )
        
        with col3:
            st.metric(
                "R² Score",
                f"{metadata['best_model']['r2']:.4f}",
                delta="Test Set"
            )
        
        with col4:
            st.metric(
                "Features Used",
                metadata['dataset_info']['n_features'],
                delta=f"{metadata['feature_engineering']['lag_features']} lags"
            )
        
        st.divider()
        
        # Model comparison
        st.subheader("🏆 Model Performance Comparison")
        
        try:
            scores_df = pd.read_csv('artifacts/results/model_comparison.csv') if Path('artifacts/results/model_comparison.csv').exists() else None
            
            if scores_df is not None:
                fig = go.Figure()
                
                fig.add_trace(go.Bar(
                    name='RMSE',
                    x=scores_df['Model'],
                    y=scores_df['RMSE'],
                    marker_color='indianred'
                ))
                
                fig.add_trace(go.Bar(
                    name='MAE',
                    x=scores_df['Model'],
                    y=scores_df['MAE'],
                    marker_color='lightsalmon'
                ))
                
                fig.update_layout(
                    barmode='group',
                    title='Model Comparison (Lower is Better)',
                    xaxis_title='Model',
                    yaxis_title='Error Metric',
                    height=400
                )
                
                st.plotly_chart(fig, use_container_width=True)
        except:
            st.info("📊 Model comparison chart akan tersedia setelah training selesai")
        
        # Key insights
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("🎯 Key Insights")
            st.markdown(f"""
            - **Best Model**: {metadata['best_model']['name']}
            - **Improvement**: {metadata['best_model']['improvement_over_baseline_pct']:.2f}% lebih baik dari baseline
            - **Cross-Validation**: {metadata['cross_validation']['n_folds']} folds
            - **Mean CV RMSE**: {metadata['cross_validation']['mean_rmse']:.4f} ± {metadata['cross_validation']['std_rmse']:.4f}
            """)
        
        with col2:
            st.subheader("🔍 Data Characteristics")
            st.markdown(f"""
            - **Period**: {metadata['project_info']['data_period']}
            - **Zero Rainfall**: {metadata['dataset_info']['zero_rainfall_pct']:.2f}%
            - **Train/Test Split**: {metadata['dataset_info']['train_samples']}/{metadata['dataset_info']['test_samples']}
            - **Feature Engineering**: {metadata['feature_engineering']['lag_features']} lag + {metadata['feature_engineering']['rolling_features']} rolling features
            """)

# ==================== PAGE: PREDICTION ====================
elif page == "🔮 Prediction":
    st.header("🔮 Rainfall Prediction")
    
    st.info("💡 Input nilai fitur meteorologi untuk memprediksi curah hujan")
    
    # Form input
    with st.form("prediction_form"):
        st.subheader("📝 Input Data Meteorologi")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            tavg = st.number_input("Suhu Rata-rata (°C)", min_value=15.0, max_value=35.0, value=25.0, step=0.1)
            rh_avg = st.number_input("Kelembaban Rata-rata (%)", min_value=40.0, max_value=100.0, value=75.0, step=1.0)
            ff_avg = st.number_input("Kecepatan Angin (m/s)", min_value=0.0, max_value=20.0, value=2.5, step=0.1)
        
        with col2:
            rr_lag1 = st.number_input("Curah Hujan Kemarin (mm)", min_value=0.0, max_value=200.0, value=0.0, step=0.1)
            rr_roll7 = st.number_input("Rata-rata CH 7 hari (mm)", min_value=0.0, max_value=100.0, value=5.0, step=0.1)
            bulan = st.selectbox("Bulan", range(1, 13), index=0)
        
        with col3:
            st.markdown("**Fitur Opsional:**")
            soi = st.number_input("SOI Index", min_value=-30.0, max_value=30.0, value=0.0, step=0.1)
            dmi = st.number_input("DMI Index", min_value=-2.0, max_value=2.0, value=0.0, step=0.1)
        
        submitted = st.form_submit_button("🚀 Prediksi Curah Hujan", use_container_width=True)
        
        if submitted:
            if model is not None and scaler is not None:
                try:
                    # Buat dataframe input (sesuaikan dengan feature_names)
                    # Ini contoh sederhana - sesuaikan dengan fitur lengkap Anda
                    input_data = pd.DataFrame({
                        'TAVG (°C)': [tavg],
                        'RH_AVG (%)': [rh_avg],
                        'FF_AVG (m/s)': [ff_avg],
                        'RR (mm)_lag1': [rr_lag1],
                        'RR (mm)_roll7': [rr_roll7],
                        'bulan_sin': [np.sin(2*np.pi*bulan/12)],
                        'bulan_cos': [np.cos(2*np.pi*bulan/12)],
                    })
                    
                    # Tambahkan fitur lain sesuai feature_names (dengan nilai default 0)
                    for feat in feature_names:
                        if feat not in input_data.columns:
                            input_data[feat] = 0.0
                    
                    # Reorder columns
                    input_data = input_data[feature_names]
                    
                    # Scale dan prediksi
                    input_scaled = scaler.transform(input_data)
                    prediction = model.predict(input_scaled)[0]
                    prediction = max(0, prediction)  # Clip negative
                    
                    # Display hasil
                    st.success("✅ Prediksi Berhasil!")
                    
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric("📊 Prediksi Curah Hujan", f"{prediction:.2f} mm")
                    
                    with col2:
                        kategori = "Tidak Hujan" if prediction < 0.5 else \
                                  "Hujan Ringan" if prediction < 20 else \
                                  "Hujan Sedang" if prediction < 50 else \
                                  "Hujan Lebat"
                        st.metric("🌧️ Kategori", kategori)
                    
                    with col3:
                        resiko = "Rendah" if prediction < 20 else \
                                "Sedang" if prediction < 50 else \
                                "Tinggi" if prediction < 100 else "Sangat Tinggi"
                        warna = "🟢" if resiko == "Rendah" else \
                               "🟡" if resiko == "Sedang" else \
                               "🟠" if resiko == "Tinggi" else "🔴"
                        st.metric("⚠️ Risiko Banjir", f"{warna} {resiko}")
                    
                    # Confidence interval
                    if metadata and 'uncertainty' in metadata:
                        ci_95 = metadata['uncertainty']['CI_95']
                        st.info(f"📍 Confidence Interval (95%): {prediction-ci_95:.2f} - {prediction+ci_95:.2f} mm")
                    
                except Exception as e:
                    st.error(f"❌ Error saat prediksi: {e}")
            else:
                st.error("❌ Model belum dimuat dengan benar")

# ==================== PAGE: MODEL ANALYSIS ====================
elif page == "📊 Model Analysis":
    st.header("📊 Model Analysis & Insights")
    
    tab1, tab2, tab3 = st.tabs(["🎯 Performance", "🔍 SHAP Analysis", "📅 Seasonal Analysis"])
    
    with tab1:
        st.subheader("Model Performance on Test Set")
        
        if X_test is not None and y_test is not None:
            # Make predictions
            predictions = model.predict(X_test_scaled)
            predictions = np.clip(predictions, 0, None)
            
            # Metrics
            from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
            
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("RMSE", f"{np.sqrt(mean_squared_error(y_test, predictions)):.4f}")
            col2.metric("MAE", f"{mean_absolute_error(y_test, predictions):.4f}")
            col3.metric("R²", f"{r2_score(y_test, predictions):.4f}")
            
            mask = y_test != 0
            mape = np.mean(np.abs((y_test[mask] - predictions[mask]) / y_test[mask])) * 100
            col4.metric("MAPE", f"{mape:.2f}%")
            
            # Time series plot
            fig = go.Figure()
            
            fig.add_trace(go.Scatter(
                x=y_test.index,
                y=y_test.values,
                mode='lines',
                name='Actual',
                line=dict(color='black', width=2)
            ))
            
            fig.add_trace(go.Scatter(
                x=y_test.index,
                y=predictions,
                mode='lines',
                name='Predicted',
                line=dict(color='red', width=2, dash='dash')
            ))
            
            fig.update_layout(
                title='Actual vs Predicted Rainfall',
                xaxis_title='Date',
                yaxis_title='Rainfall (mm)',
                height=500,
                hovermode='x unified'
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Scatter plot
            fig2 = go.Figure()
            
            fig2.add_trace(go.Scatter(
                x=y_test.values,
                y=predictions,
                mode='markers',
                marker=dict(
                    size=8,
                    color=predictions,
                    colorscale='Viridis',
                    showscale=True,
                    colorbar=dict(title="Predicted")
                ),
                name='Predictions'
            ))
            
            # Perfect prediction line
            max_val = max(y_test.max(), predictions.max())
            fig2.add_trace(go.Scatter(
                x=[0, max_val],
                y=[0, max_val],
                mode='lines',
                line=dict(color='red', dash='dash'),
                name='Perfect Prediction'
            ))
            
            fig2.update_layout(
                title='Prediction Scatter Plot',
                xaxis_title='Actual Rainfall (mm)',
                yaxis_title='Predicted Rainfall (mm)',
                height=500
            )
            
            st.plotly_chart(fig2, use_container_width=True)
    
    with tab2:
        st.subheader("🔍 SHAP Feature Importance")
        
        try:
            shap_importance = pd.read_csv('artifacts/results/shap_feature_importance.csv')
            
            # Bar chart
            fig = px.bar(
                shap_importance.head(15),
                x='importance',
                y='feature',
                orientation='h',
                title='Top 15 Features by SHAP Importance',
                labels={'importance': 'Mean |SHAP Value|', 'feature': 'Feature'},
                color='importance',
                color_continuous_scale='Reds'
            )
            
            fig.update_layout(height=600, yaxis={'categoryorder':'total ascending'})
            st.plotly_chart(fig, use_container_width=True)
            
            # Display images
            col1, col2 = st.columns(2)
            
            with col1:
                if Path('artifacts/figures/shap_summary.png').exists():
                    st.image('artifacts/figures/shap_summary.png', caption='SHAP Summary Plot')
            
            with col2:
                if Path('artifacts/figures/shap_dependence.png').exists():
                    st.image('artifacts/figures/shap_dependence.png', caption='SHAP Dependence Plots')
            
        except:
            st.warning("⚠️ SHAP analysis data tidak tersedia")
    
    with tab3:
        st.subheader("📅 Seasonal Performance Analysis")
        
        try:
            monthly_perf = pd.read_csv('artifacts/results/monthly_performance.csv')
            
            fig = go.Figure()
            
            fig.add_trace(go.Bar(
                x=monthly_perf['Month_Name'],
                y=monthly_perf['RMSE'],
                name='RMSE',
                marker_color='indianred'
            ))
            
            fig.add_trace(go.Bar(
                x=monthly_perf['Month_Name'],
                y=monthly_perf['MAE'],
                name='MAE',
                marker_color='lightsalmon'
            ))
            
            fig.update_layout(
                title='Model Performance by Month',
                xaxis_title='Month',
                yaxis_title='Error Metric',
                barmode='group',
                height=500
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Display table
            st.dataframe(monthly_perf, use_container_width=True)
            
        except:
            st.warning("⚠️ Monthly performance data tidak tersedia")

# ==================== PAGE: HISTORICAL DATA ====================
elif page == "📈 Historical Data":
    st.header("📈 Historical Rainfall Data")
    
    if X_test is not None and y_test is not None:
        # Date range selector
        col1, col2 = st.columns(2)
        with col1:
            start_date = st.date_input("Start Date", y_test.index.min())
        with col2:
            end_date = st.date_input("End Date", y_test.index.max())
        
        # Filter data
        mask = (y_test.index >= pd.to_datetime(start_date)) & (y_test.index <= pd.to_datetime(end_date))
        filtered_data = y_test[mask]
        
        # Statistics
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Days", len(filtered_data))
        col2.metric("Total Rainfall", f"{filtered_data.sum():.2f} mm")
        col3.metric("Average Daily", f"{filtered_data.mean():.2f} mm")
        col4.metric("Max Rainfall", f"{filtered_data.max():.2f} mm")
        
        # Plot
        fig = go.Figure()
        
        fig.add_trace(go.Bar(
            x=filtered_data.index,
            y=filtered_data.values,
            name='Daily Rainfall',
            marker_color='lightblue'
        ))
        
        fig.update_layout(
            title='Daily Rainfall Distribution',
            xaxis_title='Date',
            yaxis_title='Rainfall (mm)',
            height=500
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Data table
        st.subheader("📋 Raw Data")
        display_df = pd.DataFrame({
            'Date': filtered_data.index,
            'Rainfall (mm)': filtered_data.values
        })
        st.dataframe(display_df, use_container_width=True)
        
        # Download button
        csv = display_df.to_csv(index=False)
        st.download_button(
            label="📥 Download Data as CSV",
            data=csv,
            file_name=f"rainfall_data_{start_date}_{end_date}.csv",
            mime="text/csv"
        )

# ==================== PAGE: ABOUT ====================
elif page == "ℹ️ About":
    st.header("ℹ️ About This Dashboard")
    
    st.markdown("""
    ### 🌧️ Rainfall Prediction System
    
    Dashboard ini menggunakan **Machine Learning (XGBoost)** dan **Explainable AI (SHAP)** 
    untuk memprediksi curah hujan pemicu banjir di Kota Bandung.
    
    #### 🎯 Tujuan
    - Memberikan prediksi curah hujan harian yang akurat
    - Membantu mitigasi risiko banjir
    - Menyediakan interpretasi model yang transparan
    
    #### 📊 Dataset
    - **Periode**: 2020-2024
    - **Sumber**: BMKG (Badan Meteorologi, Klimatologi, dan Geofisika)
    - **Fitur**: Data meteorologi, indeks iklim (SOI, DMI, MJO)
    
    #### 🤖 Model
    - **Algoritma**: XGBoost (Gradient Boosting)
    - **Explainability**: SHAP (SHapley Additive exPlanations)
    - **Validation**: Time Series Cross-Validation (5-fold)
    
    #### 📈 Performance Metrics
    - **RMSE**: Root Mean Square Error
    - **MAE**: Mean Absolute Error
    - **R²**: Coefficient of Determination
    - **MAPE**: Mean Absolute Percentage Error
    
    #### 👨‍💻 Developer
    - **Nama**: [Nama Anda]
    - **Institusi**: [Universitas/Institusi]
    - **Kontak**: [email@example.com]
    
    #### 📚 References
    1. Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System
    2. Lundberg, S. M., & Lee, S. I. (2017). A Unified Approach to Interpreting Model Predictions
    
    ---
    
    💡 **Tips Penggunaan:**
    - Gunakan menu sidebar untuk navigasi
    - Lihat "Model Analysis" untuk understanding model behavior
    - Export data dari "Historical Data" untuk analisis lebih lanjut
    
    ⚠️ **Disclaimer**: Prediksi ini untuk tujuan penelitian dan edukasi. 
    Untuk keputusan kritis, konsultasikan dengan BMKG resmi.
    """)
    
    # Footer
    st.divider()
    st.markdown("""
    <div style='text-align: center; color: gray;'>
        <p>© 2024 Rainfall Prediction Dashboard | Powered by Streamlit & XGBoost</p>
    </div>
    """, unsafe_allow_html=True)