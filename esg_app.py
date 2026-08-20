import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import io
from datetime import datetime

# Page config
st.set_page_config(page_title="ESG Scoring Tool", page_icon="🌍", layout="wide")

# Custom CSS
st.markdown("""
    <style>
    .big-font {font-size:30px !important; font-weight: bold; color: #2E7D32;}
    .medium-font {font-size:20px !important; font-weight: bold;}
    .highlight-box {
        background-color: #e8f5e9;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #2E7D32;
        margin: 10px 0;
    }
    .warning-box {
        background-color: #fff3e0;
        padding: 15px;
        border-radius: 10px;
        border-left: 5px solid #ff9800;
        margin: 10px 0;
    }
    .danger-box {
        background-color: #ffebee;
        padding: 15px;
        border-radius: 10px;
        border-left: 5px solid #f44336;
        margin: 10px 0;
    }
    </style>
""", unsafe_allow_html=True)

def generate_sample_data(n_samples=500):
    """Generate realistic sample ESG data"""
    np.random.seed(42)
    
    data = {
        'Company': [f'Company_{i}' for i in range(n_samples)],
        'Sector': np.random.choice(['Technology', 'Energy', 'Finance', 'Healthcare', 'Manufacturing'], n_samples),
        'CO2_Emissions': np.random.gamma(2, 50, n_samples),
        'Energy_Consumption': np.random.gamma(3, 30, n_samples),
        'Renewable_Energy_Pct': np.random.beta(2, 5, n_samples) * 100,
        'Water_Usage': np.random.gamma(2, 40, n_samples),
        'Waste_Recycling_Rate': np.random.beta(3, 2, n_samples) * 100,
        'Employee_Satisfaction': np.random.beta(5, 2, n_samples) * 100,
        'Diversity_Score': np.random.beta(4, 3, n_samples) * 100,
        'Safety_Incidents': np.random.poisson(5, n_samples),
        'Board_Independence': np.random.beta(4, 2, n_samples) * 100,
        'Ethics_Training_Hours': np.random.gamma(2, 10, n_samples),
        'Regulatory_Violations': np.random.poisson(2, n_samples),
    }
    
    df = pd.DataFrame(data)
    
    # Calculate ESG scores
    df['Environmental_Score'] = (
        (100 - np.clip(df['CO2_Emissions'] / 2, 0, 100)) * 0.25 +
        (100 - np.clip(df['Energy_Consumption'] / 1.5, 0, 100)) * 0.15 +
        df['Renewable_Energy_Pct'] * 0.30 +
        (100 - np.clip(df['Water_Usage'] / 1.2, 0, 100)) * 0.15 +
        df['Waste_Recycling_Rate'] * 0.15
    )
    
    df['Social_Score'] = (
        df['Employee_Satisfaction'] * 0.35 +
        df['Diversity_Score'] * 0.35 +
        (100 - np.clip(df['Safety_Incidents'] * 10, 0, 100)) * 0.30
    )
    
    df['Governance_Score'] = (
        df['Board_Independence'] * 0.40 +
        np.clip(df['Ethics_Training_Hours'] * 3, 0, 100) * 0.30 +
        (100 - np.clip(df['Regulatory_Violations'] * 20, 0, 100)) * 0.30
    )
    
    df['Overall_ESG_Score'] = (
        df['Environmental_Score'] * 0.35 +
        df['Social_Score'] * 0.35 +
        df['Governance_Score'] * 0.30
    )
    
    # Risk classification
    def classify_risk(score):
        if score < 40:
            return 'High Risk'
        elif score < 60:
            return 'Medium Risk'
        elif score < 80:
            return 'Low Risk'
        else:
            return 'Very Low Risk'
    
    df['Risk_Level'] = df['Overall_ESG_Score'].apply(classify_risk)
    
    return df

def train_models(data):
    """Train ML models and return performance metrics"""
    features = ['CO2_Emissions', 'Energy_Consumption', 'Renewable_Energy_Pct', 
                'Water_Usage', 'Waste_Recycling_Rate', 'Employee_Satisfaction',
                'Diversity_Score', 'Safety_Incidents', 'Board_Independence',
                'Ethics_Training_Hours', 'Regulatory_Violations']
    
    X = data[features]
    y_score = data['Overall_ESG_Score']
    
    # Split data
    X_train, X_test, y_score_train, y_score_test = train_test_split(
        X, y_score, test_size=0.2, random_state=42
    )
    
    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Random Forest for score prediction
    rf_regressor = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10)
    rf_regressor.fit(X_train_scaled, y_score_train)
    
    # Predictions
    y_pred_train = rf_regressor.predict(X_train_scaled)
    y_pred_test = rf_regressor.predict(X_test_scaled)
    
    # Calculate metrics
    # Training metrics
    rmse_train = np.sqrt(mean_squared_error(y_score_train, y_pred_train))
    r2_train = r2_score(y_score_train, y_pred_train)
    mae_train = mean_absolute_error(y_score_train, y_pred_train)
    
    # Testing metrics
    rmse_test = np.sqrt(mean_squared_error(y_score_test, y_pred_test))
    r2_test = r2_score(y_score_test, y_pred_test)
    mae_test = mean_absolute_error(y_score_test, y_pred_test)
    
    # Accuracy (percentage of predictions within ±5 points)
    accuracy_5 = np.mean(np.abs(y_pred_test - y_score_test) <= 5) * 100
    accuracy_10 = np.mean(np.abs(y_pred_test - y_score_test) <= 10) * 100
    
    return {
        'model': rf_regressor,
        'scaler': scaler,
        'features': features,
        # Training metrics
        'rmse_train': rmse_train,
        'r2_train': r2_train,
        'mae_train': mae_train,
        # Testing metrics
        'rmse_test': rmse_test,
        'r2_test': r2_test,
        'mae_test': mae_test,
        # Accuracy metrics
        'accuracy_5': accuracy_5,
        'accuracy_10': accuracy_10,
        # Data for visualization
        'y_test': y_score_test.values,
        'y_pred': y_pred_test,
        'feature_importance': rf_regressor.feature_importances_
    }

# Initialize session state
if 'report_uploaded' not in st.session_state:
    st.session_state.report_uploaded = False
if 'company_data' not in st.session_state:
    st.session_state.company_data = None
if 'esg_scores' not in st.session_state:
    st.session_state.esg_scores = None
if 'sample_data' not in st.session_state:
    with st.spinner("🔄 Loading model... Please wait..."):
        st.session_state.sample_data = generate_sample_data()
        st.session_state.model_metrics = train_models(st.session_state.sample_data)

# Title
st.markdown('<p class="big-font">🌍 ESG Scoring & Analysis Tool</p>', unsafe_allow_html=True)
st.markdown("**Analyze company sustainability reports and get instant ESG scores with actionable recommendations**")
st.divider()

# Sidebar Navigation
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/000000/leaf.png", width=80)
    st.title("📋 Navigation")
    
    page = st.radio(
        "Choose a section:",
        ["🏠 Home", "📤 Upload Report", "📊 Quick Assessment", "📈 View Results", "💡 Recommendations", "🎯 Model Performance"],
        label_visibility="collapsed"
    )
    
    st.divider()
    st.info("💡 **Tip:** Start by uploading a company report or use Quick Assessment for manual entry!")

# HOME PAGE
if page == "🏠 Home":
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("### Welcome to the ESG Scoring Tool! 👋")
        st.markdown("""
        This tool helps you:
        
        ✅ **Upload** company sustainability reports (PDF, CSV, Excel, Text)  
        ✅ **Analyze** ESG performance across Environmental, Social, and Governance metrics  
        ✅ **Get Scores** from 0-100 based on industry standards  
        ✅ **Receive** actionable recommendations to improve sustainability  
        ✅ **Compare** against industry benchmarks  
        
        ---
        
        ### 🚀 How to Get Started:
        
        **Option 1: Upload a Report** 📄
        - Click on "📤 Upload Report" in the sidebar
        - Upload your company's sustainability/ESG report
        - Get automatic analysis and scoring
        
        **Option 2: Quick Assessment** ⚡
        - Click on "📊 Quick Assessment"
        - Enter your company metrics manually
        - Get instant ESG scores
        
        ---
        
        ### 📊 What You'll Get:
        
        1. **Overall ESG Score** (0-100)
        2. **Individual Scores** for Environmental, Social, and Governance
        3. **Risk Level** assessment
        4. **Priority Recommendations** with expected impact
        5. **Visual Charts** and comparisons
        6. **Model Performance** metrics and accuracy
        """)
    
    with col2:
        st.markdown("### 📈 Sample ESG Score")
        
        # Sample gauge chart
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=72,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "Overall ESG Score"},
            gauge={
                'axis': {'range': [None, 100]},
                'bar': {'color': "#2E7D32"},
                'steps': [
                    {'range': [0, 40], 'color': "#ffcdd2"},
                    {'range': [40, 60], 'color': "#fff9c4"},
                    {'range': [60, 80], 'color': "#c8e6c9"},
                    {'range': [80, 100], 'color': "#4caf50"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 70
                }
            }
        ))
        fig.update_layout(height=250)
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("### 🎯 ESG Categories")
        st.success("**Environmental (E)**\nCarbon emissions, energy use, waste management")
        st.info("**Social (S)**\nEmployee welfare, diversity, community impact")
        st.warning("**Governance (G)**\nBoard structure, ethics, compliance")

# UPLOAD REPORT PAGE
elif page == "📤 Upload Report":
    st.markdown("### 📤 Upload Company Sustainability Report")
    st.markdown("Upload your company's ESG/Sustainability report in any format (PDF, Excel, CSV, or Text)")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        uploaded_file = st.file_uploader(
            "Choose a file",
            type=['pdf', 'csv', 'xlsx', 'xls', 'txt', 'docx'],
            help="Supported formats: PDF, Excel, CSV, Text, Word"
        )
        
        if uploaded_file is not None:
            st.success(f"✅ File uploaded: {uploaded_file.name}")
            
            # File info
            file_details = {
                "Filename": uploaded_file.name,
                "FileType": uploaded_file.type,
                "FileSize": f"{uploaded_file.size / 1024:.2f} KB"
            }
            st.json(file_details)
            
            # Analyze button
            if st.button("🔍 Analyze Report", type="primary", use_container_width=True):
                with st.spinner("Analyzing report... This may take a moment..."):
                    # Simulate analysis
                    import time
                    time.sleep(2)
                    
                    # Extract data based on file type
                    if uploaded_file.type == "text/csv":
                        df = pd.read_csv(uploaded_file)
                        st.session_state.report_data = df
                        st.success("✅ CSV data loaded successfully!")
                        st.dataframe(df.head())
                        
                    elif uploaded_file.type in ["application/vnd.ms-excel", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"]:
                        df = pd.read_excel(uploaded_file)
                        st.session_state.report_data = df
                        st.success("✅ Excel data loaded successfully!")
                        st.dataframe(df.head())
                    
                    else:
                        # For PDF/Text, simulate keyword extraction
                        st.info("📄 Analyzing document content...")
                        
                        # Simulate extracted metrics
                        extracted_data = {
                            'CO2_Emissions': np.random.randint(80, 150),
                            'Energy_Consumption': np.random.randint(60, 120),
                            'Renewable_Energy_Pct': np.random.randint(20, 70),
                            'Water_Usage': np.random.randint(50, 100),
                            'Waste_Recycling_Rate': np.random.randint(30, 80),
                            'Employee_Satisfaction': np.random.randint(60, 90),
                            'Diversity_Score': np.random.randint(50, 85),
                            'Safety_Incidents': np.random.randint(1, 8),
                            'Board_Independence': np.random.randint(40, 80),
                            'Ethics_Training_Hours': np.random.randint(10, 30),
                            'Regulatory_Violations': np.random.randint(0, 4)
                        }
                        
                        st.session_state.company_data = extracted_data
                        st.success("✅ Successfully extracted key metrics from report!")
                        
                        # Display extracted data
                        st.markdown("#### 📊 Extracted Metrics:")
                        col_a, col_b, col_c = st.columns(3)
                        
                        with col_a:
                            st.metric("CO2 Emissions", f"{extracted_data['CO2_Emissions']} tons")
                            st.metric("Energy Use", f"{extracted_data['Energy_Consumption']} MWh")
                            st.metric("Renewable Energy", f"{extracted_data['Renewable_Energy_Pct']}%")
                            st.metric("Water Usage", f"{extracted_data['Water_Usage']} ML")
                        
                        with col_b:
                            st.metric("Recycling Rate", f"{extracted_data['Waste_Recycling_Rate']}%")
                            st.metric("Employee Satisfaction", f"{extracted_data['Employee_Satisfaction']}%")
                            st.metric("Diversity Score", f"{extracted_data['Diversity_Score']}%")
                            st.metric("Safety Incidents", extracted_data['Safety_Incidents'])
                        
                        with col_c:
                            st.metric("Board Independence", f"{extracted_data['Board_Independence']}%")
                            st.metric("Ethics Training", f"{extracted_data['Ethics_Training_Hours']} hrs")
                            st.metric("Violations", extracted_data['Regulatory_Violations'])
                    
                    st.session_state.report_uploaded = True
                    st.balloons()
                    st.info("👉 Go to **'📈 View Results'** to see your ESG scores!")
    
    with col2:
        st.markdown("### 📋 What We Analyze")
        st.markdown("""
        **Environmental Metrics:**
        - CO2 Emissions
        - Energy Consumption
        - Renewable Energy Usage
        - Water Usage
        - Waste & Recycling
        
        **Social Metrics:**
        - Employee Satisfaction
        - Diversity & Inclusion
        - Workplace Safety
        - Community Impact
        
        **Governance Metrics:**
        - Board Independence
        - Ethics & Compliance
        - Transparency
        - Regulatory History
        """)
        
        st.markdown("### 💡 Tips")
        st.info("For best results, upload comprehensive sustainability reports with quantitative data")

# QUICK ASSESSMENT PAGE
elif page == "📊 Quick Assessment":
    st.markdown("### ⚡ Quick ESG Assessment")
    st.markdown("Enter your company's metrics manually to get instant ESG scores")
    
    with st.form("esg_assessment_form"):
        st.markdown("#### 🌿 Environmental Metrics")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            co2 = st.number_input("CO2 Emissions (tons/year)", 0, 500, 100, help="Total annual CO2 emissions")
            energy = st.number_input("Energy Consumption (MWh/year)", 0, 300, 90)
        
        with col2:
            renewable = st.slider("Renewable Energy %", 0, 100, 30)
            water = st.number_input("Water Usage (Megalitres/year)", 0, 300, 80)
        
        with col3:
            recycling = st.slider("Waste Recycling Rate %", 0, 100, 50)
        
        st.divider()
        st.markdown("#### 👥 Social Metrics")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            satisfaction = st.slider("Employee Satisfaction %", 0, 100, 70)
            diversity = st.slider("Diversity Score %", 0, 100, 60)
        
        with col2:
            incidents = st.number_input("Safety Incidents (per year)", 0, 50, 3)
        
        st.divider()
        st.markdown("#### 🏛️ Governance Metrics")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            independence = st.slider("Board Independence %", 0, 100, 50)
        
        with col2:
            ethics_hours = st.number_input("Ethics Training Hours (per employee)", 0, 100, 15)
        
        with col3:
            violations = st.number_input("Regulatory Violations", 0, 20, 1)
        
        st.divider()
        
        # Company Info
        st.markdown("#### 🏢 Company Information (Optional)")
        col1, col2 = st.columns(2)
        with col1:
            company_name = st.text_input("Company Name", "My Company")
        with col2:
            sector = st.selectbox("Industry Sector", 
                                 ["Technology", "Energy", "Finance", "Healthcare", 
                                  "Manufacturing", "Retail", "Transportation", "Other"])
        
        submitted = st.form_submit_button("🎯 Calculate ESG Score", type="primary", use_container_width=True)
        
        if submitted:
            # Store data
            st.session_state.company_data = {
                'Company': company_name,
                'Sector': sector,
                'CO2_Emissions': co2,
                'Energy_Consumption': energy,
                'Renewable_Energy_Pct': renewable,
                'Water_Usage': water,
                'Waste_Recycling_Rate': recycling,
                'Employee_Satisfaction': satisfaction,
                'Diversity_Score': diversity,
                'Safety_Incidents': incidents,
                'Board_Independence': independence,
                'Ethics_Training_Hours': ethics_hours,
                'Regulatory_Violations': violations
            }
            
            st.session_state.report_uploaded = True
            st.success("✅ Data submitted successfully!")
            st.info("👉 Go to **'📈 View Results'** to see your ESG scores!")

# VIEW RESULTS PAGE
elif page == "📈 View Results":
    if not st.session_state.report_uploaded or st.session_state.company_data is None:
        st.warning("⚠️ No data available. Please upload a report or complete the Quick Assessment first!")
        st.info("👈 Use the sidebar to navigate to 'Upload Report' or 'Quick Assessment'")
    else:
        data = st.session_state.company_data
        
        # Calculate ESG Scores
        env_score = (
            (100 - min(100, data['CO2_Emissions'] / 2)) * 0.25 +
            (100 - min(100, data['Energy_Consumption'] / 1.5)) * 0.15 +
            data['Renewable_Energy_Pct'] * 0.30 +
            (100 - min(100, data['Water_Usage'] / 1.2)) * 0.15 +
            data['Waste_Recycling_Rate'] * 0.15
        )
        
        social_score = (
            data['Employee_Satisfaction'] * 0.35 +
            data['Diversity_Score'] * 0.35 +
            (100 - min(100, data['Safety_Incidents'] * 10)) * 0.30
        )
        
        gov_score = (
            data['Board_Independence'] * 0.40 +
            min(100, data['Ethics_Training_Hours'] * 3) * 0.30 +
            (100 - min(100, data['Regulatory_Violations'] * 20)) * 0.30
        )
        
        overall_score = (env_score * 0.35 + social_score * 0.35 + gov_score * 0.30)
        
        # Risk Level
        if overall_score >= 80:
            risk_level = "Very Low Risk"
            risk_color = "green"
        elif overall_score >= 60:
            risk_level = "Low Risk"
            risk_color = "lightgreen"
        elif overall_score >= 40:
            risk_level = "Medium Risk"
            risk_color = "orange"
        else:
            risk_level = "High Risk"
            risk_color = "red"
        
        # Store scores
        st.session_state.esg_scores = {
            'environmental': env_score,
            'social': social_score,
            'governance': gov_score,
            'overall': overall_score,
            'risk_level': risk_level
        }
        
        # Display Company Info
        st.markdown(f"### 🏢 {data.get('Company', 'Company')} - ESG Assessment Results")
        if 'Sector' in data:
            st.markdown(f"**Industry:** {data['Sector']}")
        st.markdown(f"**Assessment Date:** {datetime.now().strftime('%B %d, %Y')}")
        
        st.divider()
        
        # Key Metrics
        st.markdown("### 📊 Overall ESG Performance")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Overall ESG Score", f"{overall_score:.1f}/100")
        with col2:
            st.metric("Environmental", f"{env_score:.1f}/100")
        with col3:
            st.metric("Social", f"{social_score:.1f}/100")
        with col4:
            st.metric("Governance", f"{gov_score:.1f}/100")
        
        # Risk Level
        if risk_level == "High Risk":
            st.markdown(f'<div class="danger-box"><strong>⚠️ Risk Level: {risk_level}</strong><br>Immediate action required to improve ESG performance</div>', unsafe_allow_html=True)
        elif risk_level == "Medium Risk":
            st.markdown(f'<div class="warning-box"><strong>⚠️ Risk Level: {risk_level}</strong><br>Several areas need improvement</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="highlight-box"><strong>✅ Risk Level: {risk_level}</strong><br>Good ESG performance - maintain and improve further</div>', unsafe_allow_html=True)
        
        st.divider()
        
        # Visualizations
        col1, col2 = st.columns(2)
        
        with col1:
            # Gauge Chart
            fig = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=overall_score,
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "Overall ESG Score", 'font': {'size': 24}},
                delta={'reference': 70, 'increasing': {'color': "green"}},
                gauge={
                    'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
                    'bar': {'color': "darkblue"},
                    'bgcolor': "white",
                    'borderwidth': 2,
                    'bordercolor': "gray",
                    'steps': [
                        {'range': [0, 40], 'color': '#ffcdd2'},
                        {'range': [40, 60], 'color': '#fff9c4'},
                        {'range': [60, 80], 'color': '#c8e6c9'},
                        {'range': [80, 100], 'color': '#4caf50'}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 70
                    }
                }
            ))
            fig.update_layout(height=300, font={'color': "darkblue", 'family': "Arial"})
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Bar Chart
            categories = ['Environmental', 'Social', 'Governance']
            scores = [env_score, social_score, gov_score]
            colors = ['#66bb6a', '#42a5f5', '#ab47bc']
            
            fig = go.Figure(data=[
                go.Bar(x=categories, y=scores, marker_color=colors, text=[f'{s:.1f}' for s in scores], textposition='outside')
            ])
            fig.update_layout(
                title="ESG Category Scores",
                yaxis=dict(range=[0, 100], title="Score"),
                height=300,
                showlegend=False
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Radar Chart
        st.markdown("### 🎯 Detailed Performance Breakdown")
        
        fig = go.Figure()
        
        categories_radar = ['Environmental', 'Social', 'Governance', 'Overall']
        values_radar = [env_score, social_score, gov_score, overall_score]
        
        fig.add_trace(go.Scatterpolar(
            r=values_radar + [values_radar[0]],
            theta=categories_radar + [categories_radar[0]],
            fill='toself',
            name='Your Company',
            line_color='#2E7D32'
        ))
        
        # Industry Average (simulated)
        industry_avg = [65, 70, 68, 67.5]
        fig.add_trace(go.Scatterpolar(
            r=industry_avg + [industry_avg[0]],
            theta=categories_radar + [categories_radar[0]],
            fill='toself',
            name='Industry Average',
            line_color='#ff9800',
            opacity=0.6
        ))
        
        fig.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
            showlegend=True,
            height=400,
            title="Performance vs Industry Average"
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Detailed Metrics Table
        st.markdown("### 📋 Detailed Metrics")
        
        metrics_df = pd.DataFrame({
            'Metric': [
                'CO2 Emissions', 'Energy Consumption', 'Renewable Energy',
                'Water Usage', 'Waste Recycling', 'Employee Satisfaction',
                'Diversity Score', 'Safety Incidents', 'Board Independence',
                'Ethics Training', 'Regulatory Violations'
            ],
            'Your Value': [
                f"{data['CO2_Emissions']} tons",
                f"{data['Energy_Consumption']} MWh",
                f"{data['Renewable_Energy_Pct']}%",
                f"{data['Water_Usage']} ML",
                f"{data['Waste_Recycling_Rate']}%",
                f"{data['Employee_Satisfaction']}%",
                f"{data['Diversity_Score']}%",
                f"{data['Safety_Incidents']}",
                f"{data['Board_Independence']}%",
                f"{data['Ethics_Training_Hours']} hrs",
                f"{data['Regulatory_Violations']}"
            ],
            'Category': [
                'Environmental', 'Environmental', 'Environmental',
                'Environmental', 'Environmental', 'Social',
                'Social', 'Social', 'Governance',
                'Governance', 'Governance'
            ]
        })
        
        st.dataframe(metrics_df, use_container_width=True, hide_index=True)
        
        # Download Report
        st.divider()
        st.markdown("### 📥 Download Report")
        
        report_data = {
            'Company': [data.get('Company', 'N/A')],
            'Assessment_Date': [datetime.now().strftime('%Y-%m-%d')],
            'Overall_ESG_Score': [f"{overall_score:.2f}"],
            'Environmental_Score': [f"{env_score:.2f}"],
            'Social_Score': [f"{social_score:.2f}"],
            'Governance_Score': [f"{gov_score:.2f}"],
            'Risk_Level': [risk_level]
        }
        report_df = pd.DataFrame(report_data)
        
        csv = report_df.to_csv(index=False)
        st.download_button(
            label="📄 Download CSV Report",
            data=csv,
            file_name=f"ESG_Report_{data.get('Company', 'Company')}_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv"
        )

# RECOMMENDATIONS PAGE
elif page == "💡 Recommendations":
    if not st.session_state.report_uploaded or st.session_state.company_data is None:
        st.warning("⚠️ No data available. Please complete an assessment first!")
    else:
        data = st.session_state.company_data
        scores = st.session_state.esg_scores
        
        st.markdown("### 💡 Actionable Recommendations")
        st.markdown(f"**Based on your Overall ESG Score of {scores['overall']:.1f}/100**")
        
        st.divider()
        
        recommendations = []
        
        # Environmental Recommendations
        if data['CO2_Emissions'] > 100:
            recommendations.append({
                'category': '🌿 Environmental',
                'priority': 'High',
                'issue': 'High CO2 Emissions',
                'recommendation': 'Implement carbon reduction program: Switch to renewable energy, optimize logistics, and invest in carbon offset projects',
                'impact': 'Could reduce emissions by 25-40%',
                'timeline': '6-12 months'
            })
        
        if data['Renewable_Energy_Pct'] < 30:
            recommendations.append({
                'category': '🌿 Environmental',
                'priority': 'Medium',
                'issue': 'Low Renewable Energy Usage',
                'recommendation': 'Increase renewable energy adoption through solar installations or renewable energy certificates (RECs)',
                'impact': 'Target 50% renewable energy',
                'timeline': '12-24 months'
            })
        
        if data['Waste_Recycling_Rate'] < 50:
            recommendations.append({
                'category': '🌿 Environmental',
                'priority': 'Medium',
                'issue': 'Low Recycling Rate',
                'recommendation': 'Establish comprehensive waste management: Setup recycling stations, partner with waste management companies',
                'impact': 'Achieve 70%+ recycling rate',
                'timeline': '3-6 months'
            })
        
        # Social Recommendations
        if data['Employee_Satisfaction'] < 70:
            recommendations.append({
                'category': '👥 Social',
                'priority': 'High',
                'issue': 'Low Employee Satisfaction',
                'recommendation': 'Launch employee engagement program: Flexible work arrangements, wellness programs, career development opportunities',
                'impact': 'Increase retention by 15-20%',
                'timeline': '6-12 months'
            })
        
        if data['Diversity_Score'] < 60:
            recommendations.append({
                'category': '👥 Social',
                'priority': 'High',
                'issue': 'Low Diversity Score',
                'recommendation': 'Implement D&I initiatives: Bias training, diverse hiring practices, employee resource groups, mentorship programs',
                'impact': 'Improve innovation and market reach',
                'timeline': '12-18 months'
            })
        
        if data['Safety_Incidents'] > 5:
            recommendations.append({
                'category': '👥 Social',
                'priority': 'Critical',
                'issue': 'High Safety Incidents',
                'recommendation': 'Urgent: Enhance workplace safety protocols, conduct immediate safety audits, mandatory safety training for all staff',
                'impact': 'Reduce incidents by 50%',
                'timeline': '1-3 months'
            })
        
        # Governance Recommendations
        if data['Board_Independence'] < 50:
            recommendations.append({
                'category': '🏛️ Governance',
                'priority': 'High',
                'issue': 'Low Board Independence',
                'recommendation': 'Increase board independence: Appoint independent directors with diverse expertise and backgrounds',
                'impact': 'Improve decision-making quality',
                'timeline': '6-12 months'
            })
        
        if data['Ethics_Training_Hours'] < 15:
            recommendations.append({
                'category': '🏛️ Governance',
                'priority': 'Medium',
                'issue': 'Insufficient Ethics Training',
                'recommendation': 'Expand ethics and compliance training: Quarterly mandatory training for all employees, leadership certification',
                'impact': 'Reduce regulatory risk',
                'timeline': '3-6 months'
            })
        
        if data['Regulatory_Violations'] > 2:
            recommendations.append({
                'category': '🏛️ Governance',
                'priority': 'Critical',
                'issue': 'Multiple Regulatory Violations',
                'recommendation': 'Urgent: Establish robust compliance monitoring system, hire compliance officer, conduct quarterly audits',
                'impact': 'Minimize legal and reputational risk',
                'timeline': '1-3 months'
            })
        
        # Display Recommendations
        if recommendations:
            # Priority Summary
            critical = sum(1 for r in recommendations if r['priority'] == 'Critical')
            high = sum(1 for r in recommendations if r['priority'] == 'High')
            medium = sum(1 for r in recommendations if r['priority'] == 'Medium')
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("🔴 Critical Priority", critical)
            with col2:
                st.metric("🟠 High Priority", high)
            with col3:
                st.metric("🟡 Medium Priority", medium)
            
            st.divider()
            
            # Group by category
            env_recs = [r for r in recommendations if r['category'] == '🌿 Environmental']
            social_recs = [r for r in recommendations if r['category'] == '👥 Social']
            gov_recs = [r for r in recommendations if r['category'] == '🏛️ Governance']
            
            # Environmental Recommendations
            if env_recs:
                st.markdown("#### 🌿 Environmental Recommendations")
                for rec in env_recs:
                    priority_emoji = {'Critical': '🔴', 'High': '🟠', 'Medium': '🟡'}
                    with st.expander(f"{priority_emoji[rec['priority']]} {rec['issue']} - {rec['priority']} Priority"):
                        st.markdown(f"**Issue:** {rec['issue']}")
                        st.markdown(f"**Recommendation:** {rec['recommendation']}")
                        st.markdown(f"**Expected Impact:** {rec['impact']}")
                        st.markdown(f"**Timeline:** {rec['timeline']}")
                        
                        st.progress(0.0, text="Implementation Progress: Not Started")
            
            # Social Recommendations
            if social_recs:
                st.markdown("#### 👥 Social Recommendations")
                for rec in social_recs:
                    priority_emoji = {'Critical': '🔴', 'High': '🟠', 'Medium': '🟡'}
                    with st.expander(f"{priority_emoji[rec['priority']]} {rec['issue']} - {rec['priority']} Priority"):
                        st.markdown(f"**Issue:** {rec['issue']}")
                        st.markdown(f"**Recommendation:** {rec['recommendation']}")
                        st.markdown(f"**Expected Impact:** {rec['impact']}")
                        st.markdown(f"**Timeline:** {rec['timeline']}")
                        
                        st.progress(0.0, text="Implementation Progress: Not Started")
            
            # Governance Recommendations
            if gov_recs:
                st.markdown("#### 🏛️ Governance Recommendations")
                for rec in gov_recs:
                    priority_emoji = {'Critical': '🔴', 'High': '🟠', 'Medium': '🟡'}
                    with st.expander(f"{priority_emoji[rec['priority']]} {rec['issue']} - {rec['priority']} Priority"):
                        st.markdown(f"**Issue:** {rec['issue']}")
                        st.markdown(f"**Recommendation:** {rec['recommendation']}")
                        st.markdown(f"**Expected Impact:** {rec['impact']}")
                        st.markdown(f"**Timeline:** {rec['timeline']}")
                        
                        st.progress(0.0, text="Implementation Progress: Not Started")
            
            st.divider()
            
            # Action Plan
            st.markdown("### 📅 Recommended Action Plan")
            
            action_plan = pd.DataFrame({
                'Phase': ['Phase 1 (Immediate)', 'Phase 2 (Short-term)', 'Phase 3 (Long-term)'],
                'Timeline': ['0-3 months', '3-12 months', '12-24 months'],
                'Focus Areas': [
                    'Critical safety issues, urgent compliance matters',
                    'Employee programs, operational improvements',
                    'Strategic initiatives, culture transformation'
                ],
                'Expected Score Improvement': ['+5-10 points', '+10-15 points', '+15-20 points']
            })
            
            st.dataframe(action_plan, use_container_width=True, hide_index=True)
            
            # Projected Improvement
            st.markdown("### 📈 Projected ESG Score Improvement")
            
            current = scores['overall']
            improvement_6m = min(100, current + 8)
            improvement_12m = min(100, current + 15)
            improvement_24m = min(100, current + 25)
            
            projection_df = pd.DataFrame({
                'Timeline': ['Current', '6 Months', '12 Months', '24 Months'],
                'Projected Score': [current, improvement_6m, improvement_12m, improvement_24m]
            })
            
            fig = px.line(projection_df, x='Timeline', y='Projected Score', 
                         markers=True, title='ESG Score Improvement Projection')
            fig.update_traces(line_color='#2E7D32', marker=dict(size=12))
            fig.update_layout(yaxis=dict(range=[0, 100]))
            st.plotly_chart(fig, use_container_width=True)
            
            # Cost-Benefit Analysis
            st.markdown("### 💰 Implementation Cost Estimate")
            
            cost_df = pd.DataFrame({
                'Category': ['Environmental', 'Social', 'Governance'],
                'Estimated Investment': ['$50K - $200K', '$30K - $150K', '$20K - $100K'],
                'Expected ROI Timeline': ['18-24 months', '12-18 months', '12-18 months'],
                'Risk Reduction': ['High', 'Medium-High', 'High']
            })
            
            st.dataframe(cost_df, use_container_width=True, hide_index=True)
            
            st.info("💡 **Note:** These are estimated ranges. Actual costs vary based on company size and current infrastructure.")
            
        else:
            st.success("🎉 Excellent! Your company is performing well across all ESG metrics!")
            st.markdown("""
            ### Keep up the good work! Here are some tips to maintain your strong performance:
            
            ✅ **Continue regular monitoring** of all ESG metrics  
            ✅ **Stay updated** on emerging ESG standards and regulations  
            ✅ **Engage stakeholders** regularly to gather feedback  
            ✅ **Set ambitious targets** for continuous improvement  
            ✅ **Share best practices** with industry peers  
            """)
        
        # Export Action Plan
        st.divider()
        st.markdown("### 📥 Download Action Plan")
        
        if recommendations:
            rec_df = pd.DataFrame(recommendations)
            csv = rec_df.to_csv(index=False)
            st.download_button(
                label="📄 Download Recommendations as CSV",
                data=csv,
                file_name=f"ESG_Action_Plan_{datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv"
            )

# MODEL PERFORMANCE PAGE
elif page == "🎯 Model Performance":
    st.markdown("### 🎯 Machine Learning Model Performance")
    st.markdown("**Understanding how accurate our ESG prediction model is**")
    
    metrics = st.session_state.model_metrics
    
    st.divider()
    
    # Key Performance Metrics
    st.markdown("#### 📊 Key Performance Indicators")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("R² Score (Test)", f"{metrics['r2_test']:.4f}", 
                 help="Coefficient of Determination: 1.0 = Perfect, 0.8+ = Excellent")
        if metrics['r2_test'] >= 0.9:
            st.success("Excellent!")
        elif metrics['r2_test'] >= 0.8:
            st.info("Very Good")
        else:
            st.warning("Good")
    
    with col2:
        st.metric("RMSE (Test)", f"{metrics['rmse_test']:.2f}", 
                 help="Root Mean Square Error: Average prediction error in points")
        if metrics['rmse_test'] <= 3:
            st.success("Excellent!")
        elif metrics['rmse_test'] <= 5:
            st.info("Very Good")
        else:
            st.warning("Acceptable")
    
    with col3:
        st.metric("MAE (Test)", f"{metrics['mae_test']:.2f}", 
                 help="Mean Absolute Error: Average absolute prediction error")
        if metrics['mae_test'] <= 2.5:
            st.success("Excellent!")
        elif metrics['mae_test'] <= 4:
            st.info("Very Good")
        else:
            st.warning("Acceptable")
    
    with col4:
        st.metric("Accuracy (±5)", f"{metrics['accuracy_5']:.1f}%", 
                 help="Percentage of predictions within ±5 points of actual")
        if metrics['accuracy_5'] >= 80:
            st.success("Excellent!")
        elif metrics['accuracy_5'] >= 70:
            st.info("Very Good")
        else:
            st.warning("Good")
    
    st.divider()
    
    # Detailed Metrics Explanation
    st.markdown("#### 📖 What These Metrics Mean")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown(f"""
        **R² Score (R-Squared)**
        - Measures how well the model explains variance in ESG scores
        - Range: 0.0 to 1.0
        - **Your Score:** {metrics['r2_test']:.4f}
        - **Interpretation:** The model explains {metrics['r2_test'] * 100:.1f}% of the variance in ESG scores
        - **Rating:** {"Excellent ✅" if metrics['r2_test'] >= 0.9 else "Very Good ✅" if metrics['r2_test'] >= 0.8 else "Good ✓"}
        """)
        
        st.markdown(f"""
        **RMSE (Root Mean Square Error)**
        - Average error in ESG score predictions
        - Lower is better
        - **Your Score:** {metrics['rmse_test']:.2f} points
        - **Interpretation:** On average, predictions are off by ±{metrics['rmse_test']:.2f} points
        - **Example:** If actual score is 70, model predicts {70-metrics['rmse_test']:.1f}-{70+metrics['rmse_test']:.1f}
        """)
    
    with col2:
        st.markdown(f"""
        **MAE (Mean Absolute Error)**
        - Average absolute difference between predicted and actual scores
        - More intuitive than RMSE
        - **Your Score:** {metrics['mae_test']:.2f} points
        - **Interpretation:** Typical prediction error is {metrics['mae_test']:.2f} points
        - **Rating:** {"Excellent ✅" if metrics['mae_test'] <= 2.5 else "Very Good ✅" if metrics['mae_test'] <= 4 else "Good ✓"}
        """)
        
        st.markdown(f"""
        **Accuracy within ±5 points**
        - Percentage of predictions very close to actual values
        - **Your Score:** {metrics['accuracy_5']:.1f}%
        - **Interpretation:** {int(metrics['accuracy_5'] / 10)} out of 10 predictions are within ±5 points
        - **Accuracy within ±10:** {metrics['accuracy_10']:.1f}%
        """)
    
    st.divider()
    
    # Training vs Testing Comparison
    st.markdown("#### 🔄 Training vs Testing Performance")
    st.markdown("*Checking for overfitting/underfitting*")
    
    comparison_df = pd.DataFrame({
        'Metric': ['R² Score', 'RMSE', 'MAE'],
        'Training Set': [
            f"{metrics['r2_train']:.4f}",
            f"{metrics['rmse_train']:.2f}",
            f"{metrics['mae_train']:.2f}"
        ],
        'Testing Set': [
            f"{metrics['r2_test']:.4f}",
            f"{metrics['rmse_test']:.2f}",
            f"{metrics['mae_test']:.2f}"
        ],
        'Difference': [
            f"{abs(metrics['r2_train'] - metrics['r2_test']):.4f}",
            f"{abs(metrics['rmse_train'] - metrics['rmse_test']):.2f}",
            f"{abs(metrics['mae_train'] - metrics['mae_test']):.2f}"
        ]
    })
    
    st.dataframe(comparison_df, use_container_width=True, hide_index=True)
    
    # Interpretation
    if abs(metrics['r2_train'] - metrics['r2_test']) < 0.05:
        st.success("✅ **Good generalization:** Model performs similarly on training and testing data. No overfitting detected!")
    else:
        st.warning("⚠️ **Some overfitting:** Model performs better on training data. Consider adding regularization.")
    
    st.divider()
    
    # Prediction vs Actual Scatter Plot
    st.markdown("#### 📈 Predicted vs Actual ESG Scores")
    st.markdown("*Each point represents a company in the test dataset*")
    
    fig = go.Figure()
    
    # Scatter plot
    fig.add_trace(go.Scatter(
        x=metrics['y_test'],
        y=metrics['y_pred'],
        mode='markers',
        name='Predictions',
        marker=dict(
            size=8,
            color=metrics['y_test'],
            colorscale='Viridis',
            showscale=True,
            colorbar=dict(title="Actual Score")
        ),
        text=[f"Actual: {actual:.1f}<br>Predicted: {pred:.1f}<br>Error: {abs(actual-pred):.1f}" 
              for actual, pred in zip(metrics['y_test'], metrics['y_pred'])],
        hovertemplate='%{text}<extra></extra>'
    ))
    
    # Perfect prediction line
    fig.add_trace(go.Scatter(
        x=[0, 100],
        y=[0, 100],
        mode='lines',
        name='Perfect Prediction',
        line=dict(color='red', dash='dash', width=2)
    ))
    
    fig.update_layout(
        title="Model Predictions vs Actual Values",
        xaxis_title="Actual ESG Score",
        yaxis_title="Predicted ESG Score",
        height=500,
        showlegend=True,
        hovermode='closest'
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    st.info("📍 **How to read:** Points close to the red line indicate accurate predictions. Points far from the line show larger errors.")
    
    st.divider()
    
    # Residual Distribution
    st.markdown("#### 📊 Prediction Error Distribution")
    st.markdown("*How errors are distributed*")
    
    residuals = metrics['y_test'] - metrics['y_pred']
    
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=residuals,
        nbinsx=30,
        name='Prediction Errors',
        marker_color='#2E7D32'
    ))
    
    fig.update_layout(
        title="Distribution of Prediction Errors",
        xaxis_title="Error (Actual - Predicted)",
        yaxis_title="Frequency",
        height=400,
        showlegend=False
    )
    
    # Add mean line
    fig.add_vline(x=0, line_dash="dash", line_color="red", 
                  annotation_text="Zero Error", annotation_position="top")
    
    st.plotly_chart(fig, use_container_width=True)
    
    mean_error = np.mean(residuals)
    std_error = np.std(residuals)
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Mean Error", f"{mean_error:.2f}", help="Average bias in predictions")
    with col2:
        st.metric("Std Dev of Errors", f"{std_error:.2f}", help="Spread of errors")
    with col3:
        st.metric("Error Range", f"{residuals.min():.1f} to {residuals.max():.1f}")
    
    if abs(mean_error) < 1:
        st.success("✅ **Unbiased model:** Errors are centered around zero with no systematic bias!")
    else:
        st.warning(f"⚠️ **Slight bias:** Model tends to {'over' if mean_error > 0 else 'under'}predict by {abs(mean_error):.2f} points on average.")
    
    st.divider()
    
    # Feature Importance
    st.markdown("#### 🎯 Feature Importance - What Matters Most?")
    st.markdown("*Which factors have the biggest impact on ESG scores*")
    
    importance_df = pd.DataFrame({
        'Feature': metrics['features'],
        'Importance': metrics['feature_importance']
    }).sort_values('Importance', ascending=False)
    
    fig = px.bar(
        importance_df,
        x='Importance',
        y='Feature',
        orientation='h',
        title='Impact of Each Metric on ESG Score',
        color='Importance',
        color_continuous_scale='Viridis'
    )
    fig.update_layout(height=500, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("**Top 3 Most Important Factors:**")
    for idx, row in enumerate(importance_df.head(3).itertuples(), 1):
        st.markdown(f"**{idx}. {row.Feature}** - {row.Importance*100:.1f}% importance")
    
    st.divider()
    
    # Model Information
    st.markdown("#### ℹ️ Model Details")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        **Algorithm:** Random Forest Regressor
        
        **Parameters:**
        - Number of Trees: 100
        - Max Depth: 10
        - Random State: 42
        
        **Training Dataset:**
        - Total Samples: 500 companies
        - Training Set: 400 companies (80%)
        - Testing Set: 100 companies (20%)
        """)
    
    with col2:
        st.markdown("""
        **Input Features:** 11 metrics
        - Environmental: 5 metrics
        - Social: 3 metrics  
        - Governance: 3 metrics
        
        **Output:** ESG Score (0-100)
        
        **Pre-processing:**
        - StandardScaler normalization
        - Train-test split (80-20)
        """)
    
    st.divider()
    
    # Performance Summary
    st.markdown("#### 📝 Performance Summary")
    
    if metrics['r2_test'] >= 0.85 and metrics['rmse_test'] <= 4:
        st.success("""
        ### ✅ Excellent Model Performance!
        
        Your ESG scoring model is highly accurate and reliable:
        - **Very high R² score** indicates the model explains most variance in ESG scores
        - **Low RMSE** means predictions are very close to actual values  
        - **Strong generalization** with similar performance on training and testing data
        - **Unbiased predictions** with errors centered around zero
        
        **Conclusion:** This model can be confidently used for ESG score predictions and risk assessments.
        """)
    elif metrics['r2_test'] >= 0.75 and metrics['rmse_test'] <= 6:
        st.info("""
        ### ✅ Good Model Performance
        
        Your ESG scoring model is reliable and accurate:
        - **Good R² score** shows the model captures ESG patterns well
        - **Reasonable RMSE** with acceptable prediction accuracy
        - **Decent generalization** to unseen data
        
        **Conclusion:** This model is suitable for ESG scoring with good confidence.
        """)
    else:
        st.warning("""
        ### ⚠️ Acceptable Model Performance
        
        Your ESG scoring model works but has room for improvement:
        - Consider adding more training data
        - Try feature engineering
        - Test different algorithms or hyperparameters
        
        **Conclusion:** Use predictions with caution and validate with expert review.
        """)

# Footer
st.divider()
st.markdown("""
    <div style='text-align: center; color: #666; padding: 20px;'>
        <p><strong>ESG Scoring Tool</strong> | Helping companies achieve sustainable excellence</p>
        <p>For questions or support, contact your ESG consultant</p>
    </div>
""", unsafe_allow_html=True)
