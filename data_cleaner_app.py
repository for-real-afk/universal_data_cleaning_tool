import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, accuracy_score, r2_score
import io

# Page configuration
st.set_page_config(
    page_title="Universal Data Cleaner",
    page_icon="🧹",
    layout="wide"
)

# Initialize session state
if 'df' not in st.session_state:
    st.session_state.df = None
if 'cleaned_df' not in st.session_state:
    st.session_state.cleaned_df = None
if 'target_column' not in st.session_state:
    st.session_state.target_column = None

# Helper Functions
def detect_feature_type(series):
    """Detect if a feature is Categorical, Numerical, or Date"""
    if pd.api.types.is_numeric_dtype(series):
        return "Numerical"
    elif pd.api.types.is_datetime64_any_dtype(series):
        return "Date"
    else:
        return "Categorical"

def get_dataset_overview(df):
    """Generate dataset overview statistics"""
    overview = []
    for col in df.columns:
        missing_pct = (df[col].isnull().sum() / len(df)) * 100
        unique_vals = df[col].nunique()
        feature_type = detect_feature_type(df[col])
        
        overview.append({
            'Feature Name': col,
            'Data Type': str(df[col].dtype),
            'Missing Values (%)': f"{missing_pct:.2f}%",
            'Unique Values': unique_vals,
            'Detected Type': feature_type
        })
    
    return pd.DataFrame(overview)

def detect_outliers_iqr(series):
    """Detect outliers using IQR method"""
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    outliers = ((series < lower_bound) | (series > upper_bound)).sum()
    return outliers, lower_bound, upper_bound

def cap_outliers(series, lower_bound, upper_bound):
    """Cap outliers to the IQR bounds"""
    return series.clip(lower=lower_bound, upper=upper_bound)

# Main App
st.title("🧹 Universal Data Cleaning & Preparation Utility")
st.markdown("---")

# Create tabs for different stages
tab1, tab2, tab3 = st.tabs(["📁 Stage 1: Data Ingestion", "🔧 Stage 2: Data Cleaning", "🤖 Stage 3: Model Simulation"])

# ==================== STAGE 1: DATA INGESTION ====================
with tab1:
    st.header("Data Ingestion & Overview")
    
    uploaded_file = st.file_uploader("Upload your CSV file", type=['csv'])
    
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            st.session_state.df = df.copy()
            st.session_state.cleaned_df = df.copy()
            
            st.success(f"✅ File uploaded successfully! Shape: {df.shape}")
            
            # Display first few rows
            st.subheader("Data Preview")
            st.dataframe(df.head(10), width='stretch')
            
            # Dataset Overview
            st.subheader("Dataset Overview")
            overview_df = get_dataset_overview(df)
            st.dataframe(overview_df, width='stretch')
            
            # Target Variable Selection
            st.subheader("Target Variable Selection")
            target_col = st.selectbox(
                "Select the target variable for modeling:",
                options=['None'] + list(df.columns),
                key='target_selector'
            )
            
            if target_col != 'None':
                st.session_state.target_column = target_col
                st.info(f"🎯 Target variable set to: **{target_col}**")
            
        except Exception as e:
            st.error(f"Error loading file: {str(e)}")
    else:
        st.info("👆 Please upload a CSV file to begin")

# ==================== STAGE 2: DATA CLEANING ====================
with tab2:
    st.header("Automatic Data Cleaning & Preprocessing")
    
    if st.session_state.df is not None:
        df = st.session_state.df.copy()
        cleaned_df = df.copy()
        
        # Sidebar for cleaning options
        with st.sidebar:
            st.header("🔧 Cleaning Options")
            st.markdown("---")
            
            # Missing Data Section
            st.subheader("Missing Data Handling")
            
            # Get columns with missing values
            missing_cols = df.columns[df.isnull().any()].tolist()
            
            if missing_cols:
                st.write(f"**Columns with missing data:** {len(missing_cols)}")
                
                numerical_missing = [col for col in missing_cols if detect_feature_type(df[col]) == "Numerical"]
                categorical_missing = [col for col in missing_cols if detect_feature_type(df[col]) == "Categorical"]
                
                # Numerical imputation
                if numerical_missing:
                    st.write("**Numerical Columns:**")
                    num_strategy = st.selectbox(
                        "Imputation strategy:",
                        options=['Mean', 'Median', 'Drop Rows'],
                        key='num_impute'
                    )
                    
                    for col in numerical_missing:
                        if num_strategy == 'Mean':
                            cleaned_df[col] = cleaned_df[col].fillna(cleaned_df[col].mean())
                        elif num_strategy == 'Median':
                            cleaned_df[col] = cleaned_df[col].fillna(cleaned_df[col].median())
                        elif num_strategy == 'Drop Rows':
                            cleaned_df = cleaned_df.dropna(subset=[col])
                
                # Categorical imputation
                if categorical_missing:
                    st.write("**Categorical Columns:**")
                    cat_strategy = st.selectbox(
                        "Imputation strategy:",
                        options=['Mode', 'Custom Placeholder'],
                        key='cat_impute'
                    )
                    
                    for col in categorical_missing:
                        if cat_strategy == 'Mode':
                            mode_val = cleaned_df[col].mode()
                            if len(mode_val) > 0:
                                cleaned_df[col] = cleaned_df[col].fillna(mode_val[0])
                        elif cat_strategy == 'Custom Placeholder':
                            cleaned_df[col] = cleaned_df[col].fillna('Missing')
            else:
                st.success("✅ No missing values detected!")
            
            st.markdown("---")
            
            # Outlier Detection Section
            st.subheader("Outlier Treatment")
            numerical_cols = [col for col in df.columns if detect_feature_type(df[col]) == "Numerical"]
            
            if numerical_cols:
                treat_outliers = st.checkbox("Detect and cap outliers (IQR method)", value=False)
                
                if treat_outliers:
                    outlier_cols = st.multiselect(
                        "Select columns for outlier treatment:",
                        options=numerical_cols,
                        default=[]
                    )
            else:
                treat_outliers = False
                outlier_cols = []
            
            st.markdown("---")
            
            # Encoding Section
            st.subheader("Categorical Encoding")
            categorical_cols = [col for col in df.columns if detect_feature_type(df[col]) == "Categorical"]
            
            if categorical_cols:
                encode_cols = st.multiselect(
                    "Select columns for one-hot encoding:",
                    options=categorical_cols,
                    default=[]
                )
            else:
                encode_cols = []
            
            st.markdown("---")
            apply_cleaning = st.button("🚀 Apply Cleaning", type="primary", width='stretch')
        
        # Main content area
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Original Data Summary")
            st.write(f"**Shape:** {df.shape}")
            st.write(f"**Missing Values:** {df.isnull().sum().sum()}")
            st.write(f"**Duplicates:** {df.duplicated().sum()}")
        
        with col2:
            st.subheader("Cleaning Status")
            if missing_cols:
                st.write(f"📋 Columns with missing data: {len(missing_cols)}")
            else:
                st.write("✅ No missing values")
            
            if numerical_cols:
                st.write(f"📊 Numerical columns: {len(numerical_cols)}")
            if categorical_cols:
                st.write(f"📝 Categorical columns: {len(categorical_cols)}")
        
        # Apply cleaning operations
        if apply_cleaning:
            with st.spinner("Applying cleaning operations..."):
                
                # Outlier treatment
                if treat_outliers and outlier_cols:
                    st.subheader("🔍 Outlier Detection Results")
                    outlier_summary = []
                    
                    for col in outlier_cols:
                        outliers_count, lower, upper = detect_outliers_iqr(cleaned_df[col])
                        outlier_summary.append({
                            'Column': col,
                            'Outliers Detected': outliers_count,
                            'Lower Bound': f"{lower:.2f}",
                            'Upper Bound': f"{upper:.2f}"
                        })
                        cleaned_df[col] = cap_outliers(cleaned_df[col], lower, upper)
                    
                    st.dataframe(pd.DataFrame(outlier_summary), width='stretch')
                    st.success(f"✅ Outliers capped in {len(outlier_cols)} columns")
                
                # One-hot encoding
                if encode_cols:
                    st.subheader("🔤 Encoding Results")
                    original_shape = cleaned_df.shape
                    cleaned_df = pd.get_dummies(cleaned_df, columns=encode_cols, drop_first=True)
                    st.success(f"✅ Encoded {len(encode_cols)} columns. Shape changed from {original_shape} to {cleaned_df.shape}")
                
                # Store cleaned data
                st.session_state.cleaned_df = cleaned_df
                
                st.success("🎉 All cleaning operations completed!")
                
                # Display cleaned data preview
                st.subheader("Cleaned Data Preview")
                st.dataframe(cleaned_df.head(10), width='stretch')
                
                # Download cleaned data
                csv = cleaned_df.to_csv(index=False)
                st.download_button(
                    label="📥 Download Cleaned Dataset",
                    data=csv,
                    file_name="cleaned_data.csv",
                    mime="text/csv",
                    width='stretch'
                )
    else:
        st.warning("⚠️ Please upload a dataset in Stage 1 first")

# ==================== STAGE 3: MODEL SIMULATION ====================
with tab3:
    st.header("Model Simulation")
    
    if st.session_state.cleaned_df is not None and st.session_state.target_column is not None:
        cleaned_df = st.session_state.cleaned_df
        target_col = st.session_state.target_column
        
        st.subheader("Final Data Preview")
        st.write(f"**Cleaned Dataset Shape:** {cleaned_df.shape}")
        st.dataframe(cleaned_df.head(), width='stretch')
        
        st.markdown("---")
        
        # Check if target column still exists after cleaning
        if target_col not in cleaned_df.columns:
            st.error(f"❌ Target column '{target_col}' not found in cleaned dataset. It may have been encoded.")
            # Try to find encoded columns
            possible_encoded = [col for col in cleaned_df.columns if col.startswith(target_col + '_')]
            if possible_encoded:
                st.info(f"Found encoded versions: {', '.join(possible_encoded)}")
        else:
            # Model selection
            st.subheader("🤖 Algorithm Selection")
            
            target_type = detect_feature_type(cleaned_df[target_col])
            
            if target_type == "Numerical":
                model_type = st.selectbox(
                    "Select Model Type:",
                    options=['Linear Regression']
                )
            else:
                # For categorical targets, try to convert to numeric if possible
                if cleaned_df[target_col].nunique() <= 10:
                    model_type = st.selectbox(
                        "Select Model Type:",
                        options=['Logistic Regression (Classification)']
                    )
                else:
                    st.warning("Target has too many unique values for simple classification")
                    model_type = None
            
            if model_type and st.button("🚀 Run Model Simulation", type="primary"):
                with st.spinner("Training model..."):
                    try:
                        # Prepare data
                        X = cleaned_df.drop(columns=[target_col])
                        y = cleaned_df[target_col]
                        
                        # Keep only numerical features for simplicity
                        numerical_features = X.select_dtypes(include=[np.number]).columns
                        X = X[numerical_features]
                        
                        if X.shape[1] == 0:
                            st.error("❌ No numerical features available for modeling")
                        else:
                            # Handle any remaining missing values
                            X = X.fillna(X.mean())
                            
                            # Split data
                            X_train, X_test, y_train, y_test = train_test_split(
                                X, y, test_size=0.2, random_state=42
                            )
                            
                            # Train model
                            if model_type == 'Linear Regression':
                                model = LinearRegression()
                                model.fit(X_train, y_train)
                                y_pred = model.predict(X_test)
                                
                                # Metrics
                                mse = mean_squared_error(y_test, y_pred)
                                r2 = r2_score(y_test, y_pred)
                                
                                st.success("✅ Model training completed!")
                                
                                col1, col2, col3 = st.columns(3)
                                with col1:
                                    st.metric("Training Samples", len(X_train))
                                with col2:
                                    st.metric("Test Samples", len(X_test))
                                with col3:
                                    st.metric("Features Used", X.shape[1])
                                
                                st.subheader("📊 Model Performance")
                                col1, col2 = st.columns(2)
                                with col1:
                                    st.metric("Mean Squared Error", f"{mse:.4f}")
                                with col2:
                                    st.metric("R² Score", f"{r2:.4f}")
                                
                            elif model_type == 'Logistic Regression (Classification)':
                                # Encode target if necessary
                                if y.dtype == 'object':
                                    y = pd.Categorical(y).codes
                                    y_train = pd.Categorical(y_train).codes
                                    y_test = pd.Categorical(y_test).codes
                                
                                model = LogisticRegression(max_iter=1000)
                                model.fit(X_train, y_train)
                                y_pred = model.predict(X_test)
                                
                                # Metrics
                                accuracy = accuracy_score(y_test, y_pred)
                                
                                st.success("✅ Model training completed!")
                                
                                col1, col2, col3 = st.columns(3)
                                with col1:
                                    st.metric("Training Samples", len(X_train))
                                with col2:
                                    st.metric("Test Samples", len(X_test))
                                with col3:
                                    st.metric("Features Used", X.shape[1])
                                
                                st.subheader("📊 Model Performance")
                                st.metric("Accuracy Score", f"{accuracy:.4f}")
                            
                            # Feature importance (for linear regression)
                            if hasattr(model, 'coef_'):
                                st.subheader("🎯 Feature Importance")
                                importance_df = pd.DataFrame({
                                    'Feature': X.columns,
                                    'Coefficient': model.coef_ if len(model.coef_.shape) == 1 else model.coef_[0]
                                }).sort_values('Coefficient', key=abs, ascending=False)
                                st.dataframe(importance_df, width='stretch')
                            
                    except Exception as e:
                        st.error(f"❌ Error during model training: {str(e)}")
    
    elif st.session_state.cleaned_df is None:
        st.warning("⚠️ Please upload and clean a dataset first")
    else:
        st.warning("⚠️ Please select a target variable in Stage 1")

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center'>
        <p>🧹 Universal Data Cleaner | Built with Streamlit</p>
    </div>
    """,
    unsafe_allow_html=True
)