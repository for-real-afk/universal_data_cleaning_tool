# 🧹 Universal Data Cleaning & Preparation Utility

A comprehensive, portable Streamlit application for automatic data cleaning and preprocessing. This single-file utility makes data preparation accessible and efficient for data scientists, analysts, and ML practitioners.

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![Streamlit](https://img.shields.io/badge/streamlit-1.28+-red.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

## 🌟 Features

### 📁 Stage 1: Data Ingestion & Overview
- **CSV File Upload**: Simple drag-and-drop interface for uploading datasets
- **Data Preview**: View the first 10 rows of your dataset instantly
- **Comprehensive Statistics**: Automatic analysis showing:
  - Feature names and data types
  - Missing value percentages
  - Unique value counts
  - Detected feature types (Numerical, Categorical, Date)
- **Target Variable Selection**: Easy selection of your target column for modeling

### 🔧 Stage 2: Data Cleaning & Preprocessing
- **Missing Data Imputation**:
  - **Numerical columns**: Mean, Median, or Drop Rows
  - **Categorical columns**: Mode or Custom Placeholder ('Missing')
- **Outlier Detection & Treatment**:
  - IQR (Interquartile Range) method for outlier detection
  - Automatic capping to upper/lower bounds
  - Detailed outlier summary with statistics
- **Categorical Encoding**:
  - One-hot encoding for selected categorical features
  - Automatic feature expansion tracking
- **Data Export**: Download cleaned dataset as CSV

### 🤖 Stage 3: Model Simulation
- **Automatic Model Selection**: 
  - Linear Regression for numerical targets
  - Logistic Regression for categorical targets
- **Train/Test Split**: Automatic 80/20 data splitting
- **Performance Metrics**:
  - Mean Squared Error (MSE) and R² Score for regression
  - Accuracy Score for classification
- **Feature Importance**: Visualization of feature coefficients

## 🚀 Quick Start

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Installation

1. **Clone the repository**:
```bash
git clone https://github.com/yourusername/data-cleaner-app.git
cd data-cleaner-app
```

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

3. **Run the application**:
```bash
streamlit run data_cleaner_app.py
```

4. **Open your browser**: The app will automatically open at `http://localhost:8501`

## 📊 Usage Guide

### Step 1: Upload Your Data
1. Navigate to the **"Data Ingestion"** tab
2. Click the file uploader and select your CSV file
3. Review the data preview and statistics
4. Select your target variable from the dropdown

### Step 2: Clean Your Data
1. Switch to the **"Data Cleaning"** tab
2. Configure cleaning options in the sidebar:
   - Choose imputation strategies for missing data
   - Select columns for outlier treatment
   - Choose categorical columns to encode
3. Click **"Apply Cleaning"** to process your data
4. Review the cleaned data preview
5. Download the cleaned dataset if needed

### Step 3: Run Model Simulation
1. Navigate to the **"Model Simulation"** tab
2. Review your cleaned data
3. Select your preferred algorithm
4. Click **"Run Model Simulation"**
5. Analyze the performance metrics and feature importance

## 📁 Project Structure

```
data-cleaner-app/
│
├── data_cleaner_app.py    # Main application file
├── requirements.txt        # Python dependencies
├── README.md              # Project documentation
└── .gitignore            # Git ignore file
```

## 🛠️ Technologies Used

- **[Streamlit](https://streamlit.io/)**: Web application framework
- **[Pandas](https://pandas.pydata.org/)**: Data manipulation and analysis
- **[NumPy](https://numpy.org/)**: Numerical computing
- **[Scikit-learn](https://scikit-learn.org/)**: Machine learning algorithms and preprocessing

## 📋 Requirements

- streamlit>=1.28.0
- pandas>=2.0.0
- numpy>=1.24.0
- scikit-learn>=1.3.0

See `requirements.txt` for detailed version information.

## 🎯 Use Cases

- **Data Scientists**: Quick data exploration and preprocessing for ML projects
- **Data Analysts**: Clean and prepare data for analysis and visualization
- **Students**: Learn data cleaning techniques with an interactive interface
- **Business Analysts**: Prepare datasets for reporting and insights
- **Researchers**: Standardize data preprocessing workflows

## 🔄 Workflow Example

```python
# Example workflow
1. Upload: customer_data.csv (1000 rows, 15 columns)
2. Clean:
   - Impute missing ages with median
   - Cap outliers in income using IQR
   - One-hot encode categorical features (gender, region)
3. Model:
   - Target: purchase_amount (numerical)
   - Algorithm: Linear Regression
   - Result: R² Score = 0.82, MSE = 145.32
4. Export: customer_data_cleaned.csv
```

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes:

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🐛 Known Issues

- Large datasets (>100MB) may take longer to process
- Some complex categorical encodings might increase memory usage
- Date feature detection is basic and may need manual adjustment

## 🔮 Future Enhancements

- [ ] Support for additional file formats (Excel, JSON, Parquet)
- [ ] Advanced feature engineering options
- [ ] More sophisticated outlier detection methods
- [ ] Custom imputation strategies
- [ ] Data visualization dashboard
- [ ] Automated feature selection
- [ ] Support for time series data
- [ ] Export preprocessing pipeline as Python script

## 📞 Support

For issues, questions, or suggestions:
- Open an issue on [GitHub Issues](https://github.com/yourusername/data-cleaner-app/issues)
- Contact: ironman.primus@gmail.com

## 🙏 Acknowledgments

- Built with [Streamlit](https://streamlit.io/)
- Inspired by the data science community's need for quick, reliable data cleaning tools
- Thanks to all contributors and users for their feedback

## 📊 Screenshots

### Data Ingestion
![Data Ingestion](screenshots/stage1.png)

### Data Cleaning
![Data Cleaning](screenshots/stage2.png)

### Model Simulation
![Model Simulation](screenshots/stage3.png)

---

**Made with ❤️ for the Data Science Community**

*If you find this tool useful, please consider giving it a ⭐ on GitHub!*