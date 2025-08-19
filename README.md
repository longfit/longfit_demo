# CA2 Dataset Analysis with scikit-learn

This project provides a comprehensive data analysis pipeline for the CA2_dataset.csv using Python and scikit-learn.

## Setup Instructions

1. **Upload your dataset**: Place your `CA2_dataset.csv` file in the current directory.

2. **Install dependencies**: Run the following command to install all required packages:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the analysis**: Execute the main analysis script:
   ```bash
   python data_analysis.py
   ```

## What the script does

The `data_analysis.py` script performs the following analysis:

### 1. Data Loading and Exploration
- Loads the CSV file
- Displays basic information about the dataset
- Shows data types, missing values, and basic statistics

### 2. Data Visualization
- Creates histograms for numerical variables
- Generates correlation matrix heatmap
- Produces box plots for outlier detection
- Saves all plots as PNG files

### 3. Data Preprocessing
- Handles missing values (median for numerical, mode for categorical)
- Encodes categorical variables using Label Encoding
- Prepares data for machine learning

### 4. Machine Learning Analysis
- **K-means Clustering**: Groups similar data points
- **Principal Component Analysis (PCA)**: Reduces dimensionality and identifies patterns

## Generated Output Files

After running the script, you'll get:
- `data_distributions.png` - Histograms of numerical variables
- `correlation_matrix.png` - Correlation heatmap
- `box_plots.png` - Box plots for outlier detection
- `elbow_curve.png` - Optimal number of clusters for K-means
- `pca_analysis.png` - PCA variance explanation

## Customization

You can modify the script to:
- Add more machine learning models (Random Forest, SVM, etc.)
- Change visualization styles
- Add specific analysis for your use case
- Export results to different formats

## Troubleshooting

- **File not found**: Make sure `CA2_dataset.csv` is in the same directory as the script
- **Import errors**: Run `pip install -r requirements.txt` to install all dependencies
- **Memory issues**: For large datasets, consider sampling the data first

## Next Steps

After the initial analysis, you can:
1. Build predictive models based on your target variable
2. Perform feature engineering
3. Apply different clustering algorithms
4. Create interactive visualizations
5. Export results for further analysis
