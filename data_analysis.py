#!/usr/bin/env python3
"""
Data Analysis Script for CA2_dataset.csv
Using scikit-learn for machine learning and data analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import classification_report, confusion_matrix, mean_squared_error, r2_score
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def load_and_explore_data(file_path):
    """
    Load the dataset and perform initial exploration
    """
    print("=" * 60)
    print("LOADING AND EXPLORING DATASET")
    print("=" * 60)
    
    try:
        # Load the dataset
        df = pd.read_csv(file_path)
        print(f"Dataset loaded successfully!")
        print(f"Shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")
        
        # Display basic information
        print("\nDataset Info:")
        print(df.info())
        
        print("\nFirst 5 rows:")
        print(df.head())
        
        print("\nBasic statistics:")
        print(df.describe())
        
        print("\nMissing values:")
        print(df.isnull().sum())
        
        print("\nData types:")
        print(df.dtypes.value_counts())
        
        return df
        
    except FileNotFoundError:
        print(f"Error: File '{file_path}' not found!")
        print("Please make sure the CA2_dataset.csv file is in the current directory.")
        return None
    except Exception as e:
        print(f"Error loading file: {e}")
        return None

def visualize_data(df):
    """
    Create various visualizations for data exploration
    """
    print("\n" + "=" * 60)
    print("DATA VISUALIZATION")
    print("=" * 60)
    
    # Create a figure with multiple subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Data Exploration Visualizations', fontsize=16)
    
    # 1. Distribution of numerical columns
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    if len(numerical_cols) > 0:
        for i, col in enumerate(numerical_cols[:4]):  # Show first 4 numerical columns
            if i < 4:
                row, col_idx = i // 2, i % 2
                axes[row, col_idx].hist(df[col].dropna(), bins=30, alpha=0.7, edgecolor='black')
                axes[row, col_idx].set_title(f'Distribution of {col}')
                axes[row, col_idx].set_xlabel(col)
                axes[row, col_idx].set_ylabel('Frequency')
    
    plt.tight_layout()
    plt.savefig('data_distributions.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 2. Correlation matrix for numerical columns
    if len(numerical_cols) > 1:
        plt.figure(figsize=(10, 8))
        correlation_matrix = df[numerical_cols].corr()
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                   square=True, linewidths=0.5)
        plt.title('Correlation Matrix')
        plt.tight_layout()
        plt.savefig('correlation_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    # 3. Box plots for numerical columns
    if len(numerical_cols) > 0:
        plt.figure(figsize=(12, 6))
        df[numerical_cols].boxplot()
        plt.title('Box Plots of Numerical Variables')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig('box_plots.png', dpi=300, bbox_inches='tight')
        plt.show()

def prepare_data_for_ml(df):
    """
    Prepare data for machine learning
    """
    print("\n" + "=" * 60)
    print("DATA PREPARATION FOR MACHINE LEARNING")
    print("=" * 60)
    
    # Handle missing values
    print("Handling missing values...")
    df_cleaned = df.copy()
    
    # For numerical columns, fill with median
    numerical_cols = df_cleaned.select_dtypes(include=[np.number]).columns
    for col in numerical_cols:
        if df_cleaned[col].isnull().sum() > 0:
            df_cleaned[col].fillna(df_cleaned[col].median(), inplace=True)
    
    # For categorical columns, fill with mode
    categorical_cols = df_cleaned.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        if df_cleaned[col].isnull().sum() > 0:
            df_cleaned[col].fillna(df_cleaned[col].mode()[0], inplace=True)
    
    print(f"Missing values after cleaning: {df_cleaned.isnull().sum().sum()}")
    
    # Encode categorical variables
    print("Encoding categorical variables...")
    label_encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        df_cleaned[col] = le.fit_transform(df_cleaned[col].astype(str))
        label_encoders[col] = le
    
    return df_cleaned, label_encoders

def perform_clustering(df_cleaned):
    """
    Perform K-means clustering
    """
    print("\n" + "=" * 60)
    print("K-MEANS CLUSTERING")
    print("=" * 60)
    
    numerical_cols = df_cleaned.select_dtypes(include=[np.number]).columns
    if len(numerical_cols) < 2:
        print("Need at least 2 numerical columns for clustering")
        return
    
    # Select features for clustering
    X = df_cleaned[numerical_cols].values
    
    # Standardize the features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Find optimal number of clusters using elbow method
    inertias = []
    K_range = range(1, min(11, len(X) // 10 + 1))
    
    for k in K_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(X_scaled)
        inertias.append(kmeans.inertia_)
    
    # Plot elbow curve
    plt.figure(figsize=(10, 6))
    plt.plot(K_range, inertias, 'bo-')
    plt.xlabel('Number of Clusters (k)')
    plt.ylabel('Inertia')
    plt.title('Elbow Method for Optimal k')
    plt.grid(True)
    plt.savefig('elbow_curve.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Perform clustering with k=3 (or you can choose based on elbow curve)
    optimal_k = 3
    kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X_scaled)
    
    # Add cluster labels to dataframe
    df_cleaned['Cluster'] = clusters
    
    print(f"Clustering completed with {optimal_k} clusters")
    print("Cluster distribution:")
    print(df_cleaned['Cluster'].value_counts().sort_index())
    
    return df_cleaned, kmeans

def perform_pca(df_cleaned):
    """
    Perform Principal Component Analysis
    """
    print("\n" + "=" * 60)
    print("PRINCIPAL COMPONENT ANALYSIS")
    print("=" * 60)
    
    numerical_cols = df_cleaned.select_dtypes(include=[np.number]).columns
    if len(numerical_cols) < 2:
        print("Need at least 2 numerical columns for PCA")
        return
    
    # Remove cluster column if it exists
    if 'Cluster' in numerical_cols:
        numerical_cols = numerical_cols.drop('Cluster')
    
    X = df_cleaned[numerical_cols].values
    
    # Standardize the features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Perform PCA
    pca = PCA()
    X_pca = pca.fit_transform(X_scaled)
    
    # Calculate explained variance ratio
    explained_variance_ratio = pca.explained_variance_ratio_
    cumulative_variance_ratio = np.cumsum(explained_variance_ratio)
    
    # Plot explained variance
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.bar(range(1, len(explained_variance_ratio) + 1), explained_variance_ratio)
    plt.xlabel('Principal Component')
    plt.ylabel('Explained Variance Ratio')
    plt.title('Explained Variance by Principal Components')
    
    plt.subplot(1, 2, 2)
    plt.plot(range(1, len(cumulative_variance_ratio) + 1), cumulative_variance_ratio, 'bo-')
    plt.xlabel('Number of Principal Components')
    plt.ylabel('Cumulative Explained Variance Ratio')
    plt.title('Cumulative Explained Variance')
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('pca_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"Number of components needed for 95% variance: {np.argmax(cumulative_variance_ratio >= 0.95) + 1}")
    print(f"Number of components needed for 90% variance: {np.argmax(cumulative_variance_ratio >= 0.90) + 1}")
    
    return pca, X_pca

def main():
    """
    Main function to run the complete analysis
    """
    print("CA2 Dataset Analysis with scikit-learn")
    print("=" * 60)
    
    # Load and explore data
    df = load_and_explore_data('CA2_dataset.csv')
    
    if df is None:
        print("\nPlease upload the CA2_dataset.csv file to the current directory and run this script again.")
        return
    
    # Visualize data
    visualize_data(df)
    
    # Prepare data for machine learning
    df_cleaned, label_encoders = prepare_data_for_ml(df)
    
    # Perform clustering
    df_cleaned, kmeans = perform_clustering(df_cleaned)
    
    # Perform PCA
    pca, X_pca = perform_pca(df_cleaned)
    
    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETED!")
    print("=" * 60)
    print("Generated files:")
    print("- data_distributions.png")
    print("- correlation_matrix.png")
    print("- box_plots.png")
    print("- elbow_curve.png")
    print("- pca_analysis.png")
    print("\nYou can now explore the dataset further or build specific models!")

if __name__ == "__main__":
    main()