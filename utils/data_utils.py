"""
Utility functions untuk data science playground
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

def load_sample_data(dataset_name="iris"):
    """
    Load sample datasets for practice
    
    Args:
        dataset_name (str): Name of dataset ("iris", "tips", "titanic")
    
    Returns:
        pandas.DataFrame: Sample dataset
    """
    if dataset_name == "iris":
        from sklearn.datasets import load_iris
        iris = load_iris()
        df = pd.DataFrame(iris.data, columns=iris.feature_names)
        df['target'] = iris.target
        return df
    
    elif dataset_name == "tips":
        return sns.load_dataset('tips')
    
    elif dataset_name == "titanic":
        return sns.load_dataset('titanic')
    
    else:
        print(f"Dataset '{dataset_name}' tidak tersedia")
        return None

def quick_eda(df):
    """
    Perform quick exploratory data analysis
    
    Args:
        df (pandas.DataFrame): Input dataframe
    """
    print("=" * 50)
    print("QUICK EXPLORATORY DATA ANALYSIS")
    print("=" * 50)
    
    print(f"\nDataset shape: {df.shape}")
    print(f"Missing values: {df.isnull().sum().sum()}")
    
    print("\nData types:")
    print(df.dtypes)
    
    print("\nFirst 5 rows:")
    print(df.head())
    
    print("\nDescriptive statistics:")
    print(df.describe())
    
    # Plot missing values if any
    if df.isnull().sum().sum() > 0:
        plt.figure(figsize=(10, 6))
        sns.heatmap(df.isnull(), cbar=True, yticklabels=False)
        plt.title('Missing Values Heatmap')
        plt.show()

def plot_confusion_matrix(y_true, y_pred, labels=None):
    """
    Plot confusion matrix
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        labels: Label names
    """
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=labels, yticklabels=labels)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.show()

def evaluate_classifier(model, X_test, y_test, target_names=None):
    """
    Evaluate classification model
    
    Args:
        model: Trained classifier
        X_test: Test features
        y_test: Test labels
        target_names: Names of target classes
    """
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"Accuracy: {accuracy:.3f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=target_names))
    
    plot_confusion_matrix(y_test, y_pred, target_names)
    
    return y_pred

def create_sample_dataset(n_samples=1000, dataset_type="classification"):
    """
    Create sample datasets for practice
    
    Args:
        n_samples (int): Number of samples
        dataset_type (str): "classification" or "regression"
    
    Returns:
        tuple: (X, y) data
    """
    if dataset_type == "classification":
        from sklearn.datasets import make_classification
        X, y = make_classification(n_samples=n_samples, n_features=4, 
                                 n_classes=3, random_state=42)
        
    elif dataset_type == "regression":
        from sklearn.datasets import make_regression
        X, y = make_regression(n_samples=n_samples, n_features=5, 
                             noise=0.1, random_state=42)
    
    return X, y