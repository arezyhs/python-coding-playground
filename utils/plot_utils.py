"""
Plotting utilities untuk visualisasi data
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

# Set style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def plot_distributions(df, columns=None, figsize=(15, 10)):
    """
    Plot distributions of numerical columns
    
    Args:
        df (pandas.DataFrame): Input dataframe
        columns (list): Columns to plot (if None, plot all numerical)
        figsize (tuple): Figure size
    """
    if columns is None:
        columns = df.select_dtypes(include=[np.number]).columns
    
    n_cols = len(columns)
    n_rows = (n_cols + 2) // 3  # 3 columns per row
    
    fig, axes = plt.subplots(n_rows, 3, figsize=figsize)
    axes = axes.flatten()
    
    for i, col in enumerate(columns):
        sns.histplot(df[col], kde=True, ax=axes[i])
        axes[i].set_title(f'Distribution of {col}')
    
    # Hide empty subplots
    for i in range(len(columns), len(axes)):
        axes[i].set_visible(False)
    
    plt.tight_layout()
    plt.show()

def plot_correlations(df, figsize=(10, 8)):
    """
    Plot correlation heatmap
    
    Args:
        df (pandas.DataFrame): Input dataframe
        figsize (tuple): Figure size
    """
    numerical_df = df.select_dtypes(include=[np.number])
    correlation_matrix = numerical_df.corr()
    
    plt.figure(figsize=figsize)
    mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
    sns.heatmap(correlation_matrix, mask=mask, annot=True, 
                cmap='coolwarm', center=0, square=True)
    plt.title('Correlation Matrix')
    plt.show()

def plot_feature_importance(model, feature_names, top_n=15):
    """
    Plot feature importance
    
    Args:
        model: Trained model with feature_importances_ attribute
        feature_names (list): Names of features
        top_n (int): Number of top features to show
    """
    if not hasattr(model, 'feature_importances_'):
        print("Model doesn't have feature_importances_ attribute")
        return
    
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]
    
    plt.figure(figsize=(10, 6))
    plt.bar(range(top_n), importances[indices])
    plt.xlabel('Features')
    plt.ylabel('Importance')
    plt.title(f'Top {top_n} Feature Importances')
    plt.xticks(range(top_n), [feature_names[i] for i in indices], rotation=45)
    plt.tight_layout()
    plt.show()

def plot_learning_curve(train_scores, val_scores, title="Learning Curve"):
    """
    Plot learning curve
    
    Args:
        train_scores (list): Training scores
        val_scores (list): Validation scores
        title (str): Plot title
    """
    epochs = range(1, len(train_scores) + 1)
    
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_scores, 'bo-', label='Training Score')
    plt.plot(epochs, val_scores, 'ro-', label='Validation Score')
    plt.xlabel('Epochs')
    plt.ylabel('Score')
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.show()

def plot_predictions_vs_actual(y_true, y_pred, title="Predictions vs Actual"):
    """
    Plot predictions vs actual values for regression
    
    Args:
        y_true: True values
        y_pred: Predicted values
        title (str): Plot title
    """
    plt.figure(figsize=(8, 6))
    plt.scatter(y_true, y_pred, alpha=0.6)
    
    # Perfect prediction line
    min_val = min(min(y_true), min(y_pred))
    max_val = max(max(y_true), max(y_pred))
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
    
    plt.xlabel('Actual Values')
    plt.ylabel('Predicted Values')
    plt.title(title)
    plt.grid(True)
    plt.show()

def create_subplots(n_plots, ncols=3, figsize=(15, 10)):
    """
    Create subplot grid
    
    Args:
        n_plots (int): Number of plots
        ncols (int): Number of columns
        figsize (tuple): Figure size
    
    Returns:
        fig, axes: Matplotlib figure and axes
    """
    nrows = (n_plots + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    
    if n_plots == 1:
        axes = [axes]
    else:
        axes = axes.flatten() if nrows > 1 else axes
    
    return fig, axes