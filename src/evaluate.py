import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    roc_auc_score, confusion_matrix, classification_report
)

# Apply a professional design theme for plots
sns.set_theme(style="whitegrid")
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.titlesize': 16
})

def evaluate_model(model, X_test, y_test, model_name):
    """
    Evaluates a model on test data using multiple classification metrics.
    
    Parameters:
    model: The trained classifier.
    X_test (pd.DataFrame or np.ndarray): Test features.
    y_test (pd.Series or np.ndarray): Test labels.
    model_name (str): Label for the model.
    
    Returns:
    dict: Dictionary containing evaluation metrics.
    """
    print(f"\nEvaluating Model: {model_name}...")
    try:
        y_pred = model.predict(X_test)
        
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test)[:, 1]
        elif hasattr(model, "decision_function"):
            y_prob = model.decision_function(X_test)
        else:
            y_prob = y_pred  # Fallback
            
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        roc_auc = roc_auc_score(y_test, y_prob)
        
        report = classification_report(y_test, y_pred, zero_division=0)
        
        return {
            "Model": model_name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1 Score": f1,
            "ROC-AUC": roc_auc,
            "Classification Report": report
        }
    except Exception as e:
        print(f"Error during model evaluation: {e}")
        raise

def plot_all_confusion_matrices(models_dict, X_test, y_test, save_path=r"c:\Users\ADMIN\Desktop\card\outputs\confusion_matrix.png"):
    """
    Plots a grid of confusion matrices for all trained models and saves the image.
    
    Parameters:
    models_dict (dict of str -> object): Dictionary of trained models.
    X_test (pd.DataFrame): Test features.
    y_test (pd.Series): Test labels.
    save_path (str): Path to save the combined image.
    """
    n_models = len(models_dict)
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.ravel()
    
    for idx, (name, model) in enumerate(models_dict.items()):
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        
        sns.heatmap(
            cm, 
            annot=True, 
            fmt="d", 
            cmap="Blues", 
            cbar=False,
            annot_kws={"size": 14, "weight": "bold"},
            xticklabels=["Genuine", "Fraud"],
            yticklabels=["Genuine", "Fraud"],
            ax=axes[idx]
        )
        axes[idx].set_title(f"Confusion Matrix: {name}", pad=10, weight="bold")
        axes[idx].set_ylabel("Actual Class")
        axes[idx].set_xlabel("Predicted Class")
        
    # Hide empty subplots
    for idx in range(n_models, len(axes)):
        fig.delaxes(axes[idx])
        
    plt.suptitle("Confusion Matrices of All Models", y=0.98, fontsize=18, weight="bold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"All confusion matrices plotted and saved to {save_path}")
    plt.show()

def plot_all_feature_importances(models_dict, feature_names, save_path=r"c:\Users\ADMIN\Desktop\card\outputs\feature_importance.png", top_n=10):
    """
    Plots feature importances for models that support it side by side.
    
    Parameters:
    models_dict (dict of str -> object): Trained models.
    feature_names (list of str): List of feature columns.
    save_path (str): File path to save the generated image.
    top_n (int): Number of top features to plot.
    """
    tree_models = {k: v for k, v in models_dict.items() if hasattr(v, "feature_importances_")}
    if not tree_models:
        print("No tree-based models available for feature importance plots.")
        return
        
    fig, axes = plt.subplots(1, len(tree_models), figsize=(8 * len(tree_models), 6))
    if len(tree_models) == 1:
        axes = [axes]
        
    for idx, (name, model) in enumerate(tree_models.items()):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        fi_df = pd.DataFrame({
            'Feature': [feature_names[i] for i in indices[:top_n]],
            'Importance': importances[indices[:top_n]]
        })
        
        sns.barplot(
            x='Importance', 
            y='Feature', 
            data=fi_df, 
            palette='viridis',
            ax=axes[idx]
        )
        axes[idx].set_title(f"Top {top_n} Features: {name}", pad=10, weight="bold")
        axes[idx].set_xlabel("Relative Importance")
        axes[idx].set_ylabel("Feature")
        
    plt.suptitle("Feature Importance Comparison", y=0.98, fontsize=16, weight="bold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Feature importance plots saved to {save_path}")
    plt.show()

def save_comparison_csv(results_list, csv_path=r"c:\Users\ADMIN\Desktop\card\outputs\model_comparison.csv"):
    """
    Saves model comparative metrics table into a CSV file.
    
    Parameters:
    results_list (list of dict): Model evaluation results.
    csv_path (str): Target CSV file path.
    """
    # Clean up results by removing Classification Report string for tabular CSV export
    clean_results = []
    for r in results_list:
        cr = r.copy()
        cr.pop("Classification Report", None)
        clean_results.append(cr)
        
    df = pd.DataFrame(clean_results)
    df = df.set_index("Model")
    df = df.sort_values(by="F1 Score", ascending=False)
    
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    df.to_csv(csv_path)
    print(f"Comparative table saved to {csv_path}")
    return df

def generate_report(results_list, best_model_name, report_path=r"c:\Users\ADMIN\Desktop\card\outputs\evaluation_report.txt"):
    """
    Generates and saves the final evaluation report containing metrics explanations,
    precision-recall tradeoff, and best model discussion.
    
    Parameters:
    results_list (list of dict): Model results.
    best_model_name (str): Best model selection name.
    report_path (str): File path to save report.
    """
    report_lines = [
        "==================================================",
        "          FRAUDSHIELD AI: EVALUATION REPORT        ",
        "==================================================",
        "\n1. MODEL PERFORMANCE SUMMARY:\n"
    ]
    
    # Sort results list by F1 Score
    sorted_results = sorted(results_list, key=lambda x: x["F1 Score"], reverse=True)
    
    for r in sorted_results:
        report_lines.append(f"Model: {r['Model']}")
        report_lines.append(f"  - Accuracy:  {r['Accuracy']:.4f}")
        report_lines.append(f"  - Precision: {r['Precision']:.4f}")
        report_lines.append(f"  - Recall:    {r['Recall']:.4f}")
        report_lines.append(f"  - F1 Score:  {r['F1 Score']:.4f}")
        report_lines.append(f"  - ROC-AUC:   {r['ROC-AUC']:.4f}")
        report_lines.append("\n  Classification Report:\n" + r["Classification Report"] + "\n")
        report_lines.append("-" * 40)
        
    report_lines.extend([
        "\n2. THEORETICAL ANALYSIS & RESEARCH INSIGHTS:",
        "\nWhy Accuracy Alone is Misleading for Imbalanced Datasets:",
        "----------------------------------------------------------",
        "The Credit Card Fraud dataset is highly imbalanced, containing 99.83% genuine transactions",
        "and only 0.17% fraud. A naive classifier that predicts all transactions as 'genuine'",
        "would achieve a deceptive accuracy of 99.83%. However, its recall would be 0%, rendering",
        "the model useless for actual security protection. Thus, standard classification accuracy",
        "fails to capture the failure rate on the minority class.",
        "\nThe Precision-Recall Trade-off in Fraud Detection:",
        "---------------------------------------------------",
        "Fraud detection involves a natural business trade-off between Precision and Recall:",
        "- High Recall (Sensitivity): Ensures that the maximum amount of fraud is caught (low False Negatives).",
        "  Fewer actual losses. However, it often comes at the cost of flagging more genuine transactions.",
        "- High Precision: Ensures that transactions flagged as fraud are actually fraud (low False Positives).",
        "  Minimizes operational verification expenses and cardholder irritation, but may miss actual fraud.",
        "- SMOTE over-samples the training set, pushing models to draw wider classification margins. This increases",
        "  Recall across all models (to ~80-90%), but heavily decreases Precision (especially in linear models like",
        "  Logistic Regression) due to the introduction of synthetic transaction noise.",
        "\n3. BEST PERFORMING MODEL DETERMINATION:",
        "----------------------------------------",
        f"The best performing model is identified as: {best_model_name}",
        "This model is selected based on its superior F1-Score (harmonic mean of precision and recall) and ROC-AUC.",
        "It achieves the optimal balance between high fraud capture rate and low false alert rates."
    ])
    
    report_text = "\n".join(report_lines)
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_text)
    print(f"Comprehensive report exported to {report_path}")
