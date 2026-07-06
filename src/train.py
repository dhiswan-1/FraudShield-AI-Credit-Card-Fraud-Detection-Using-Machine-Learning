import os
import sys
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split

# Add current directory to path if run as a script
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.preprocessing import load_data, clean_data, scale_features, split_data, apply_smote
from src.evaluate import (
    evaluate_model, plot_all_confusion_matrices, 
    plot_all_feature_importances, save_comparison_csv, generate_report
)
from src.utils import ensure_directories

def train_logistic_regression(X_train, y_train, random_state=42):
    """
    Trains a Logistic Regression model on the training data.
    
    Parameters:
    X_train (pd.DataFrame or np.ndarray): Training features.
    y_train (pd.Series or np.ndarray): Training labels.
    random_state (int): Random state for reproducibility.
    
    Returns:
    LogisticRegression: Trained model.
    """
    print("Training Logistic Regression Model...")
    model = LogisticRegression(random_state=random_state, max_iter=1000, solver='lbfgs')
    model.fit(X_train, y_train)
    print("Logistic Regression Model trained.")
    return model

def train_decision_tree(X_train, y_train, max_depth=10, random_state=42):
    """
    Trains a Decision Tree Classifier on the training data.
    
    Parameters:
    X_train (pd.DataFrame or np.ndarray): Training features.
    y_train (pd.Series or np.ndarray): Training labels.
    max_depth (int): Maximum depth of the tree.
    random_state (int): Random state for reproducibility.
    
    Returns:
    DecisionTreeClassifier: Trained model.
    """
    print("Training Decision Tree Model...")
    model = DecisionTreeClassifier(max_depth=max_depth, random_state=random_state)
    model.fit(X_train, y_train)
    print("Decision Tree Model trained.")
    return model

def train_random_forest(X_train, y_train, n_estimators=100, max_depth=12, random_state=42, n_jobs=-1):
    """
    Trains a Random Forest Classifier on the training data.
    
    Parameters:
    X_train (pd.DataFrame or np.ndarray): Training features.
    y_train (pd.Series or np.ndarray): Training labels.
    n_estimators (int): Number of trees in the forest.
    max_depth (int): Maximum depth of the trees.
    random_state (int): Random state for reproducibility.
    n_jobs (int): Number of parallel jobs (-1 to use all cores).
    
    Returns:
    RandomForestClassifier: Trained model.
    """
    print("Training Random Forest Model (this may take a short moment)...")
    model = RandomForestClassifier(
        n_estimators=n_estimators, 
        max_depth=max_depth, 
        random_state=random_state, 
        n_jobs=n_jobs
    )
    model.fit(X_train, y_train)
    print("Random Forest Model trained.")
    return model

def train_knn(X_train, y_train, n_neighbors=5, max_samples=10000, random_state=42, n_jobs=-1):
    """
    Trains a K-Nearest Neighbors (KNN) classifier.
    If the training dataset size is large, subsamples the training data to speed up training & evaluation.
    
    Parameters:
    X_train (pd.DataFrame or np.ndarray): Training features.
    y_train (pd.Series or np.ndarray): Training labels.
    n_neighbors (int): Number of neighbors.
    max_samples (int): Max samples to train on to ensure code execution finishes quickly.
    random_state (int): Random state for reproducibility of the subsample split.
    n_jobs (int): Number of parallel jobs (-1 to use all cores).
    
    Returns:
    KNeighborsClassifier: Trained model.
    """
    print(f"Training K-Nearest Neighbors Model...")
    
    if len(X_train) > max_samples:
        print(f"Training data size ({len(X_train)}) is large. Subsampling to {max_samples} samples for KNN to ensure fast training/inference...")
        _, X_sub, _, y_sub = train_test_split(
            X_train, y_train, test_size=max_samples, random_state=random_state, stratify=y_train
        )
    else:
        X_sub, y_sub = X_train, y_train
        
    model = KNeighborsClassifier(n_neighbors=n_neighbors, n_jobs=n_jobs)
    model.fit(X_sub, y_sub)
    print("K-Nearest Neighbors Model trained.")
    return model

def train_svm(X_train, y_train, kernel='rbf', max_samples=10000, random_state=42):
    """
    Trains a Support Vector Machine (SVM) classifier.
    If the training dataset size is large, subsamples the training data to speed up training & evaluation.
    
    Parameters:
    X_train (pd.DataFrame or np.ndarray): Training features.
    y_train (pd.Series or np.ndarray): Training labels.
    kernel (str): Specifies the kernel type to be used in the algorithm ('linear', 'poly', 'rbf', 'sigmoid').
    max_samples (int): Max samples to train on to ensure code execution finishes quickly.
    random_state (int): Random state for reproducibility of the subsample split.
    
    Returns:
    SVC: Trained model.
    """
    print(f"Training Support Vector Machine (SVM) Model...")
    
    if len(X_train) > max_samples:
        print(f"Training data size ({len(X_train)}) is large. Subsampling to {max_samples} samples for SVM to ensure fast training...")
        _, X_sub, _, y_sub = train_test_split(
            X_train, y_train, test_size=max_samples, random_state=random_state, stratify=y_train
        )
    else:
        X_sub, y_sub = X_train, y_train
        
    model = SVC(kernel=kernel, probability=True, random_state=random_state)
    model.fit(X_sub, y_sub)
    print("Support Vector Machine Model trained.")
    return model

if __name__ == "__main__":
    print("Running end-to-end Machine Learning Pipeline...")
    
    # 1. Setup Directories
    ensure_directories()
    
    # Locate dataset path
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    data_path = os.path.join(base_dir, 'dataset', 'creditcard.csv')
    
    # 2. Preprocess Pipeline
    df = load_data(data_path)
    cleaned_df = clean_data(df)
    scaled_df, scaler = scale_features(cleaned_df)
    X_train, X_test, y_train, y_test = split_data(scaled_df, target_col='Class', test_size=0.2, random_state=42)
    X_train_res, y_train_res = apply_smote(X_train, y_train, random_state=42)
    
    # 3. Model Training
    trained_models = {}
    trained_models["Logistic Regression"] = train_logistic_regression(X_train_res, y_train_res, random_state=42)
    trained_models["Decision Tree"] = train_decision_tree(X_train_res, y_train_res, max_depth=10, random_state=42)
    trained_models["Random Forest"] = train_random_forest(X_train_res, y_train_res, n_estimators=100, max_depth=12, random_state=42)
    trained_models["K-Nearest Neighbors"] = train_knn(X_train_res, y_train_res, n_neighbors=5, max_samples=10000, random_state=42)
    trained_models["Support Vector Machine"] = train_svm(X_train_res, y_train_res, kernel='rbf', max_samples=10000, random_state=42)
    
    # 4. Evaluation and Visualizations
    results_list = []
    for name, model in trained_models.items():
        metrics = evaluate_model(model, X_test, y_test, name)
        results_list.append(metrics)
        
    # Save confusion matrices grid
    plot_all_confusion_matrices(
        trained_models, X_test, y_test, 
        save_path=os.path.join(base_dir, 'outputs', 'confusion_matrix.png')
    )
    
    # Save comparison CSV
    comparison_df = save_comparison_csv(
        results_list, 
        csv_path=os.path.join(base_dir, 'outputs', 'model_comparison.csv')
    )
    
    # Save feature importances grid
    feature_names = X_train.columns.tolist()
    plot_all_feature_importances(
        trained_models, feature_names, 
        save_path=os.path.join(base_dir, 'outputs', 'feature_importance.png')
    )
    
    # Best Model Selection
    best_model_name = comparison_df.index[0] # Sorted by F1 score descending
    best_model = trained_models[best_model_name]
    print(f"\nBest Model Selected: {best_model_name}")
    
    # Save evaluation report
    generate_report(
        results_list, best_model_name, 
        report_path=os.path.join(base_dir, 'outputs', 'evaluation_report.txt')
    )
    
    # 5. Serialization
    model_package = {
        "model": best_model,
        "scaler": scaler,
        "model_name": best_model_name,
        "feature_names": feature_names,
        "metadata": {
            "f1_score": float(comparison_df.loc[best_model_name, 'F1 Score']),
            "recall": float(comparison_df.loc[best_model_name, 'Recall']),
            "precision": float(comparison_df.loc[best_model_name, 'Precision'])
        }
    }
    
    model_save_path = os.path.join(base_dir, 'models', 'fraud_detection_model.pkl')
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    joblib.dump(model_package, model_save_path)
    print(f"Pipeline executed successfully. Best model package saved to {model_save_path}")
