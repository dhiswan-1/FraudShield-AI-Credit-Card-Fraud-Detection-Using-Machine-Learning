import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

def validate_columns(df):
    """
    Validates that all expected credit card columns are present in the DataFrame.
    
    Parameters:
    df (pd.DataFrame): The DataFrame to validate.
    
    Raises:
    ValueError: If any required column is missing.
    """
    required_cols = ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount', 'Class']
    missing_cols = [col for col in required_cols if col not in df.columns]
    
    if missing_cols:
        raise ValueError(f"Dataset column validation failed. Missing required columns: {missing_cols}")
    print("Column name validation passed successfully.")

def load_data(file_path):
    """
    Loads the credit card transactions dataset from the specified CSV file path.
    Detects if a header row is present; if not, automatically assigns correct column headers.
    
    Parameters:
    file_path (str): The absolute or relative path to the CSV file.
    
    Returns:
    pd.DataFrame: Loaded dataset.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset not found at {file_path}. Please download it first.")
    
    print(f"Loading data from {file_path}...")
    try:
        # Peek at the first line to detect if headers are present
        with open(file_path, 'r', encoding='utf-8') as f:
            first_line = f.readline().strip()
            
        if "Time" in first_line or "V1" in first_line or "Class" in first_line:
            print("Detected header row in CSV. Reading with default header...")
            df = pd.read_csv(file_path)
        else:
            print("No header row detected in CSV. Reading without header and assigning default column names...")
            df = pd.read_csv(file_path, header=None)
            df.columns = ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount', 'Class']
            
        # Validate column schema
        validate_columns(df)
        print(f"Dataset successfully loaded. Shape: {df.shape}")
        return df
    except Exception as e:
        print(f"Error occurred while loading data: {e}")
        raise

def clean_data(df):
    """
    Cleans the dataset by removing duplicate rows and handling missing values.
    
    Parameters:
    df (pd.DataFrame): The input DataFrame.
    
    Returns:
    pd.DataFrame: The cleaned DataFrame.
    """
    print("\n--- Data Cleaning ---")
    try:
        # Check for missing values
        missing_count = df.isnull().sum().sum()
        print(f"Total missing values in the dataset: {missing_count}")
        if missing_count > 0:
            print("Handling missing values by dropping rows with nulls...")
            df = df.dropna()
            print(f"Shape after dropping missing values: {df.shape}")
        else:
            print("No missing values found.")
            
        # Check for duplicates
        duplicate_count = df.duplicated().sum()
        print(f"Total duplicate records found: {duplicate_count}")
        if duplicate_count > 0:
            print("Removing duplicate records...")
            df = df.drop_duplicates()
            print(f"Shape after removing duplicates: {df.shape}")
        else:
            print("No duplicate records found.")
            
        return df
    except Exception as e:
        print(f"Error occurred during data cleaning: {e}")
        raise

def scale_features(df):
    """
    Scales the 'Time' and 'Amount' features using StandardScaler.
    The PCA components V1-V28 are already scaled, so we only scale these two.
    
    Parameters:
    df (pd.DataFrame): The input DataFrame.
    
    Returns:
    pd.DataFrame: DataFrame with scaled features.
    StandardScaler: The scaler instance used (useful for inference).
    """
    print("\n--- Feature Scaling ---")
    try:
        df_scaled = df.copy()
        
        scaler = StandardScaler()
        
        # Reshape and scale Amount and Time
        df_scaled['scaled_amount'] = scaler.fit_transform(df_scaled['Amount'].values.reshape(-1, 1))
        df_scaled['scaled_time'] = scaler.fit_transform(df_scaled['Time'].values.reshape(-1, 1))
        
        # Drop original Time and Amount columns
        df_scaled = df_scaled.drop(['Time', 'Amount'], axis=1)
        
        # Move the Class column to the end for neatness
        class_col = df_scaled.pop('Class')
        df_scaled['Class'] = class_col
        
        print("Features 'Amount' and 'Time' successfully scaled.")
        return df_scaled, scaler
    except Exception as e:
        print(f"Error occurred during feature scaling: {e}")
        raise

def split_data(df, target_col='Class', test_size=0.2, random_state=42):
    """
    Splits the dataset into training and testing sets.
    
    Parameters:
    df (pd.DataFrame): The preprocessed DataFrame.
    target_col (str): The label column name.
    test_size (float): Proportion of dataset to include in the test split.
    random_state (int): Random state for reproducibility.
    
    Returns:
    tuple: (X_train, X_test, y_train, y_test)
    """
    print("\n--- Data Splitting ---")
    try:
        X = df.drop(columns=[target_col])
        y = df[target_col]
        
        # Stratify split ensures class proportions are maintained in train and test sets
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print(f"Training set shape: X_train={X_train.shape}, y_train={y_train.shape}")
        print(f"Testing set shape: X_test={X_test.shape}, y_test={y_test.shape}")
        
        return X_train, X_test, y_train, y_test
    except Exception as e:
        print(f"Error occurred during data splitting: {e}")
        raise

def apply_smote(X_train, y_train, random_state=42):
    """
    Applies SMOTE (Synthetic Minority Over-sampling Technique) to balance the target class.
    SMOTE is only applied to the training set to prevent data leakage into validation/testing.
    
    Parameters:
    X_train (pd.DataFrame): Training features.
    y_train (pd.Series): Training labels.
    random_state (int): Random seed for SMOTE algorithm.
    
    Returns:
    tuple: (X_train_res, y_train_res) - Resampled features and labels.
    """
    print("\n--- Handling Class Imbalance (SMOTE) ---")
    try:
        print(f"Original class distribution in training: {np.bincount(y_train)}")
        
        smote = SMOTE(random_state=random_state)
        X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
        
        print(f"Resampled class distribution in training: {np.bincount(y_train_res)}")
        return X_train_res, y_train_res
    except Exception as e:
        print(f"Error occurred during SMOTE application: {e}")
        raise
