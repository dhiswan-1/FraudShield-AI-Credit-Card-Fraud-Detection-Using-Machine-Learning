import os
import joblib
import pandas as pd
import numpy as np

def load_saved_model(model_path=r"c:\Users\ADMIN\Desktop\card\models\fraud_detection_model.pkl"):
    """
    Loads the serialized model package dictionary containing the model, scaler, and feature metadata.
    
    Parameters:
    model_path (str): Path to the pickle file.
    
    Returns:
    dict: The loaded model package.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"No serialized model package found at {model_path}. Train a model first!")
    
    try:
        model_package = joblib.load(model_path)
        print(f"Model package loaded successfully from {model_path}.")
        return model_package
    except Exception as e:
        print(f"Error loading model package: {e}")
        raise

def _prepare_features(scaler, feature_names, df_input):
    """
    Private helper to scale Time/Amount and align features with trained model ordering.
    
    Parameters:
    scaler (StandardScaler): Pretrained scaler.
    feature_names (list of str): Required model feature names.
    df_input (pd.DataFrame): Dataframe of inputs.
    
    Returns:
    pd.DataFrame: Aligned and scaled features.
    """
    df_proc = df_input.copy()
    
    # Scale features Time and Amount if present
    if 'Time' in df_proc.columns and 'Amount' in df_proc.columns:
        df_proc['scaled_amount'] = scaler.transform(df_proc['Amount'].values.reshape(-1, 1))
        df_proc['scaled_time'] = scaler.transform(df_proc['Time'].values.reshape(-1, 1))
        df_proc = df_proc.drop(columns=['Time', 'Amount'])
    elif 'scaled_amount' not in df_proc.columns or 'scaled_time' not in df_proc.columns:
        raise ValueError("Input data must contain either ('Time', 'Amount') or pre-scaled ('scaled_time', 'scaled_amount') columns.")
        
    # Check for missing features
    missing_cols = [col for col in feature_names if col not in df_proc.columns]
    if missing_cols:
        raise ValueError(f"Input is missing required features: {missing_cols}")
        
    # Re-order features exactly to match model ordering
    df_proc = df_proc[feature_names]
    return df_proc

def predict_transaction(model, scaler, transaction_data, feature_names=None):
    """
    Predicts class and probability for a single transaction dictionary.
    
    Parameters:
    model: Trained model classifier.
    scaler (StandardScaler): Trained scaler instance.
    transaction_data (dict): Dictionary containing transaction features.
    feature_names (list of str): Column ordering for features.
    
    Returns:
    dict: Prediction metrics containing label, probability, and code.
    """
    if not isinstance(transaction_data, dict):
        raise TypeError("transaction_data must be a dictionary.")
        
    if feature_names is None:
        feature_names = [f'V{i}' for i in range(1, 29)] + ['scaled_amount', 'scaled_time']
        
    try:
        df_temp = pd.DataFrame([transaction_data])
        df_prepared = _prepare_features(scaler, feature_names, df_temp)
        
        pred_code = int(model.predict(df_prepared)[0])
        
        if hasattr(model, "predict_proba"):
            prob = float(model.predict_proba(df_prepared)[0][1])
        else:
            prob = float(pred_code)
            
        return {
            "Predicted Class": pred_code,
            "Prediction Probability": prob,
            "Human-readable Label": "Fraud" if pred_code == 1 else "Genuine"
        }
    except Exception as e:
        print(f"Error predicting single transaction: {e}")
        raise

def predict_dataframe(model, scaler, df, feature_names=None):
    """
    Performs batch predictions on a pandas DataFrame of transactions.
    
    Parameters:
    model: Trained model classifier.
    scaler (StandardScaler): Trained scaler instance.
    df (pd.DataFrame): Dataframe of transactions.
    feature_names (list of str): Feature ordering.
    
    Returns:
    pd.DataFrame: Original DataFrame appended with prediction results.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")
        
    if feature_names is None:
        feature_names = [f'V{i}' for i in range(1, 29)] + ['scaled_amount', 'scaled_time']
        
    try:
        df_prepared = _prepare_features(scaler, feature_names, df)
        
        preds = model.predict(df_prepared)
        
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(df_prepared)[:, 1]
        else:
            probs = preds.astype(float)
            
        output_df = df.copy()
        output_df['Predicted_Class'] = preds
        output_df['Prediction_Probability'] = probs
        output_df['Human_readable_Label'] = np.where(preds == 1, 'Fraud', 'Genuine')
        
        return output_df
    except Exception as e:
        print(f"Error predicting batch DataFrame: {e}")
        raise

if __name__ == "__main__":
    print("Executing Predict Module Demo...")
    
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    model_path = os.path.join(base_dir, 'models', 'fraud_detection_model.pkl')
    
    try:
        # Load model package
        pkg = load_saved_model(model_path)
        model = pkg["model"]
        scaler = pkg["scaler"]
        feature_names = pkg["feature_names"]
        
        # Create a mock transaction dictionary
        mock_tx = {
            "Time": 3600.0,
            "Amount": 125.0,
        }
        # Populate PCA features V1-V28 with dummy close-to-zero values
        for i in range(1, 29):
            mock_tx[f"V{i}"] = 0.05 if i % 2 == 0 else -0.05
            
        print("\n--- Single Transaction Prediction Test ---")
        single_result = predict_transaction(model, scaler, mock_tx, feature_names)
        print("Mock Transaction Data Input:")
        print(f"  Time: {mock_tx['Time']}, Amount: {mock_tx['Amount']}, V1: {mock_tx['V1']}, V2: {mock_tx['V2']}...")
        print("Prediction Result:")
        for k, v in single_result.items():
            print(f"  {k}: {v}")
            
        print("\n--- Batch DataFrame Prediction Test ---")
        mock_batch = pd.DataFrame([mock_tx, mock_tx])
        batch_result_df = predict_dataframe(model, scaler, mock_batch, feature_names)
        print("Prediction Output Columns:")
        print(batch_result_df[['Time', 'Amount', 'Predicted_Class', 'Prediction_Probability', 'Human_readable_Label']])
        
    except FileNotFoundError:
        print(f"Serialized model file not found at {model_path}. Please execute train.py first to create it.")
    except Exception as e:
        print(f"Prediction script demo failed with error: {e}")
