import os
import logging

def ensure_directories(dirs=None):
    """
    Ensures that the required project directories exist.
    
    Parameters:
    dirs (list of str): List of directory paths to create.
    """
    if dirs is None:
        dirs = [
            r"c:\Users\ADMIN\Desktop\card\dataset",
            r"c:\Users\ADMIN\Desktop\card\notebooks",
            r"c:\Users\ADMIN\Desktop\card\models",
            r"c:\Users\ADMIN\Desktop\card\outputs"
        ]
        
    for d in dirs:
        if not os.path.exists(d):
            os.makedirs(d, exist_ok=True)
            print(f"Created directory: {d}")

def save_evaluation_report(report_content, filepath=r"c:\Users\ADMIN\Desktop\card\outputs\evaluation_report.txt"):
    """
    Saves a text report to a file.
    
    Parameters:
    report_content (str): The text content of the report.
    filepath (str): The file path where the report should be saved.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(report_content)
    print(f"Evaluation report successfully saved to {filepath}")

def setup_logger():
    """
    Sets up a standardized logger for logging runtime messages.
    
    Returns:
    logging.Logger: Configured logger instance.
    """
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler()
        ]
    )
    logger = logging.getLogger("FraudShield_AI")
    return logger
