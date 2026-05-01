from sklearn.model_selection import train_test_split
import numpy as np

def stratified_split(df, text_col, label_col, test_size=0.15, val_size=0.15, random_state=42):
    # Força conversão pra numpy padrão, independente do backend do pandas
    X = np.array(df[text_col].tolist())
    y = np.array(df[label_col].tolist())
    
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )
    
    val_relative = val_size / (1.0 - test_size)
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=val_relative,
        stratify=y_temp,
        random_state=random_state,
    )
    
    return X_train, X_val, X_test, y_train, y_val, y_test