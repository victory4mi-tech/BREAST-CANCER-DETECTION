import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
import xgboost as xgb
import pickle

# Load dataset
df = pd.read_csv('Breast cancer.csv')

# Separate features and target
X = df.drop('diagnosis_column', axis=1)   # replace with your target column name
y = df['diagnosis_column']

# Encode target since it's categorical (i.e., 'M' and 'B')
le = LabelEncoder()
y_encoded = le.fit_transform(y)  # 'M'→1, 'B'→0 for example

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

# Define a preprocessing and model pipeline
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('xgb', xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss'))
])

# Train the pipeline
pipeline.fit(X_train, y_train)

# Save the pipeline (model + scaler)
with open('xgb_Breast Cancer_model.pkl', 'wb') as f:
    pickle.dump(pipeline, f)

# Save the label encoder separately
with open('label_encoder.pkl', 'wb') as f:
    pickle.dump(le, f)
