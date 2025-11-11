import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from imblearn.over_sampling import SMOTE

# Generate synthetic data
np.random.seed(42)
n_samples = 1000

data = {
    'gender': np.random.choice(['Male', 'Female'], n_samples),
    'race': np.random.choice(['A', 'B', 'C'], n_samples),
    'parent_income': np.random.randint(30000, 150000, n_samples),
    'high_school_gpa': np.random.uniform(2.5, 4.0, n_samples),
    'hours_studied': np.random.randint(5, 30, n_samples),
    'extracurricular_activities': np.random.randint(0, 5, n_samples),
    'attendance_rate': np.random.uniform(0.7, 1.0, n_samples),
    'midterm_grade': np.random.uniform(60, 100, n_samples),
    'final_exam_grade': np.random.uniform(60, 100, n_samples),
    'honors': np.random.choice([0, 1], n_samples, p=[0.8, 0.2]), # Imbalanced class
    'predicted_gpa': np.random.uniform(2.0, 4.0, n_samples)
}

df = pd.DataFrame(data)

# Preprocessing
# Label encode categorical features
le = LabelEncoder()
df['gender'] = le.fit_transform(df['gender'])
df['race'] = le.fit_transform(df['race'])

# Impute missing values (if any) - using median for numerical features
imputer = SimpleImputer(strategy='median')
df['parent_income'] = imputer.fit_transform(df[['parent_income']])
df['high_school_gpa'] = imputer.fit_transform(df[['high_school_gpa']])
df['hours_studied'] = imputer.fit_transform(df[['hours_studied']])
df['extracurricular_activities'] = imputer.fit_transform(df[['extracurricular_activities']])
df['attendance_rate'] = imputer.fit_transform(df[['attendance_rate']])
df['midterm_grade'] = imputer.fit_transform(df[['midterm_grade']])
df['final_exam_grade'] = imputer.fit_transform(df[['final_exam_grade']])
df['predicted_gpa'] = imputer.fit_transform(df[['predicted_gpa']])

# Feature Scaling
scaler = StandardScaler()
numerical_features = ['parent_income', 'high_school_gpa', 'hours_studied', 'extracurricular_activities', 'attendance_rate', 'midterm_grade', 'final_exam_grade']
df[numerical_features] = scaler.fit_transform(df[numerical_features])

# Split data
X = df.drop(['honors', 'predicted_gpa'], axis=1)
y_honors = df['honors']
y_gpa = df['predicted_gpa']

X_train, X_test, y_honors_train, y_honors_test, y_gpa_train, y_gpa_test = train_test_split(X, y_honors, y_gpa, test_size=0.2, random_state=42)

# Handle imbalanced data for honors prediction
smote = SMOTE(random_state=42)
X_train_resampled, y_honors_train_resampled = smote.fit_resample(X_train, y_honors_train)

# Model 1: Honors Prediction (Classification)
model_honors = LogisticRegression(random_state=42)
model_honors.fit(X_train_resampled, y_honors_train_resampled)
y_honors_pred = model_honors.predict(X_test)

print("Honors Prediction (Logistic Regression):")
print(classification_report(y_honors_test, y_honors_pred))
print("AUC:", roc_auc_score(y_honors_test, model_honors.predict_proba(X_test)[:, 1]))

# Model 2: GPA Prediction (Regression)
model_gpa = LinearRegression()
model_gpa.fit(X_train, y_gpa_train)
y_gpa_pred = model_gpa.predict(X_test)

print("\nGPA Prediction (Linear Regression):")
print("Mean Squared Error:", mean_squared_error(y_gpa_test, y_gpa_pred))
print("R-squared:", r2_score(y_gpa_test, y_gpa_pred))