import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

# Load dataset
df = pd.read_excel("student_performance_custom.xlsx")

# Encode target
df['Result_num'] = df['Result'].map({'Fail': 0, 'Pass': 1})

# ✅ FIX: Correct features list
features = ['Attendance', 'StudyHours', 'IATS', 'CGPA']

# Model data
X = df[features]
y = df['Result_num']

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scale
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# Train models
lr_model = LogisticRegression()
rf_model = RandomForestClassifier()
svm_model = SVC(probability=True)  # for probability output

lr_model.fit(X_train_scaled, y_train)
rf_model.fit(X_train_scaled, y_train)
svm_model.fit(X_train_scaled, y_train)

# Save model
model_data = {
    'rf_model': rf_model,
    'lr_model': lr_model,
    'svm_model': svm_model,
    'features': features
}

with open("model.pkl", "wb") as f:
    pickle.dump(model_data, f)

# Save scaler
with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("✅ model.pkl and scaler.pkl created successfully!")