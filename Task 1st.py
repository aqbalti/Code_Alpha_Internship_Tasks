import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split

np.random.seed(42)

data = {
    'income': np.random.randint(2000, 10000, 200),
    'debt': np.random.randint(100, 5000, 200),
    'DTI': np.random.uniform(0.1, 1.0, 200),
    'employment_type': np.random.choice(['salaried', 'self-employed', 'unemployed'], 200),
    'approved': np.random.choice([0, 1], 200)  # Target column (0 = not approved, 1 = approved)
}

df = pd.DataFrame(data)

X = df[['income', 'debt', 'DTI', 'employment_type']]
y = df['approved']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), ['income', 'debt', 'DTI']),
        ('cat', OneHotEncoder(handle_unknown='ignore'), ['employment_type'])
    ])

model = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(
        n_estimators=200,
        class_weight='balanced',
        random_state=42
    ))
])

model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

print("📊 Classification Report:")
print(classification_report(y_test, y_pred))
print(f"ROC-AUC: {roc_auc_score(y_test, y_proba):.3f}")
