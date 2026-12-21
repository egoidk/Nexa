from pathlib import Path
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

examples = {
    "Food": ["groceries vegetables fruits supermarket milk bread restaurant lunch dinner snacks cafe food delivery"],
    "Transport": ["bus ticket metro train taxi cab fuel petrol diesel auto rickshaw parking toll"],
    "Education": ["school fees books notebook stationery tuition course exam online class"],
    "Health": ["doctor hospital medicine pharmacy clinic test checkup dental"],
    "Shopping": ["clothes shoes electronics accessories household items online shopping"],
    "Bills": ["electricity bill water bill internet recharge mobile phone gas rent subscription"],
    "Entertainment": ["movie cinema game concert music streaming outing"],
    "Personal": ["haircut salon gift donation personal care miscellaneous"],
}
prefixes = ["paid for ", "purchase of ", "monthly ", "spent on ", "payment for "]
X, y = [], []
for category, phrases in examples.items():
    for phrase in phrases[0].split():
        for prefix in prefixes:
            X.append(prefix + phrase)
            y.append(category)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
model = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), analyzer="word")),
    ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
])
model.fit(X_train, y_train)
pred = model.predict(X_test)
print("NEXA classroom finance classifier accuracy:", round(accuracy_score(y_test, pred), 3))
print(classification_report(y_test, pred, zero_division=0))
out = Path(__file__).with_name("finance_model.joblib")
joblib.dump(model, out)
print("Saved:", out)
