import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report
)
from sklearn.cluster import KMeans

# --------------------------------
# 1. CREATE RAW TICKET DATA
# --------------------------------

tickets = [
    # Billing tickets
    ("My invoice amount is incorrect", "Billing"),
    ("Payment was deducted twice", "billing"),
    ("I need a refund for my order", "BILLING"),
    ("My monthly subscription charge is high", "Billing"),
    ("Unable to download my payment receipt", "billing"),
    ("Wrong amount charged on my card", "BILLING"),
    ("I want to cancel my paid subscription", "Billing"),
    ("My invoice contains extra charges", "billing"),
    ("Refund has not been credited", "BILLING"),
    ("Payment transaction failed but money deducted", "Billing"),
    ("Need help with billing statement", "billing"),
    ("My credit card payment is pending", "BILLING"),
    ("Unexpected charge on my account invoice", "Billing"),

    # Technical tickets
    ("Application crashes when I open it", "Technical"),
    ("Website is loading very slowly", "technical"),
    ("Unable to connect to the server", "TECHNICAL"),
    ("Getting an error while uploading files", "Technical"),
    ("Software installation is failing", "technical"),
    ("The application shows a blank screen", "TECHNICAL"),
    ("Internet connection error in the application", "Technical"),
    ("Page is not responding after login", "technical"),
    ("API request returns server error", "TECHNICAL"),
    ("Unable to download the application", "Technical"),
    ("System performance is very slow", "technical"),
    ("Database connection failed", "TECHNICAL"),
    ("Application keeps freezing during use", "Technical"),

    # Account tickets
    ("I forgot my account password", "Account"),
    ("Unable to log into my account", "account"),
    ("Please update my registered email address", "ACCOUNT"),
    ("My account has been locked", "Account"),
    ("I want to change my profile details", "account"),
    ("Unable to verify my account", "ACCOUNT"),
    ("Need help resetting my login password", "Account"),
    ("My username is not being accepted", "account"),
    ("Please deactivate my account", "ACCOUNT"),
    ("I cannot access my user profile", "Account"),
    ("Need to change my registered phone number", "account"),
    ("Account verification code is not received", "ACCOUNT")
]

df = pd.DataFrame(tickets, columns=["text", "category"])

# Add 5 missing text values
missing_indices = [2, 8, 15, 24, 32]

for i in missing_indices:
    df.loc[i, "text"] = np.nan

# Add 8 duplicate records
duplicates = df.iloc[:8].copy()
df_raw = pd.concat([df, duplicates], ignore_index=True)

df_raw.to_csv("tickets_raw.csv", index=False)

print("RAW DATA CREATED")
print("Total rows:", len(df_raw))


# --------------------------------
# 2. DATA AUDIT
# --------------------------------

print("\n========== DATA AUDIT ==========")

print("\nMissing Values:")
print(df_raw.isnull().sum())

missing_percentage = (
    df_raw.isnull().mean() * 100
)

print("\nMissing Percentage:")
print(missing_percentage)

print("\nDuplicate Rows:")
print(df_raw.duplicated().sum())

print("\nCategory Balance:")
print(df_raw["category"].value_counts())


# --------------------------------
# 3. DATA CLEANING
# --------------------------------

df_clean = df_raw.copy()

# Standardize category casing
df_clean["category"] = (
    df_clean["category"]
    .str.strip()
    .str.lower()
    .str.capitalize()
)

# Fill missing text values
for i in df_clean.index[df_clean["text"].isnull()]:
    category = df_clean.loc[i, "category"]
    df_clean.loc[i, "text"] = (
        f"{category.lower()} ticket details unavailable reference {i}"
    )

# Standardize text
df_clean["text"] = (
    df_clean["text"]
    .str.strip()
    .str.lower()
)

# Remove duplicate records
df_clean = df_clean.drop_duplicates(
    subset=["text", "category"]
).reset_index(drop=True)

df_clean.to_csv("tickets_clean.csv", index=False)

print("\n========== CLEANING SUMMARY ==========")

print("Rows before cleaning:", len(df_raw))
print("Rows after cleaning:", len(df_clean))
print("Duplicates removed:", len(df_raw) - len(df_clean))

print("\nMissing values after cleaning:")
print(df_clean.isnull().sum())

print("\nClean category balance:")
print(df_clean["category"].value_counts())


# --------------------------------
# 4. TRAIN TEST SPLIT
# --------------------------------

X = df_clean["text"]
y = df_clean["category"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# --------------------------------
# 5. TF-IDF VECTORIZATION
# --------------------------------

vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2)
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)


# --------------------------------
# 6. BASELINE MODEL
# --------------------------------

most_common_category = y_train.mode()[0]

baseline_predictions = [
    most_common_category
] * len(y_test)

baseline_accuracy = accuracy_score(
    y_test, baseline_predictions
)

baseline_f1 = f1_score(
    y_test,
    baseline_predictions,
    average="macro",
    zero_division=0
)

print("\n========== BASELINE RESULTS ==========")

print("Most common category:", most_common_category)
print("Baseline Accuracy:", round(baseline_accuracy, 2))
print("Baseline Macro F1:", round(baseline_f1, 2))

print("\nBaseline Confusion Matrix:")
print(confusion_matrix(
    y_test,
    baseline_predictions,
    labels=["Account", "Billing", "Technical"]
))


# --------------------------------
# 7. LOGISTIC REGRESSION MODEL
# --------------------------------

model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

model.fit(X_train_tfidf, y_train)

predictions = model.predict(X_test_tfidf)

model_accuracy = accuracy_score(
    y_test, predictions
)

model_f1 = f1_score(
    y_test,
    predictions,
    average="macro",
    zero_division=0
)

print("\n========== MODEL RESULTS ==========")

print("Model Accuracy:", round(model_accuracy, 2))
print("Model Macro F1:", round(model_f1, 2))

print("\nModel Confusion Matrix:")
print(confusion_matrix(
    y_test,
    predictions,
    labels=["Account", "Billing", "Technical"]
))

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    zero_division=0
))


# --------------------------------
# 8. MISCLASSIFIED TICKETS
# --------------------------------

results = pd.DataFrame({
    "Ticket": X_test.values,
    "Actual": y_test.values,
    "Predicted": predictions
})

misclassified = results[
    results["Actual"] != results["Predicted"]
]

print("\n========== MISCLASSIFIED TICKETS ==========")

if len(misclassified) > 0:
    for index, row in misclassified.head(3).iterrows():
        print("\nTicket:", row["Ticket"])
        print("Actual:", row["Actual"])
        print("Predicted:", row["Predicted"])
        print(
            "Reason: Similar words or overlapping meaning "
            "may have confused the classifier."
        )
else:
    print("No misclassified tickets in this test split.")


# --------------------------------
# 9. KMEANS CLUSTERING
# --------------------------------

all_tfidf = vectorizer.fit_transform(X)

kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

clusters = kmeans.fit_predict(all_tfidf)

df_clean["cluster"] = clusters

print("\n========== KMEANS CLUSTERING ==========")

print("\nCluster vs Actual Category:")
print(pd.crosstab(
    df_clean["cluster"],
    df_clean["category"]
))

print("\nCluster Comparison:")

for cluster in sorted(df_clean["cluster"].unique()):
    cluster_data = df_clean[
        df_clean["cluster"] == cluster
    ]

    common_category = (
        cluster_data["category"].mode()[0]
    )

    print(
        f"Cluster {cluster} contains "
        f"{len(cluster_data)} tickets. "
        f"Most common category: {common_category}."
    )

print("\nDATA AUDIT AND MODEL EVALUATION COMPLETED!")