
import pandas as pd
import re
import string
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay


df = pd.read_csv("Tweets.csv")

print(df.head())
print("Dataset shape:", df.shape)
print(df["airline_sentiment"].value_counts())


STOPWORDS = set(ENGLISH_STOP_WORDS) - {"not", "no", "nor"}

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    words = text.split()
    words = [w for w in words if w not in STOPWORDS]
    return " ".join(words)


df = df[["text", "airline_sentiment"]].dropna()

df["clean_text"] = df["text"].apply(clean_text)

print("\nBEFORE:", df["text"].iloc[0][:200])
print("AFTER:", df["clean_text"].iloc[0][:200])


X = df["clean_text"]
y = df["airline_sentiment"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\nTraining tweets:", len(X_train))
print("Testing tweets:", len(X_test))


vectorizer = TfidfVectorizer(max_features=5000)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print("TF-IDF matrix shape:", X_train_tfidf.shape)


models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Naive Bayes": MultinomialNB(),
    "Linear SVM": LinearSVC()
}

results = {}

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for i, (name, model) in enumerate(models.items()):

    model.fit(X_train_tfidf, y_train)

    y_pred = model.predict(X_test_tfidf)

    acc = accuracy_score(y_test, y_pred)

    results[name] = acc

    print("\n==========", name, "==========")
    print(f"Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred))

    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, ax=axes[i], cmap="Blues"
    )

    axes[i].set_title(name)

plt.tight_layout()
plt.show()


print("\nAccuracy Comparison:")

for name, acc in results.items():
    print(f"{name}: {acc:.4f}")

best_name = max(results, key=results.get)
best_model = models[best_name]

print("\nBest Model:", best_name)


my_tweets = [
    "This airline provides excellent service",
    "My flight was delayed and the staff was rude",
    "The flight was okay, nothing special",
    "I am very happy with the airline service",
    "Worst airline experience ever"
]

for tweet in my_tweets:

    cleaned = clean_text(tweet)

    vec = vectorizer.transform([cleaned])

    prediction = best_model.predict(vec)[0]

    print(f"{tweet} --> {prediction}")
