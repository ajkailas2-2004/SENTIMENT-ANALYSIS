import re
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score, classification_report

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)

df = pd.read_csv("nlp_dataset_2.csv").dropna(subset=["Comment", "Emotion"]).drop_duplicates()

stop_words = set(stopwords.words("english"))

def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = word_tokenize(text)
    tokens = [w for w in tokens if w not in stop_words and len(w) > 1]
    return " ".join(tokens)

df["Cleaned_Comment"] = df["Comment"].apply(preprocess_text)

X_train, X_test, y_train, y_test = train_test_split(
    df["Cleaned_Comment"],
    df["Emotion"],
    test_size=0.2,
    random_state=42,
    stratify=df["Emotion"],
)

vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=10000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

nb_model = MultinomialNB()
nb_model.fit(X_train_vec, y_train)
nb_preds = nb_model.predict(X_test_vec)

svm_model = LinearSVC(random_state=42)
svm_model.fit(X_train_vec, y_train)
svm_preds = svm_model.predict(X_test_vec)

results = pd.DataFrame({
    "Model": ["Naive Bayes", "Support Vector Machine"],
    "Accuracy": [
        accuracy_score(y_test, nb_preds),
        accuracy_score(y_test, svm_preds),
    ],
    "Weighted F1": [
        f1_score(y_test, nb_preds, average="weighted"),
        f1_score(y_test, svm_preds, average="weighted"),
    ],
    "Macro F1": [
        f1_score(y_test, nb_preds, average="macro"),
        f1_score(y_test, svm_preds, average="macro"),
    ],
})

print(results.to_string(index=False))
print(classification_report(y_test, nb_preds))
print(classification_report(y_test, svm_preds))