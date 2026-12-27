
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.metrics import ConfusionMatrixDisplay


# Load CSV Files
train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

print("Amazon Review Dataset Loaded Successfully!")


# Text Cleaning Function
def clean_text(text):

    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text)

    return text.strip()


# Prepare Dataset
train = train.dropna(subset=['review_text', 'label'])
test = test.dropna(subset=['review_text', 'label'])

train = train.drop_duplicates()
test = test.drop_duplicates()

train['clean_review'] = train['review_text'].apply(clean_text)
test['clean_review'] = test['review_text'].apply(clean_text)

# Separate Features and Labels
X_train = train['clean_review']
y_train = train['label'].astype(str).str.lower().str.strip()

X_test = test['clean_review']
y_test = test['label'].astype(str).str.lower().str.strip()


# TF-IDF Feature Extraction
vectorizer = TfidfVectorizer(max_features=5000)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)


# Create Model
model = LogisticRegression(max_iter=1000)

trained = False


# 1. Display Dataset
def display_dataset():

    print("\nTRAINING DATASET")
    print(train.head(10))

    print("\nTESTING DATASET")
    print(test.head(10))

    print("\nTraining Records:", len(train))
    print("Testing Records:", len(test))


# 2. Clean Review Text
def clean_reviews():

    print("\nOriginal Review:")
    print(train['review_text'].iloc[0])

    print("\nCleaned Review:")
    print(train['clean_review'].iloc[0])

    print("\nText Cleaning Completed!")


# 3. Sentiment Distribution
def sentiment_distribution():

    counts = train['label'].value_counts()

    print("\nSentiment Distribution:")
    print(counts)

    counts.plot(kind='bar')

    plt.title("Amazon Review Sentiment Distribution")
    plt.xlabel("Sentiment")
    plt.ylabel("Number of Reviews")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.show()


# 4. Train Machine Learning Model
def train_model():

    global trained

    print("\nTraining Logistic Regression Model...")

    model.fit(X_train_tfidf, y_train)

    trained = True

    print("Model Trained Successfully!")


# 5. Model Evaluation
def evaluate_model():

    if not trained:
        print("\nPlease train the model first!")
        return

    predictions = model.predict(X_test_tfidf)

    accuracy = accuracy_score(y_test, predictions)

    f1 = f1_score(y_test, predictions, average='weighted')

    print("\nMODEL EVALUATION")

    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("F1 Score:", round(f1, 4))

    print("\nClassification Report:")
    print(classification_report(y_test, predictions))


# 6. Predict New Review
def predict_review():

    if not trained:
        print("\nPlease train the model first!")
        return

    review = input("\nEnter a product review: ")

    cleaned = clean_text(review)

    features = vectorizer.transform([cleaned])

    prediction = model.predict(features)

    print("\nReview:", review)
    print("Predicted Sentiment:", prediction[0].upper())


# 7. Confusion Matrix
def show_confusion_matrix():

    if not trained:
        print("\nPlease train the model first!")
        return

    predictions = model.predict(X_test_tfidf)

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=model.classes_
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=model.classes_
    )

    display.plot(cmap='Blues')

    plt.title("Sentiment Analysis Confusion Matrix")
    plt.tight_layout()
    plt.show()


# 8. Test Multiple Reviews
def multiple_reviews():

    if not trained:
        print("\nPlease train the model first!")
        return

    n = int(input("\nHow many reviews do you want to test? "))

    for i in range(n):

        review = input("\nEnter Review " + str(i + 1) + ": ")

        cleaned = clean_text(review)

        features = vectorizer.transform([cleaned])

        result = model.predict(features)

        print("Sentiment:", result[0].upper())


# Main Menu
while True:

    print("\n======================================")
    print(" AMAZON PRODUCT REVIEW SENTIMENT ANALYSIS")
    print("======================================")

    print("1. Display Dataset")
    print("2. Clean Review Text")
    print("3. Sentiment Distribution")
    print("4. Train Machine Learning Model")
    print("5. Evaluate Model")
    print("6. Predict New Review")
    print("7. Confusion Matrix")
    print("8. Test Multiple Reviews")
    print("9. Exit")

    choice = input("\nEnter your choice (1-9): ")

    if choice == '1':
        display_dataset()

    elif choice == '2':
        clean_reviews()

    elif choice == '3':
        sentiment_distribution()

    elif choice == '4':
        train_model()

    elif choice == '5':
        evaluate_model()

    elif choice == '6':
        predict_review()

    elif choice == '7':
        show_confusion_matrix()

    elif choice == '8':
        multiple_reviews()

    elif choice == '9':
        print("\nThank you for using Sentiment Analysis!")
        break

    else:
        print("\nInvalid Choice! Please enter 1 to 9.")
