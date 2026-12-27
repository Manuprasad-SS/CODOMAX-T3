# Amazon Product Review Sentiment Analysis Using Python

## Project Overview

This project uses Machine Learning to classify Amazon product reviews into two categories: Positive and Negative. It analyzes customer review text and predicts customer sentiment using Natural Language Processing (NLP) techniques.

## Objective

To develop a sentiment classification application that identifies whether a customer review expresses a positive or negative opinion about a product.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- TF-IDF Vectorization
- Logistic Regression

## Dataset

The project uses the Amazon Reviews dataset from Hugging Face (Cleanlab).

**Dataset Source:** https://huggingface.co/datasets/Cleanlab/amazon-reviews

The dataset contains two columns:

| Column | Description |
|---|---|
| review_text | Customer product review |
| label | Positive or negative sentiment |

### Dataset Files

- `train.csv` – Used to train the machine learning model.
- `test.csv` – Used to evaluate model performance.

## Project Features

1. Display Dataset – Displays training and testing records.
2. Text Cleaning – Removes unwanted characters and converts text into lowercase.
3. Sentiment Distribution – Displays positive and negative review counts.
4. Model Training – Trains a Logistic Regression classifier.
5. Model Evaluation – Calculates accuracy and F1-score.
6. Sentiment Prediction – Predicts sentiment for a new customer review.
7. Confusion Matrix – Visualizes classification performance.
8. Multiple Review Testing – Predicts sentiment for multiple reviews.

## Machine Learning Workflow

1. Load the Amazon reviews dataset.
2. Clean and preprocess review text.
3. Convert text into numerical features using TF-IDF.
4. Split data into training and testing sets using the provided CSV files.
5. Train the Logistic Regression model.
6. Predict review sentiment.
7. Evaluate performance using Accuracy and F1-score.

## Project Structure

```text
Amazon-Sentiment-Analysis/
│
├── sentiment_analysis.py
├── train.csv
├── test.csv
├── README.md
└── requirements.txt
```

## Installation

Install the required Python libraries:

```bash
pip install pandas numpy matplotlib scikit-learn
```

## How to Run

**Step 1:** Download the dataset files (`train.csv` and `test.csv`).

**Step 2:** Place both CSV files in the project folder.

**Step 3:** Open the project in VS Code.

**Step 4:** Run the Python program:

```bash
python sentiment_analysis.py
```

**Step 5:** Select an option from the menu.

**Step 6:** Train the model before performing predictions or evaluation.

## Evaluation Metrics

The model performance is evaluated using:

- Accuracy Score
- F1-Score
- Classification Report
- Confusion Matrix

## Learning Outcomes

- Understanding Natural Language Processing concepts.
- Learning text preprocessing and cleaning.
- Converting text into numerical features using TF-IDF.
- Training a machine learning classification model.
- Evaluating model performance.
- Predicting sentiment from new customer reviews.

## Conclusion

This project demonstrates how Machine Learning and Natural Language Processing can be used to analyze customer opinions and classify product reviews as positive or negative. It provides practical experience in text processing, model training, prediction, and performance evaluation.