# Natural Language Processing — Restaurant Reviews Sentiment

This small repo is the "Natural Language Processing" & analysis of a Restaurant Reviews. It trains a classical text classifier to predict sentiment (positive/negative) for restaurant reviews.

Files
- `natural_language_processing.ipynb` — Jupyter notebook containing the walkthrough: data import, text cleaning (NLTK), Bag-of-Words feature extraction, training a Gaussian Naive Bayes classifier, and evaluation.
- `Restaurant_Reviews.tsv` — Dataset (1000 labelled reviews, tab-separated values).

Quick summary
- Preprocessing: regex to remove non-letters, lowercasing, stopword removal (keeps "not"), Porter stemming.
- Features: CountVectorizer (Bag of Words) with max_features=1500.
- Model: Gaussian Naive Bayes (baseline) trained and evaluated on an 80/20 train/test split.

Requirements
- Python 3.8+ (Anaconda recommended)
- Packages: numpy, pandas, scikit-learn, nltk, matplotlib

Install dependencies (example using pip):

```powershell
python -m pip install -r requirements.txt
```

Example `requirements.txt` (create if you want reproducible installs):
```
numpy
pandas
scikit-learn
nltk
matplotlib
```

How to run
1. Open `natural_language_processing.ipynb` in Jupyter or VS Code.
2. Make sure `Restaurant_Reviews.tsv` is in the same folder.
3. Run the notebook cells in order. The notebook downloads NLTK stopwords the first time it runs.

Notes & next steps to reach higher accuracy
- This baseline often achieves ~70–78% accuracy depending on train/test split and preprocessing. Hitting 80% is plausible with the following low-risk improvements:
  - Use TF-IDF instead of raw counts.
  - Try MultinomialNB (better for count data) or LogisticRegression / LinearSVC.
  - Expand preprocessing: lemmatization, handle negation properly, keep emojis/punctuation if informative.
  - Use n-grams (bigrams) or character n-grams.
  - Use pretrained word embeddings or a small transformer (e.g., fine-tune DistilBERT) for best results.
  - Perform cross-validation and grid search to tune hyperparameters.

If you want, I can:
- Run quick experiments (TF-IDF + Logistic Regression, MultinomialNB) and report accuracies.
- Update the notebook with a tested improvement and add a small evaluation cell.
- Create a `requirements.txt` and helper script to reproduce results.

License
This repository contains educational code adapted from the Machine Learning A-Z course materials. Use for learning and personal projects.
