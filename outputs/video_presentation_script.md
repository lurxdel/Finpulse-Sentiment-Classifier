# IT414 Final Project — 2-Minute Video Presentation Script (120 Seconds)

### [0:00 – 0:15] Introduction & Dataset (15 seconds)
"Good day! I am **Luredel P. Dulangon** from **IT4R9**, presenting my IT414 Final Project: **FinPulse — Financial News Sentiment Classifier**.
My dataset is **Twitter Financial News Sentiment** from Hugging Face (`zeroshot/twitter-financial-news-sentiment`), with **11,931 labeled financial tweets** across three classes: **Bearish** (14.99%), **Bullish** (20.1%), and **Neutral** (64.91%)."

### [0:15 – 0:35] Data Preparation, Normalization & Feature Extraction (20 seconds)
"In Phase 2, I verified zero missing values and built `preprocess.py` to strip URLs, stock cashtags like `$AAPL`, and `@mentions`, expand contractions, lemmatize tokens, and preserve financial negation and directional words like *not*, *up*, and *down*.
After post-cleaning deduplication (11,491 unique records), I performed a stratified 80/20 split with **0.00% train-test overlap** and fitted TF-IDF unigrams and bigrams (**11,534 features**) strictly on the training set."

### [0:35 – 1:00] Text Classification Models & Evaluation Results (25 seconds)
"In Phases 3 and 4, I trained and evaluated **five classifiers** on identical splits: Multinomial Naive Bayes, Logistic Regression, Linear SVM, Random Forest, and XGBoost, using **Macro-averaged and Weighted-averaged Precision, Recall, and F1-score** alongside Accuracy and confusion matrices."

### [1:00 – 1:15] Best Model Selection & Justification (15 seconds)
"**Logistic Regression** achieved the highest **Macro F1-score of 0.7260**, **Weighted F1 of 0.7947**, and **Accuracy of 0.7930**, giving the best detection of minority Bearish and Bullish signals with calibrated probabilities."

### [1:15 – 1:55] Live System Demonstration (40 seconds)
"Now for the live system running locally with `python app.py` on **Flask** at `http://127.0.0.1:5000`.
1. Testing a **Bearish** downgrade headline returns a **Bearish Risk Alert** with probability bars and extracted NLP token chips.
2. Testing a **Bullish** earnings beat headline returns a **Bullish Positive Momentum Signal**.
3. Testing a schedule notice returns **Neutral**, and an ambiguous headline triggers the **Uncertain / Manual Analyst Review** safety gate."

### [1:55 – 2:00] Conclusion (5 seconds)
"This completes my Financial News Sentiment Classification System. Thank you for watching!"
