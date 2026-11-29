# Lesson 10 – Introduction to NLP: Amazon Alexa Review Classification (Lab Activity 10)

**Author:** Meryulis Zambrano
**Program:** Business Intelligence Analyst Diploma – Willis College
**Course:** Introduction to AI

## Project Overview
This lab uses **Natural Language Processing (NLP)** and a **TensorFlow neural network** to classify Amazon Alexa customer reviews as **Positive (1)** or **Negative (0)**.

**Dataset:** `amazon_alexa.tsv` – 3,150 reviews with rating, date, product variation, review text and feedback ([Kaggle](https://www.kaggle.com/sid321axn/amazon-alexa-reviews)).

## Steps
1. Load the dataset and EDA (class balance, ratings, product variations, review length, top words in negative reviews)
2. Data preprocessing – One-Hot Encoding of `variation`
3. Tokenization with `CountVectorizer` (bag of words)
4. Train/test split (80/20, stratified)
5. Neural network model (Dense 400 → 200 → 1, sigmoid)
6. Model training (10 epochs, with validation data)
7. Evaluation: confusion matrix, classification report, loss and accuracy plots

## Key Findings
- The data is imbalanced: **92% positive** and **8% negative** reviews.
- `feedback` comes directly from `rating` (1-2 = negative, 3-5 = positive), so `rating` was removed to avoid data leakage.
- Negative reviews are longer and mention the device **not working**, **sound/music** and the **screen**.

## Results
| Data | Accuracy | Negative recall | Positive recall |
|---|---|---|---|
| Training | 98% | 81% | 100% |
| Test | 95% | 43% | 99% |

The model is very good at detecting positive reviews, but finds only 22 of 51 negative reviews in the test data. The loss plot shows overfitting. Possible improvements: class weights, fewer epochs/EarlyStopping and TF-IDF.

## Files
| File | Description |
|---|---|
| `Lesson_10_lab_NLP_classification_Meryulis.ipynb` | Colab/Jupyter notebook with code and outputs |
| `Lesson_10_lab_NLP_classification_Meryulis.pdf` | PDF version of the notebook with outputs |
| `amazon_alexa.tsv` | Dataset |
| `README.md` | Project overview and instructions |

## Technologies
Python 3 · pandas · NumPy · matplotlib · seaborn · scikit-learn · TensorFlow/Keras

## How to Run
**Option 1 – Google Colab**
1. Open the notebook in Google Colab.
2. Upload `amazon_alexa.tsv` using the **folder icon** on the left.
3. Click **Runtime → Run all**.

**Option 2 – Run locally (Jupyter)**
```bash
git clone <your-repository-link>
cd <repository-folder>
pip install pandas numpy matplotlib seaborn scikit-learn tensorflow notebook
jupyter notebook Lesson_10_lab_NLP_classification_Meryulis.ipynb
```
Keep `amazon_alexa.tsv` in the same folder as the notebook.

*Note: neural network results can change slightly between runs or computers (CPU vs GPU).*
