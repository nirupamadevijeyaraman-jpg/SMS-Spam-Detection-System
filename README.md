# SMS Spam Detection System

A beginner-friendly text-classification project that labels a message as `spam` or `ham` (normal) using TF-IDF features and Multinomial Naive Bayes.

## Features
- Enter a text message in a Streamlit interface.
- Predict whether the message looks like spam or normal.
- Display the model's estimated spam probability.
- Train the model from the included CSV dataset.
- Automatically create the model file on first app launch.

## Project structure
```text
SMS-Spam-Detection-System/
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── LICENSE
├── .gitignore
└── data/
    └── messages.csv
```

## Run locally
1. Install Python 3.9 or newer.
2. Extract the ZIP and open this folder in VS Code.
3. Open Terminal → New Terminal.
4. Install dependencies:
   ```bash
   python -m pip install -r requirements.txt
   ```
5. Run the application:
   ```bash
   python -m streamlit run app.py
   ```
6. Open the local URL shown in the terminal, usually `http://localhost:8501`.

## Train manually (optional)
```bash
python train_model.py
```

## How it works
- **TF-IDF** converts message text into numeric features.
- **Multinomial Naive Bayes** learns patterns associated with the sample spam and normal labels.
- The trained pipeline is saved as `spam_model.pkl`.

## Dataset and limitations
The included `data/messages.csv` contains a small illustrative dataset for learning and demonstration. It is not a representative or independently validated SMS dataset. Real messages may be classified incorrectly. Do not rely on this demo to detect fraud, protect accounts, or make security decisions. For a serious project, use a larger, licensed, representative dataset and evaluate it on a separate test set.

## Built with
Python, Streamlit, Pandas and scikit-learn.
