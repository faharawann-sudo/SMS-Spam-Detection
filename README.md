# SMS Spam Detection (AIC354 Assignment 4)

End-to-end ML system: TF-IDF + 6 algorithms compared with 10-fold stratified CV on 5,156 unique English SMS messages (spam is ~12%); best model (Multinomial Naive Bayes, spam F1 ~0.95) deployed as a Streamlit app.

- `SMS_Spam_Detection.ipynb`: full pipeline
- `app.py`: Streamlit web app
- `model/`: trained pipeline and comparison table
- `data/sms_spam.csv`: dataset (multilingual; English subset used)

Run locally: `pip install -r requirements.txt` then `streamlit run app.py`

Live app: https://smsspambyfahar.streamlit.app
