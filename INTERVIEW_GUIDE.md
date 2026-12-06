# Interview & Resume Guide

## Resume points
**Fake News Detection System** | Python, Pandas, Scikit-learn, Streamlit
- Built an end-to-end ML web app that classifies news text as Real/Fake using TF-IDF features and Logistic Regression on ~44k labelled articles.
- Cleaned text with Pandas/regex (lowercasing, link and symbol removal, duplicate removal, removal of source-tag leakage) and evaluated using accuracy, precision, recall, F1 and confusion matrix.
- Developed a Streamlit interface with confidence score, CSV-based prediction history, analytics and clear-history option.

## Workflow in simple words
1. Dataset load (Fake.csv + True.csv) and labels: Fake = 0, Real = 1
2. Cleaning: title + text join, duplicates remove, lowercase, symbols remove
3. Train/test split 80/20 (test data model ne kabhi nahi dekha)
4. TF-IDF: text ko numbers me badla
5. Logistic Regression train hua
6. Test data par evaluate kiya
7. Model aur vectorizer `.joblib` me save kiye
8. Streamlit app wahi saved model load karke naye text par predict karti hai
9. Har prediction `history.csv` me save hoti hai, analytics us file se bante hain

## Questions and answers

**What problem does this project solve?**
Fake news fast phailti hai. Ye project ek ML model se news text ko analyse karke batata hai ki wo Real jaisi lag rahi hai ya Fake jaisi, ek first-level screening tool ki tarah. Ye fact-checker ka replacement nahi hai.

**Why Python?**
Easy syntax, aur ML ke liye ready libraries hain (Pandas, Scikit-learn), aur Streamlit se bina HTML/JS ke web app ban jaati hai.

**What is Machine Learning?**
Computer ko rules likhne ke bajay examples se seekhne dena. Humne labelled news (Real/Fake) di, model ne patterns seekhe, aur ab wo naye text par predict karta hai.

**What is TF-IDF?**
Text ko numbers me badalne ka tarika. TF (Term Frequency) = word document me kitni baar aaya. IDF (Inverse Document Frequency) = word kitne documents me aata hai; jo word har jagah aata hai ("the") uska weight kam, jo kam jagah aata hai uska weight zyada.

**What is Logistic Regression?**
Ek classification algorithm. Ye features (TF-IDF values) ke weighted sum se 0 se 1 ke beech probability nikalta hai. 0.5 se upar = Real, neeche = Fake. Confidence score wahi probability hai.

**How does prediction work?**
User text -> same `clean_text()` -> saved TF-IDF vectorizer se numbers -> saved model se `predict_proba` -> label + confidence -> screen par dikhao aur history.csv me save karo.

**What is accuracy? Why not only accuracy?**
Accuracy = sahi predictions / total predictions. Par precision (jo "Real" bola unme kitne sach me Real), recall (sach me Real me se kitne pakde) aur F1 (dono ka balance) bhi dekhte hain, kyunki sirf accuracy imbalanced data me dhokha de sakti hai.

**What is a confusion matrix? Explain false positive / false negative.**
2x2 table jo sahi aur galat predictions ka breakdown dikhati hai. Is project me positive class = Real hai.
- False positive (FP): Fake news ko Real bol diya. Jhooth bharosemand lagne lagta hai.
- False negative (FN): Real news ko Fake bol diya. Sahi khabar galat tareeke se block ho sakti hai.
Dono galtiyon ka nuksan alag hota hai, isliye sirf accuracy nahi, precision aur recall bhi dekhte hain.

**What are the limitations?**
Dataset bias (mostly US politics 2016-17), source/style shortcut (Reuters), fact verification nahi karta, naye topics par kamzor, sirf English. 100% accuracy ka claim nahi kar sakte.

**Why 99% accuracy but still not reliable?**
Test data usi dataset se aaya hai jisme train data tha; real duniya ka news alag style ka ho sakta hai (distribution shift).

**What is data leakage? Did you handle it?**
Jab training me aisi cheez aa jaaye jo asli problem ka hissa nahi (jaise "(Reuters)" tag jo sirf real news me tha). Humne `utils.py` me wo hataya. Vectorizer ko sirf train data par fit kiya, test par nahi.

**Why save the vectorizer too?**
Model sirf us TF-IDF vocabulary ko samajhta hai jisse train hua. App me wahi vectorizer chahiye warna numbers ka matlab badal jaayega.

**What exactly did you implement?**
(Apne shabdon me bolo) Data cleaning pipeline, TF-IDF + Logistic Regression training, evaluation, model saving, Streamlit UI, CSV history aur analytics, README aur GitHub upload.
