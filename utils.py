# utils.py
# Ye file text ko saaf (clean) karne ka kaam karti hai.
# Training (train_model.py) aur app (app.py) dono yahi function use karte hain,
# taaki dono jagah text EXACTLY same tarike se clean ho.

import re


def clean_text(text):
    """Raw news text ko model ke liye saaf karta hai."""
    text = str(text)

    # 1. "WASHINGTON (Reuters) -" jaisa source tag hata do.
    #    Dataset me sirf Real news me ye tag hota hai, model isko shortcut bana leta.
    text = re.sub(r"^.{0,80}?\(reuters\)\s*-?\s*", "", text, flags=re.IGNORECASE)

    # 2. Sab kuch small letters me
    text = text.lower()

    # 3. Links hatao
    text = re.sub(r"http\S+|www\.\S+", " ", text)

    # 4. 'reuters' word kahin bhi ho to hata do (same reason as step 1)
    text = re.sub(r"\breuters\b", " ", text)

    # 5. Sirf English letters rakho (numbers, symbols hata do)
    text = re.sub(r"[^a-z\s]", " ", text)

    # 6. Extra spaces hatao
    text = re.sub(r"\s+", " ", text).strip()
    return text
