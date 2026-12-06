import re
import string

import contractions
import emoji
import nltk
from textblob import TextBlob
from nltk.stem import (
    WordNetLemmatizer,
    PorterStemmer,
    LancasterStemmer,
    SnowballStemmer
)
from langchain_community.document_loaders import TextLoader, PyPDFLoader

STEP_NAMES = {
    1: "Lowercase",
    2: "Remove extra spaces",
    3: "Remove special characters",
    4: "Remove URLs",
    5: "Remove HTML tags",
    6: "Remove duplicate sentences",
    7: "Remove emojis",
    8: "Expand contractions",
    9: "Correct spelling",
    10: "Remove punctuation"
}

def ask_yes_no(question):
    while True:
        answer = input(question + " (y/n): ").strip().lower()

        if answer in ("y", "n"):
            return answer

        print("Please enter y or n.")


class TextCleaner:

    def __init__(self, path="note.txt"):

        if path.lower().endswith(".pdf"):
            docs = PyPDFLoader(path).load()
        else:
            docs = TextLoader(path, encoding="utf-8").load()

        self.data = "\n".join(
            doc.page_content for doc in docs
        )

    def step1_lowercase(self, data):
        return data.lower()

    def step2_remove_extra_spaces(self, data):
        return re.sub(r"\s+", " ", data).strip()

    def step3_remove_special_chars(self, data):
        return re.sub(r"[^\w\s.]", "", data)

    def step4_remove_urls(self, data):
        return re.sub(
            r"https?://\S+|www\.\S+", "", data
        )

    def step5_remove_html_tags(self, data):
        return re.sub(r"<[^>]+>", "", data)

    def step6_remove_duplicate_sentences(self, data):

        sentences = re.split(
            r"(?<=[.!?])\s+", data
        )

        unique = dict.fromkeys(
            s.strip() for s in sentences if s.strip()
        )

        return " ".join(unique)

    def step7_remove_emojis(self, data):
        return emoji.replace_emoji(data, "")

    def step8_expand_contractions(self, data):
        return contractions.fix(data)

    def step9_correct_spelling(self, data):
        return str(TextBlob(data).correct())

    def step10_remove_punctuation(self, data):
        return data.translate(
            str.maketrans("", "", string.punctuation)
        )

    def apply_step(self, step_no, data):

        steps = {
            1: self.step1_lowercase,
            2: self.step2_remove_extra_spaces,
            3: self.step3_remove_special_chars,
            4: self.step4_remove_urls,
            5: self.step5_remove_html_tags,
            6: self.step6_remove_duplicate_sentences,
            7: self.step7_remove_emojis,
            8: self.step8_expand_contractions,
            9: self.step9_correct_spelling,
            10: self.step10_remove_punctuation
        }

        func = steps.get(step_no)

        return func(data) if func else data

    def clean_text(self):

        data = self.data

        for step_no in range(1, 11):

            answer = ask_yes_no(
                f"Apply Step {step_no} "
                f"({STEP_NAMES[step_no]})?"
            )

            if answer == "y":

                data = self.apply_step(step_no, data)

                print(f"Step {step_no} applied.")

            else:
                print(f"Step {step_no} skipped.")

        return data


class Lemmatization:

    def __init__(self):

        nltk.download("wordnet", quiet=True)
        nltk.download("omw-1.4", quiet=True)

        self.lemmatizer = WordNetLemmatizer()

    def apply_lemmatization(self, data):

        return re.sub(
            r"\b[A-Za-z]+\b",
            lambda m: self.lemmatizer.lemmatize(m.group(0)),
            data
        )


class Stemming:

    def __init__(self):

        self.porter_stemmer = PorterStemmer()

        self.lancaster_stemmer = LancasterStemmer()

        self.snowball_stemmer = SnowballStemmer("english")

    # Porter Stemmer
    def porter_stemming(self, data):

        return re.sub(
            r"\b[A-Za-z]+\b",
            lambda m: self.porter_stemmer.stem(m.group(0)),
            data
        )

    # Lancaster Stemmer
    def lancaster_stemming(self, data):

        return re.sub(
            r"\b[A-Za-z]+\b",
            lambda m: self.lancaster_stemmer.stem(m.group(0)),
            data
        )

    # Snowball Stemmer
    def snowball_stemming(self, data):

        return re.sub(
            r"\b[A-Za-z]+\b",
            lambda m: self.snowball_stemmer.stem(m.group(0)),
            data
        )

    # Ask separately for all three stemmers
    def apply_stemming(self, data):

        if ask_yes_no("Apply Porter Stemmer?") == "y":

            data = self.porter_stemming(data)

            print("Porter Stemmer applied.")

        else:
            print("Porter Stemmer skipped.")

        if ask_yes_no("Apply Lancaster Stemmer?") == "y":

            data = self.lancaster_stemming(data)

            print("Lancaster Stemmer applied.")

        else:
            print("Lancaster Stemmer skipped.")

        if ask_yes_no("Apply Snowball Stemmer?") == "y":

            data = self.snowball_stemming(data)

            print("Snowball Stemmer applied.")

        else:
            print("Snowball Stemmer skipped.")

        return data


cleaner = TextCleaner("note.txt")

cleaned = cleaner.clean_text()

# Lemmatization
if ask_yes_no("Apply Lemmatization?") == "y":

    lemma = Lemmatization()

    cleaned = lemma.apply_lemmatization(cleaned)

    print("Lemmatization applied.")

else:
    print("Lemmatization skipped.")


# Stemming
if ask_yes_no("Apply Stemming?") == "y":

    stem = Stemming()

    cleaned = stem.apply_stemming(cleaned)

else:
    print("All stemming methods skipped.")


# Final output
print("\n========== CLEANED TEXT ==========")

print(cleaned)
