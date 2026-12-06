import re
import string

import contractions
import emoji
from textblob import TextBlob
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
    10: "Remove punctuation",
}


class TextCleaner:
    def __init__(self, path="note.txt"):
        if path.lower().endswith(".pdf"):
            docs = PyPDFLoader(path).load()
        else:
            docs = TextLoader(path, encoding="utf-8").load()
        self.data = "\n".join(doc.page_content for doc in docs)

    def step1_lowercase(self, data):
        return data.lower()

    def step2_remove_extra_spaces(self, data):
        return re.sub(r"\s+", " ", data).strip()

    def step3_remove_special_chars(self, data):
        return re.sub(r"[^\w\s.]", "", data)

    def step4_remove_urls(self, data):
        return re.sub(r"https?://\S+|www\.\S+", "", data)

    def step5_remove_html_tags(self, data):
        return re.sub(r"<[^>]+>", "", data)

    def step6_remove_duplicate_sentences(self, data):
        sentences = re.split(r"(?<=[.!?])\s+", data)
        unique = dict.fromkeys(s.strip() for s in sentences if s.strip())
        return " ".join(unique)

    def step7_remove_emojis(self, data):
        return emoji.replace_emoji(data, "")

    def step8_expand_contractions(self, data):
        return contractions.fix(data)

    def step9_correct_spelling(self, data):
        return str(TextBlob(data).correct())

    def step10_remove_punctuation(self, data):
        return data.translate(str.maketrans("", "", string.punctuation))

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
            10: self.step10_remove_punctuation,
        }
        func = steps.get(step_no)
        return func(data) if func else data

    def clean_text(self):
        data = self.data
        for step_no in range(1, 11):
            while True:
                answer = input(f"Apply Step {step_no} ({STEP_NAMES[step_no]})? (y/n): ").strip().lower()
                if answer in ("y", "n"):
                    break
                print("Please enter 'y' or 'n'.")

            if answer == "y":
                data = self.apply_step(step_no, data)
                print(f"  -> Step {step_no} applied.")
            else:
                print(f"  -> Step {step_no} skipped.")
        return data

cleaner = TextCleaner("note.txt")
cleaned = cleaner.clean_text()
print("\n--- Cleaned Text ---")
print(cleaned)