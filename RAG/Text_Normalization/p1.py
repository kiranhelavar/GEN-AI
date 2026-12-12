import re
import string
import nltk
import contractions
import emoji

from textblob import TextBlob
from nltk.tokenize import wordpunct_tokenize
from nltk.stem import (
    WordNetLemmatizer,
    PorterStemmer,
    LancasterStemmer,
    SnowballStemmer
)

from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader
)


# Download required NLTK data
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)


# Step names in the required order
STEP_NAMES = {
    1: "Text Extraction",
    2: "Remove HTML Tags",
    3: "Remove URLs",
    4: "Lowercase",
    5: "Expand Contractions",
    6: "Remove Emojis",
    7: "Correct Spelling",
    8: "Remove Punctuation",
    9: "Remove Extra Whitespaces",
    10: "Remove Duplicate Content",
    11: "Tokenization",
    12: "Lemmatization / Stemming"
}


# Yes / No function
def ask_yes_no(question):

    while True:

        answer = input(question + " (yes/no): ").strip().lower()

        if answer in ["yes", "y"]:
            return True

        elif answer in ["no", "n"]:
            return False

        else:
            print("Please enter yes or no.")


# ==================================================
# TEXT CLEANER CLASS
# ==================================================

class TextCleaner:

    def __init__(self, path):

        self.path = path
        self.data = ""

    # 1. Text Extraction
    def text_extraction(self):

        if self.path.lower().endswith(".pdf"):

            docs = PyPDFLoader(self.path).load()

        else:

            docs = TextLoader(
                self.path,
                encoding="utf-8"
            ).load()

        self.data = "\n".join(
            doc.page_content for doc in docs
        )

        return self.data

    # 2. Remove HTML Tags
    def remove_html_tags(self, data):

        return re.sub(r"<[^>]+>", "", data)

    # 3. Remove URLs
    def remove_urls(self, data):

        return re.sub(
            r"https?://\S+|www\.\S+",
            "",
            data
        )

    # 4. Lowercase
    def lowercase(self, data):

        return data.lower()

    # 5. Expand Contractions
    def expand_contractions(self, data):

        return contractions.fix(data)

    # 6. Remove Emojis
    def remove_emojis(self, data):

        return emoji.replace_emoji(data, "")

    # 7. Correct Spelling
    def correct_spelling(self, data):

        return str(TextBlob(data).correct())

    # 8. Remove Punctuation
    def remove_punctuation(self, data):

        return data.translate(
            str.maketrans("", "", string.punctuation)
        )

    # 9. Remove Extra Whitespaces
    def remove_extra_whitespaces(self, data):

        return re.sub(r"\s+", " ", data).strip()

    # 10. Remove Duplicate Content
    def remove_duplicate_content(self, data):

        sentences = re.split(
            r"(?<=[.!?])\s+",
            data
        )

        unique_sentences = []
        seen = set()

        for sentence in sentences:

            sentence = sentence.strip()

            if sentence and sentence.lower() not in seen:

                unique_sentences.append(sentence)
                seen.add(sentence.lower())

        return " ".join(unique_sentences)

    # 11. Tokenization
    def tokenization(self, data):

        return wordpunct_tokenize(data)

    # Execute steps 1 to 11
    def clean_text(self):

        data = self.data

        functions = {
            1: self.text_extraction,
            2: self.remove_html_tags,
            3: self.remove_urls,
            4: self.lowercase,
            5: self.expand_contractions,
            6: self.remove_emojis,
            7: self.correct_spelling,
            8: self.remove_punctuation,
            9: self.remove_extra_whitespaces,
            10: self.remove_duplicate_content,
            11: self.tokenization
        }

        for step in range(1, 12):

            if ask_yes_no(
                f"Apply Step {step}: {STEP_NAMES[step]}?"
            ):

                if step == 1:

                    data = functions[step]()

                else:

                    data = functions[step](data)

                print(f"Step {step} applied successfully.")

            else:

                print(f"Step {step} skipped.")

        return data


# ==================================================
# LEMMATIZATION CLASS
# ==================================================

class Lemmatization:

    def __init__(self):

        self.lemmatizer = WordNetLemmatizer()

    def apply_lemmatization(self, data):

        if isinstance(data, list):

            return [
                self.lemmatizer.lemmatize(word)
                for word in data
            ]

        return re.sub(
            r"\b[A-Za-z]+\b",
            lambda m: self.lemmatizer.lemmatize(m.group()),
            data
        )


# ==================================================
# STEMMING CLASS
# ==================================================

class Stemming:

    def __init__(self):

        self.porter = PorterStemmer()

        self.lancaster = LancasterStemmer()

        self.snowball = SnowballStemmer("english")

    # Porter Stemmer
    def porter_stemming(self, data):

        return self.apply_stemmer(data, self.porter)

    # Lancaster Stemmer
    def lancaster_stemming(self, data):

        return self.apply_stemmer(data, self.lancaster)

    # Snowball Stemmer
    def snowball_stemming(self, data):

        return self.apply_stemmer(data, self.snowball)

    # Common function
    def apply_stemmer(self, data, stemmer):

        if isinstance(data, list):

            return [
                stemmer.stem(word)
                for word in data
            ]

        return re.sub(
            r"\b[A-Za-z]+\b",
            lambda m: stemmer.stem(m.group()),
            data
        )

    # Ask separately for all three stemmers
    def apply_stemming(self, data):

        if ask_yes_no("Apply Porter Stemmer?"):

            data = self.porter_stemming(data)

            print("Porter Stemmer applied.")

        else:

            print("Porter Stemmer skipped.")

        if ask_yes_no("Apply Lancaster Stemmer?"):

            data = self.lancaster_stemming(data)

            print("Lancaster Stemmer applied.")

        else:

            print("Lancaster Stemmer skipped.")

        if ask_yes_no("Apply Snowball Stemmer?"):

            data = self.snowball_stemming(data)

            print("Snowball Stemmer applied.")

        else:

            print("Snowball Stemmer skipped.")

        return data


# ==================================================
# RAG TEXT PREPROCESSING
# ==================================================

# Enter your file name
cleaner = TextCleaner("note.txt")

# Apply steps 1 to 11
cleaned = cleaner.clean_text()


# Step 12: Lemmatization / Stemming
if ask_yes_no("Apply Step 12: Lemmatization / Stemming?"):

    # Lemmatization
    if ask_yes_no("Apply Lemmatization?"):

        lemma = Lemmatization()

        cleaned = lemma.apply_lemmatization(cleaned)

        print("Lemmatization applied.")

    else:

        print("Lemmatization skipped.")

    # Stemming
    if ask_yes_no("Apply Stemming?"):

        stem = Stemming()

        cleaned = stem.apply_stemming(cleaned)

    else:

        print("Stemming skipped.")

else:

    print("Step 12 skipped.")


# ==================================================
# FINAL CLEANED TEXT
# ==================================================

print("\n========== FINAL CLEANED TEXT ==========\n")

if isinstance(cleaned, list):

    print(" ".join(cleaned))

else:

    print(cleaned)


# ==================================================
# RAG TEXT CHUNKING
# ==================================================

if ask_yes_no("Do you want to split the cleaned text into RAG chunks?"):

    chunk_size = 500
    overlap = 50

    if isinstance(cleaned, list):
        cleaned = " ".join(cleaned)

    chunks = []

    start = 0

    while start < len(cleaned):

        end = start + chunk_size

        chunks.append(cleaned[start:end])

        start += chunk_size - overlap

    print("\n========== RAG TEXT CHUNKS ==========\n")

    for i, chunk in enumerate(chunks, start=1):

        print(f"\nChunk {i}:")
        print(chunk)

    print("\nTotal chunks:", len(chunks))

else:

    print("Chunking skipped.")