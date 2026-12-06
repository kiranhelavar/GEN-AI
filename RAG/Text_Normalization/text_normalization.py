class TextNormalization:
    def __init__(self):
        self.text = ""

    def remove_html_tags(self, text):
        # Implement HTML tag removal logic here
        import re
        clean_text = re.sub(r'<.*?>', '', text)
        return clean_text
    def remove_url(self, text):
        # Implement URL removal logic here
        import re
        clean_text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        return clean_text
    def lowercase(self, text):
        # Implement lowercase conversion logic here
        return text.lower()
    def expand_contractions(self, text):
        # Implement contraction expansion logic here
        import contractions
        expanded_text = contractions.fix(text)
        return expanded_text
    def remove_emojis(self, text):
        # Implement emoji removal logic here
        import re
        clean_text = re.sub(r'[^\w\s,]', '', text)
        return clean_text
    def correct_spelling(self, text):
        # Implement spelling correction logic here
        from spellchecker import SpellChecker
        spell = SpellChecker()
        corrected_text = ' '.join([spell.correction(word) for word in text.split()])
        return corrected_text
    def remove_punctuation(self, text):
        # Implement punctuation removal logic here
        import string
        clean_text = text.translate(str.maketrans('', '', string.punctuation))
        return clean_text
    def remove_extra_whitespace(self, text):
        # Implement extra whitespace removal logic here
        import re
        clean_text = re.sub(r'\s+', ' ', text).strip()
        return clean_text
    def remove_duplicate_content(self, text):
        # Implement duplicate content removal logic here
        lines = text.splitlines()
        unique_lines = list(dict.fromkeys(lines))
        return '\n'.join(unique_lines)
    def Tokenization(self, text):
        # Implement tokenization logic here
        from nltk.tokenize import word_tokenize
        tokens = word_tokenize(text)
        return tokens
    def lemmatization(self, text):
        # Implement lemmatization logic here
        from nltk.stem import WordNetLemmatizer
        lemmatizer = WordNetLemmatizer()
        lemmatized_text = ' '.join([lemmatizer.lemmatize(word) for word in text.split()])
        return lemmatized_text

    def normalize_text(self, text):
        # Apply all normalization steps in sequence
        text = self.remove_html_tags(text)
        text = self.remove_url(text)
        text = self.lowercase(text)
        text = self.expand_contractions(text)
        text = self.remove_emojis(text)
        text = self.correct_spelling(text)
        text = self.remove_punctuation(text)
        text = self.remove_extra_whitespace(text)
        text = self.remove_duplicate_content(text)
        tokens = self.Tokenization(text)
        lemmatized_text = self.lemmatization(' '.join(tokens))
        return lemmatized_text