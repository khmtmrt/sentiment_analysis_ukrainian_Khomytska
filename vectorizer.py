import numpy as np
from gensim.models import Word2Vec
import os
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib

class ReviewVectorizer:
    def __init__(self, vector_size=300, window=5, min_count=2, model_path="word2vec.model", tfidf_path="tfidf.pkl"):
        """
        Ініціалізація векторизатора на основі Word2Vec та символьного TF-IDF (для боротьби з помилками).
        """
        self.vector_size = vector_size
        self.window = window
        self.min_count = min_count
        self.model_path = model_path
        self.tfidf_path = tfidf_path
        self.model = None
        # TF-IDF на рівні символів (n-грами 3-5 символів) виловлює корені слів, ігноруючи опечатки
        self.tfidf = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), max_features=500)

    def train(self, texts: list, sentences: list):
        """
        Тренує модель Word2Vec та символьний TF-IDF.
        texts: оригінальні тексти (для TF-IDF)
        sentences: лематизовані списки слів (для Word2Vec)
        """
        print("Тренування моделі Word2Vec...")
        self.model = Word2Vec(sentences=sentences, vector_size=self.vector_size, 
                              window=self.window, min_count=self.min_count, workers=4)
        
        print("Тренування символьного TF-IDF (захист від опечаток та суржику)...")
        self.tfidf.fit(texts)
        print("Тренування векторизатора завершено.")

    def save_model(self):
        """Зберігає натреновані моделі на диск."""
        if self.model:
            self.model.save(self.model_path)
            joblib.dump(self.tfidf, self.tfidf_path)
            print(f"Моделі збережено у {self.model_path} та {self.tfidf_path}")
        else:
            raise ValueError("Модель ще не натренована!")

    def load_model(self):
        """Завантажує моделі з диску."""
        if os.path.exists(self.model_path) and os.path.exists(self.tfidf_path):
            self.model = Word2Vec.load(self.model_path)
            self.tfidf = joblib.load(self.tfidf_path)
            print("Моделі векторизації (Word2Vec + Char TF-IDF) завантажено.")
        else:
            raise FileNotFoundError(f"Файли моделей ({self.model_path}, {self.tfidf_path}) не знайдено.")

    def get_features(self, text: str, lemmas: list) -> np.ndarray:
        """
        Перетворює список лем у вектор Word2Vec та додає символьний TF-IDF і статистичні фічі тексту.
        """
        if not self.model:
            raise ValueError("Модель не ініціалізована. Натренуйте або завантажте модель.")
            
        # 1. Word2Vec (семантика)
        vectors = []
        for lemma in lemmas:
            if lemma in self.model.wv:
                vectors.append(self.model.wv[lemma])
                
        w2v_vector = np.mean(vectors, axis=0) if vectors else np.zeros(self.vector_size)
        
        # 2. TF-IDF символів (стійкість до опечаток)
        tfidf_vector = self.tfidf.transform([text]).toarray()[0]
        
        # 3. Додаткові фічі (сарказм та емоції)
        exclamation_count = text.count("!")
        question_count = text.count("?")
        
        # Сарказм часто береться в лапки або дужки
        quotes_count = text.count('"') + text.count("'") + text.count("«") + text.count("»")
        smileys_count = text.count(")") + text.count("(") # дужки-смайли
        
        upper_chars = sum(1 for c in text if c.isupper())
        total_chars = len(text) if len(text) > 0 else 1
        upper_ratio = upper_chars / total_chars
        word_count = len(text.split())
        
        extra_features = np.array([
            exclamation_count / 5.0,
            question_count / 3.0,
            quotes_count / 2.0,
            smileys_count / 5.0,
            upper_ratio * 5.0,
            word_count / 50.0
        ])
        
        # Об'єднуємо все разом
        return np.concatenate([w2v_vector, tfidf_vector, extra_features])

if __name__ == "__main__":
    # Демонстрація роботи
    sample_texts = ["Це чудовий продукт!", "мені не сподобалось"]
    sample_sentences = [["це", "чудовий", "продукт"], ["мені", "не", "сподобатись"]]
    vectorizer = ReviewVectorizer()
    vectorizer.train(sample_texts, sample_sentences)
    vec = vectorizer.get_features("Це хараший продукт!", ["це", "хараший", "продукт"])
    print("Розмір скомбінованого вектора:", vec.shape)
