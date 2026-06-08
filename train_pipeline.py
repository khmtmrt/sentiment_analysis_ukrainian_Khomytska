"""
Скрипт для повного циклу тренування моделей: 
завантаження даних -> лематизація -> векторизація -> тренування класифікатора.
"""
from data_loader import load_and_prepare_data
from nlp_processor import NLPProcessor
from vectorizer import ReviewVectorizer
from classifier import SentimentClassifier
import numpy as np

def main():
    # 1. Завантаження даних
    df = load_and_prepare_data()
    
    # 2. Лематизація текстів
    nlp = NLPProcessor()
    print("Початок лематизації текстів (це може зайняти деякий час)...")
    
    lemmatized_sentences = []
    # Якщо потрібно бачити прогрес і встановлено tqdm, можна імпортувати:
    # from tqdm import tqdm
    # for text in tqdm(df['text']):
    for text in df['text']:
        lemmas = nlp.lemmatize(text)
        lemmatized_sentences.append(lemmas)
        
    df['lemmas'] = lemmatized_sentences
    
    # Фільтруємо пусті списки лем
    df = df[df['lemmas'].map(len) > 0]
    
    if len(df) == 0:
        print("Після очищення не залишилось даних!")
        return

    # 3. Векторизація Word2Vec + TF-IDF
    vectorizer = ReviewVectorizer()
    vectorizer.train(df['text'].tolist(), df['lemmas'].tolist())
    vectorizer.save_model()
    
    # 4. Створення датасету для класифікатора (X, y)
    print("Створення векторів ознак для класифікації...")
    X = np.array([vectorizer.get_features(text, lemmas) for text, lemmas in zip(df['text'], df['lemmas'])])
    y = df['label'].values
    
    # 5. Тренування класифікатора
    classifier = SentimentClassifier(use_svm=False) # Змініть на True для використання SVM
    classifier.train(X, y)
    classifier.save_model()
    
    print("Тренування всього пайплайну успішно завершено! Моделі збережено.")

if __name__ == "__main__":
    main()
