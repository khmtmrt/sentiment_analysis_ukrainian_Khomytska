"""
Модуль для завантаження та підготовки даних.
"""
from datasets import load_dataset
import pandas as pd

def load_and_prepare_data() -> pd.DataFrame:
    """
    Завантажує датасет KSE-RESEARCH-Group/UAReviews та формує pandas DataFrame.
    """
    print("Завантаження датасету KSE-RESEARCH-Group/UAReviews...")
    dataset = load_dataset("KSE-RESEARCH-Group/UAReviews", split="train")
    
    # Формуємо DataFrame.
    df = dataset.to_pandas()
    
    # В UAReviews міститься колонка 'content' і 'rating' (від 1 до 5)
    # Якщо 'rating' > 3, це позитивний відгук (1), інакше негативний/нейтральний (0)
    if 'content' in df.columns:
        df['text'] = df['content']
    elif 'text' not in df.columns:
        raise ValueError("Датасет не містить колонки 'text' або 'content'")

    if 'rating' in df.columns:
        df['label'] = df['rating'].apply(lambda x: 1 if float(x) > 3 else 0)
    elif 'label' not in df.columns:
        raise ValueError("Датасет не містить колонки 'label' або 'rating'")
        
    # Залишаємо тільки необхідні колонки та видаляємо порожні значення
    df = df[['text', 'label']].dropna()
    print(f"Дані успішно завантажено. Розмір: {len(df)} записів.")
    
    return df

if __name__ == "__main__":
    df = load_and_prepare_data()
    print(df.head())
