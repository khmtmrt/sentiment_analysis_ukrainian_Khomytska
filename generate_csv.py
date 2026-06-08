import pandas as pd
from datasets import load_dataset

def generate_csv():
    print("Завантаження датасету KSE-RESEARCH-Group/UAReviews...")
    dataset = load_dataset("KSE-RESEARCH-Group/UAReviews", split="train")
    df = dataset.to_pandas()
    
    # Вибираємо випадкові 1200 записів для масивного тестування
    print("Формування вибірки...")
    df_sample = df.sample(n=1200, random_state=42)
    
    # Залишаємо лише колонку з текстом і перейменовуємо її для зручності
    df_export = df_sample[['content']].rename(columns={'content': 'text'})
    
    # Видаляємо пусті значення, якщо такі є
    df_export = df_export.dropna()
    
    output_file = "reviews_1000_plus.csv"
    # Зберігаємо у CSV з правильним кодуванням для Excel/Pandas
    df_export.to_csv(output_file, index=False, encoding="utf-8-sig")
    print(f"Успішно згенеровано файл {output_file} з {len(df_export)} відгуками.")

if __name__ == "__main__":
    generate_csv()
