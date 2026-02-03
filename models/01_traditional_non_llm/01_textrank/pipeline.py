# pipeline.py - PositionRank (pke) cho subdomain PubMedAKE
# Fix lỗi: bỏ window_size, dùng maximum_word_number

import pke
import pandas as pd
import os

# Config
input_folder = r'D:\Github\llm-as-keywords-extractor\data_processing\PubMedAKE_quality'
output_folder = r'D:\Github\llm-as-keywords-extractor\models\01_traditional_non_llm\01_textrank\outputs'

os.makedirs(output_folder, exist_ok=True)

subdomain_files = [
    'subdomain_clinical_trials.csv',
    'subdomain_drug_discovery.csv',
    'subdomain_epidemiology.csv',
    'subdomain_genomics.csv'
]

TOP_K = 10

def extract_keywords_pke(title, abstract, top_k=TOP_K):
    if not title and not abstract:
        return []
    
    full_text = f"{title}. {abstract}"
    
    extractor = pke.unsupervised.PositionRank()
    
    extractor.load_document(input=full_text,
                            language='en',
                            normalization="stemming")
    
    extractor.candidate_selection(maximum_word_number=5)  # Giới hạn n-gram ≤5 từ
    
    extractor.candidate_weighting()  # PositionRank không cần window_size
    
    keyphrases = extractor.get_n_best(n=top_k)
    return [kp for kp, score in keyphrases]

# Main
for filename in subdomain_files:
    input_path = os.path.join(input_folder, filename)
    if not os.path.exists(input_path):
        print(f"Không tìm thấy file: {filename}")
        continue
    
    print(f"\nĐang xử lý: {filename}")
    df = pd.read_csv(input_path)
    print(f"Số bài báo: {len(df)}")
    
    df['textrank_keywords'] = df.apply(
        lambda row: extract_keywords_pke(row['title'], row['abstract'], top_k=TOP_K),
        axis=1
    )
    
    output_filename = f"textrank_{filename}"
    output_path = os.path.join(output_folder, output_filename)
    df.to_csv(output_path, index=False)
    print(f"Đã lưu: {output_path}")
    
    print("Sample 2 bài đầu:")
    print(df[['PMC_ID', 'title', 'textrank_keywords']].head(2))
    print("-" * 80)

print("\nHoàn tất! Output trong folder:", output_folder)