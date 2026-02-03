# 02_process_train_test_split.py
# Chia train/val/test stratified từ filtered_pubmedake_quality.csv
# Tự động tạo folder 'data' nếu chưa có

from sklearn.model_selection import train_test_split
import pandas as pd 
import os

# Đường dẫn input
input_file = r'D:\Github\llm-as-keywords-extractor\data_processing\PubMedAKE_quality\filtered_pubmedake_quality.csv'

# Folder output (tương đối từ nơi chạy script)
output_dir = 'data'

# Tự động tạo folder nếu chưa tồn tại
os.makedirs(output_dir, exist_ok=True)

# Load dataset
df = pd.read_csv(input_file)

# Stratified split theo sub_domains (multi-label → lấy first domain làm proxy)
df['primary_domain'] = df['sub_domains'].apply(lambda x: x.split(',')[0] if x else 'other')

# Chia 70% train, 30% temp
train, temp = train_test_split(
    df, 
    test_size=0.3, 
    stratify=df['primary_domain'], 
    random_state=42
)

# Chia temp thành 15% val + 15% test
val, test = train_test_split(
    temp, 
    test_size=0.5, 
    stratify=temp['primary_domain'], 
    random_state=42
)

# Lưu file (vào folder 'data')
train.to_csv(os.path.join(output_dir, 'train.csv'), index=False)
val.to_csv(os.path.join(output_dir, 'validation.csv'), index=False)
test.to_csv(os.path.join(output_dir, 'test.csv'), index=False)

print(f"Train: {len(train)} articles")
print(f"Validation: {len(val)} articles")
print(f"Test: {len(test)} articles")
print(f"Đã lưu vào folder: {os.path.abspath(output_dir)}")