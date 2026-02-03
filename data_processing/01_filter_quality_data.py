# filter_quality_data.py
# Author: Grok (hỗ trợ Christian)
# Mục tiêu: Lọc dataset PubMedAKE chất lượng cao, chia sub-domain multi-label, target 5k–10k articles cho A* benchmark

import pandas as pd
import json
import os

# ================================================
# CONFIG - Bạn chỉnh ở đây
# ================================================
file_path = r'D:\Github\llm-as-keywords-extractor\PubMedAKE\small_train.json'  # Thay bằng đường dẫn file thật
output_dir = r'D:\Github\llm-as-keywords-extractor\PubMedAKE_quality'  # Folder lưu output

# Target scale cuối cùng
target_total = 5000  # Có thể tăng lên 8000–10000 nếu muốn

# Minimum requirements (chặt để chất lượng cao)
MIN_KEYWORDS_TOTAL = 5
MIN_ABSTRACT_LEN = 200
NOISY_THRESHOLD = 0.4  # Nếu >40% keywords là stop words → loại

# Stop words chung chung (mở rộng nếu cần)
stop_words = ['study', 'research', 'analysis', 'method', 'results', 'data', 'model', 'approach', 'system', 'effect']

# Sub-domains và terms đặc trưng (mở rộng để match tốt hơn)
subdomain_terms = {
    'genomics': [
        'genomics', 'genome', 'genetic variation', 'crispr', 'dna sequencing', 'gene expression',
        'variant', 'mutation', 'gwas', 'epigenetics', 'transcriptomics', 'rna-seq', 'whole genome'
    ],
    'clinical_trials': [
        'clinical trial', 'randomized controlled trial', 'rct', 'phase iii', 'phase ii', 'placebo',
        'efficacy', 'safety', 'patient outcome', 'blinded trial', 'interventional study', 'trial protocol'
    ],
    'drug_discovery': [
        'drug discovery', 'drug design', 'high-throughput screening', 'molecular docking', 'pharmacokinetics',
        'therapeutic target', 'small molecule', 'hit identification', 'lead optimization', 'adme',
        'drug repurposing', 'compound screening'
    ],
    'epidemiology': [
        'epidemiology', 'incidence', 'prevalence', 'outbreak', 'cohort study', 'case-control',
        'public health', 'pandemic', 'surveillance', 'risk factor', 'disease burden', 'transmission'
    ]
}

# ================================================
# Bước 1: Load file JSON (dict với PMC_ID làm key)
# ================================================
print("Đang load file:", file_path)
with open(file_path, 'r', encoding='utf-8') as f:
    data = json.load(f)

records = []
for pmc_id, info in data.items():
    record = info.copy()
    record['PMC_ID'] = pmc_id
    records.append(record)

df = pd.DataFrame(records)
print(f"Load thành công: {df.shape[0]} articles")
print("Columns:", df.columns.tolist())

# ================================================
# Bước 2: Pre-filter chất lượng cao
# ================================================
def is_noisy_keywords(kw_list):
    if not isinstance(kw_list, list) or len(kw_list) == 0:
        return True
    noisy_count = sum(1 for kw in kw_list if isinstance(kw, str) and kw.lower() in stop_words)
    return noisy_count / len(kw_list) > NOISY_THRESHOLD

df_filtered = df[
    # Đủ keywords
    (df['keywords_in'].apply(lambda x: len(x) if isinstance(x, list) else 0) +
     df['keywords_not_in'].apply(lambda x: len(x) if isinstance(x, list) else 0) >= MIN_KEYWORDS_TOTAL) &
    
    # Abstract dài đủ
    (df['abstract'].astype(str).str.len() >= MIN_ABSTRACT_LEN) &
    
    # Không quá noisy
    (~df.apply(lambda row: is_noisy_keywords(row['keywords_in'] + row['keywords_not_in']), axis=1))
]

print(f"Sau pre-filter: {len(df_filtered)} articles ({len(df_filtered)/df.shape[0]*100:.1f}% giữ lại)")

# ================================================
# Bước 3: Chia sub-domains (multi-label)
# ================================================
def assign_subdomains(kw_list):
    if not isinstance(kw_list, list):
        return []
    kw_text = ' '.join([str(kw).lower() for kw in kw_list])
    matched = []
    for subdomain, terms in subdomain_terms.items():
        if any(term in kw_text for term in terms):
            matched.append(subdomain)
    return matched if matched else ['other']

df_filtered['sub_domains'] = df_filtered.apply(
    lambda row: assign_subdomains(row['keywords_in'] + row['keywords_not_in']), axis=1
)

# Loại 'other' (không thuộc field nào)
df_filtered = df_filtered[df_filtered['sub_domains'].apply(lambda x: 'other' not in x)]

print("Phân bố sub-domains (multi-label):")
print(df_filtered['sub_domains'].explode().value_counts())

# ================================================
# Bước 4: Sample cân bằng (ưu tiên quality)
# ================================================
# Vì multi-label, ta sample từ tổng filtered thay vì group by
# Để cân bằng, ta lấy tỷ lệ gần đều (nếu sub-domain nào nhiều quá thì cap max)
max_per_domain = target_total // len(subdomain_terms)  # Khoảng 1250 mỗi domain nếu 4 domain

sampled_dfs = []
for subdomain in subdomain_terms.keys():
    df_sub = df_filtered[df_filtered['sub_domains'].apply(lambda x: subdomain in x)]
    if len(df_sub) > max_per_domain:
        df_sub = df_sub.sample(n=max_per_domain, random_state=42)
    sampled_dfs.append(df_sub)

df_sample = pd.concat(sampled_dfs).sample(frac=1, random_state=42).reset_index(drop=True)

# Nếu tổng < target, sample thêm từ filtered (không bias)
if len(df_sample) < target_total:
    remaining = target_total - len(df_sample)
    extra = df_filtered[~df_filtered['PMC_ID'].isin(df_sample['PMC_ID'])].sample(n=remaining, random_state=42)
    df_sample = pd.concat([df_sample, extra]).sample(frac=1, random_state=42).reset_index(drop=True)

print(f"Dataset cuối cùng: {len(df_sample)} articles")

# ================================================
# Bước 5: Lưu output
# ================================================
os.makedirs(output_dir, exist_ok=True)

# Tổng dataset
df_sample.to_csv(os.path.join(output_dir, 'filtered_pubmedake_quality.csv'), index=False)

# Theo từng sub-domain (multi-label → bài có thể lặp ở nhiều file)
for subdomain in subdomain_terms.keys():
    df_sub = df_sample[df_sample['sub_domains'].apply(lambda x: subdomain in x)]
    if not df_sub.empty:
        df_sub.to_csv(os.path.join(output_dir, f'subdomain_{subdomain}.csv'), index=False)
        print(f"{subdomain}: {len(df_sub)} articles")

print("Hoàn tất! Output đã lưu vào folder:", output_dir)
print("Phân bố sub-domains trong dataset cuối:")
print(df_sample['sub_domains'].explode().value_counts())

# output
# (llm-as-keywords_extractor) PS D:\Github\llm-as-keywords-extractor> python .\01_filter_quality_data.py
# Đang load file: D:\Github\llm-as-keywords-extractor\PubMedAKE\small_train.json
# Load thành công: 82011 articles
# Columns: ['keywords_in', 'keywords_not_in', 'title', 'abstract', 'PMC_ID']
# Sau pre-filter: 82005 articles (100.0% giữ lại)
# D:\Github\llm-as-keywords-extractor\01_filter_quality_data.py:100: SettingWithCopyWarning: 
# A value is trying to be set on a copy of a slice from a DataFrame.
# Try using .loc[row_indexer,col_indexer] = value instead

# See the caveats in the documentation: https://pandas.pydata.org/pandas-docs/stable/user_guide/indexing.html#returning-a-view-versus-a-copy
#   df_filtered['sub_domains'] = df_filtered.apply(
# Phân bố sub-domains (multi-label):
# sub_domains
# epidemiology       5197
# clinical_trials    2472
# genomics           2411
# drug_discovery      702
# Name: count, dtype: int64
# Dataset cuối cùng: 5000 articles
# genomics: 1414 articles
# clinical_trials: 1467 articles
# drug_discovery: 740 articles
# epidemiology: 1741 articles
# Hoàn tất! Output đã lưu vào folder: D:\Github\llm-as-keywords-extractor\PubMedAKE_quality
# Phân bố sub-domains trong dataset cuối:
# sub_domains
# epidemiology       1741
# clinical_trials    1467
# genomics           1414
# drug_discovery      740
# Name: count, dtype: int64