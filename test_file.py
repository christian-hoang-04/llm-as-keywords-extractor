file_path = r'D:\Github\llm-as-keywords-extractor\PubMedAKE\small_train.json'  # thay bằng tên file thật

with open(file_path, 'r', encoding='utf-8') as f:
    content = f.read()

print("=== 500 ký tự ĐẦU file ===")
print(content[:500])

print("\n=== 500 ký tự CUỐI file ===")
print(content[-500:])

print("\nKích thước file:", len(content) / (1024 * 1024), "MB")