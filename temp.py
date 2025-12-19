import requests
from PIL import Image
from sentence_transformers import SentenceTransformer, util
import torch

# MiniLM-L6 모델 로드
model = SentenceTransformer('all-MiniLM-L6-v2')

# 이미지 캡션 생성 (이전 코드에서 생성된 캡션을 사용)
caption = "A man is sitting on a bench with a dog"

# 비교할 문장들
sentences = [
    "A man is walking his dog",
    "A man is sitting with his dog",
    "A man is playing with his dog",
    "A man is feeding his dog"
]

# 문장 임베딩 생성
caption_embedding = model.encode(caption, convert_to_tensor=True)
sentence_embeddings = model.encode(sentences, convert_to_tensor=True)

# 코사인 유사도 계산
cosine_scores = util.cos_sim(caption_embedding, sentence_embeddings)

# 결과 출력
print("원본 캡션:", caption)
print("\n가장 유사한 문장:")
for idx, score in enumerate(cosine_scores[0]):
    print(f"{sentences[idx]}: {score:.4f}")
