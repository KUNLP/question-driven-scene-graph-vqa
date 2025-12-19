import json
import os
from transformers import Blip2Processor, Blip2ForConditionalGeneration
from PIL import Image
from keybert import KeyBERT
from concurrent.futures import ThreadPoolExecutor, as_completed
import tqdm
import torch
import glob

# 모델 및 도구 초기화
processor = Blip2Processor.from_pretrained("Salesforce/blip2-opt-2.7b", use_fast=True)
model = Blip2ForConditionalGeneration.from_pretrained("Salesforce/blip2-opt-2.7b", torch_dtype=torch.float16)
# processor = Blip2Processor.from_pretrained("Salesforce/blip2-flan-t5-xl", use_fast=True)
# model = Blip2ForConditionalGeneration.from_pretrained("Salesforce/blip2-flan-t5-xl", torch_dtype=torch.float16)

model.to("cuda" if torch.cuda.is_available() else "cpu")

kw_model = KeyBERT()

USE_KEYWORDS = False  
BATCH_SIZE = 1000
OUTPUT_DIR = "./data/caption_batches" 

# 배치 디렉토리 생성
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 질문 데이터 로드
with open('data/questions1.2/val_balanced_sampled_questions.json', 'r') as f:
    questions_data = json.load(f)

# 이미지 ID와 관련 질문 텍스트 매핑
image_to_question = {
    data['imageId']: {"qid": qid, "question": data["question"]}
    for qid, data in questions_data.items()
}

# 이미지 파일 목록
image_dir = "./data/val_balanced_questions_images"
# 질문 데이터의 이미지 ID를 기준으로 이미지 파일 목록 생성
# image_files = [f"{data['imageId']}.jpg" for data in questions_data.values()][:100]  # 100개로 제한
image_files = [f"{data['imageId']}.jpg" for data in questions_data.values()]

def extract_keywords(text, num_keywords=3):
    keywords = kw_model.extract_keywords(text, keyphrase_ngram_range=(1, 2), stop_words='english', top_n=num_keywords)
    return [kw for kw, _ in keywords]

def process_image(image_file):
    image_id = image_file.replace('.jpg', '')
    image_path = os.path.join(image_dir, image_file)

    try:
        image = Image.open(image_path).convert('RGB')
        info = image_to_question.get(image_id)

        if not info:
            print(f"⚠️ 질문 ID를 찾을 수 없음: {image_id}")
            return None

        question = info["question"]
        question_id = info["qid"]
        
        if USE_KEYWORDS:
            keywords = extract_keywords(question)
            keyword_str = ", ".join(keywords)
            prompt = f"Describe the scene in this image. Consider the keywords: {keyword_str}. Answer:"
            inputs = processor(images=image, text=prompt, return_tensors="pt").to(model.device, torch.float16)
            generated_ids = model.generate(**inputs)
            caption = processor.decode(generated_ids[0], skip_special_tokens=True)
            caption = caption.split("Answer:")[1].strip()
        else:
            keywords = []
            prompt = "Describe the scene in this image. Answer:"
            inputs = processor(images=image, text=prompt, return_tensors="pt").to(model.device, torch.float16)
            generated_ids = model.generate(**inputs)
            caption = processor.decode(generated_ids[0], skip_special_tokens=True)
            caption = caption.split("Answer:")[1].strip()

        
        result = {
            "questionId": question_id,
            "imageId": image_id,
            "question": question,
            "keywords": keywords,
            "caption": caption
        }
        return result
    except Exception as e:
        print(f"❌ 이미지 처리 중 오류 발생: {image_file}, 오류: {str(e)}")
        return None

def process_batch(batch_files, batch_num):
    captions_data = []
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {executor.submit(process_image, image_file): image_file for image_file in batch_files}
        for future in tqdm.tqdm(as_completed(futures), total=len(futures), desc=f"배치 {batch_num} 처리 중"):
            result = future.result()
            if result:
                captions_data.append(result)
    
    # 배치 결과 저장
    output_file = os.path.join(OUTPUT_DIR, f"captions_batch_{batch_num}.json")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(captions_data, f, ensure_ascii=False, indent=2)
    print(f"✅ 배치 {batch_num} 저장 완료: {output_file}")

def merge_batches():
    all_captions = []
    batch_files = sorted(glob.glob(os.path.join(OUTPUT_DIR, "captions_batch_*.json")))
    
    for batch_file in batch_files:
        with open(batch_file, 'r', encoding='utf-8') as f:
            batch_data = json.load(f)
            all_captions.extend(batch_data)
    
    # 최종 결과 저장
    with open('./data/val_question_driven_captions.json', 'w', encoding='utf-8') as f:
        json.dump(all_captions, f, ensure_ascii=False, indent=2)
    print("✅ 모든 배치 병합 완료")

# 배치 단위로 처리
total_batches = (len(image_files) + BATCH_SIZE - 1) // BATCH_SIZE
for batch_num in range(total_batches):
    start_idx = batch_num * BATCH_SIZE
    end_idx = min((batch_num + 1) * BATCH_SIZE, len(image_files))
    batch_files = image_files[start_idx:end_idx]
    process_batch(batch_files, batch_num)

# 모든 배치 병합
merge_batches()
