# %%
import models
import tqdm
import os
import json
from PIL import Image
from networkx.readwrite import json_graph
import torch
import torch.multiprocessing as mp
from huggingface_hub import login
import utils

login(token="")

# SIZE = 100
SIZE = None
# OUTPUT_PATH = "data/predictions/sampled_sg+pali_predictions_subgraph_disambiguate_true.json"
OUTPUT_PATH = "data/predictions/2_hop.json"


def add_caption(question, caption):
    prompt = f"Text: {caption}, Question: {question}\n"
    return prompt

def get_prompt(question, scene_graph):
    def format_attributes(attributes):
        if not attributes:
            return ""
        return " ".join(attributes)

    def get_article(word):
        if word[0].lower() in 'aeiou':
            return "an"
        return "a"
    
    if not scene_graph or "objects" not in scene_graph:
        return ""
        
    obj_dict = scene_graph["objects"]
    sentences = []

    for obj_id, obj in obj_dict.items():
        obj_name = obj["name"]
        obj_attrs = format_attributes(obj.get("attributes", []))
        article = get_article(obj_name) if not obj_attrs else "a"
        if obj_attrs:
            full_obj = f"{article} {obj_attrs} {obj_name}"
        else:
            full_obj = f"{article} {obj_name}"

        for rel in obj.get("relations", []):
            subj_id = rel["object"]
            subj = obj_dict.get(subj_id)
            if not subj:
                continue
            subj_name = subj["name"]
            sentence = f"{full_obj} is {rel['name']} the {subj_name}."
            sentences.append(sentence)

    return f"Scene: {' '.join(sentences)}\nQuestion: {question}"
def get_prompt2(question, scene_graph):
    def format_attributes(attributes):
        if not attributes:
            return []
        return attributes

    def get_article(word):
        return "an" if word[0].lower() in 'aeiou' else "a"
    
    if not scene_graph or "objects" not in scene_graph:
        return ""
        
    obj_dict = scene_graph["objects"]
    attr_sentences = []
    rel_sentences = []

    for obj_id, obj in obj_dict.items():
        obj_name = obj["name"]
        article = get_article(obj_name)
        obj_attrs = format_attributes(obj.get("attributes", []))

        # Attribute 문장 생성
        for attr in obj_attrs:
            attr_sentences.append(f"{article} {obj_name} is {attr}.")

        # Relation 문장 생성
        for rel in obj.get("relations", []):
            subj_id = rel["object"]
            subj = obj_dict.get(subj_id)
            if not subj:
                continue
            subj_name = subj["name"]
            rel_sentences.append(f"{article} {obj_name} is {rel['name']} the {subj_name}.")

    all_sentences = attr_sentences + rel_sentences
    return f"Scene: {' '.join(all_sentences)}\nQuestion: {question}"
def get_prompt_subgraph(question, scene_graph, max_hop=1, disambiguate_names=False):
    def format_attributes(attributes):
        if not attributes:
            return []
        return attributes

    def get_article(word):
        return "an" if word[0].lower() in 'aeiou' else "a"
    
    # print(scene_graph)
    scene_graph = utils.extract_relevant_subgraph(question, scene_graph, max_hop=max_hop, disambiguate_names=disambiguate_names)
    
    if not scene_graph or "objects" not in scene_graph:
        return ""
        
    obj_dict = scene_graph["objects"]
    attr_sentences = []
    rel_sentences = []

    for obj_id, obj in obj_dict.items():
        obj_name = obj["name"]
        article = get_article(obj_name)
        obj_attrs = format_attributes(obj.get("attributes", []))

        # Attribute 문장 생성
        for attr in obj_attrs:
            attr_sentences.append(f"{article} {obj_name} is {attr}.")

        # Relation 문장 생성
        for rel in obj.get("relations", []):
            subj_id = rel["object"]
            subj = obj_dict.get(subj_id)
            if not subj:
                continue
            subj_name = subj["name"]
            rel_sentences.append(f"{article} {obj_name} is {rel['name']} the {subj_name}.")

    all_sentences = attr_sentences + rel_sentences
    return f"Scene: {' '.join(all_sentences)}\nQuestion: {question}"

processor, model = models.load_pali_model()
"""
Answer the question in a maximum of two words based on the text. 
Consider the type of question in your answer. 
For example, if it is a yes/no question, the answer should be yes or no. 
Text: [text], Question: [question]
"""

with open('data/questions1.2/val_balanced_sampled_questions.json', 'r') as f:
    data = json.load(f)

if SIZE:
    data = dict(list(data.items())[:SIZE])

# 캡션 데이터 로드
# with open('data/val_question_driven_captions.json', 'r') as f:
#     captions = json.load(f)

with open('data/sceneGraphs/val_sceneGraphs.json', 'r') as f:
    scene_graphs = json.load(f)
# 캡션을 이미지 ID를 키로 하는 딕셔너리로 변환
# caption_dict = {item['imageId']: item['caption'] for item in captions}


results = []
for key, values in tqdm.tqdm(data.items()):
    question = values['question']
    image_id = values['imageId']
    img = Image.open("data/val_balanced_questions_images/" + image_id + ".jpg").convert('RGB')

    # if image_id == "2326665":
    #     print("question:", question)
    #     print("answer:", values['answer'])
    #     print("image_id:", image_id)
    #     print("graph:", utils.json_to_graph(scene_graphs[image_id], disambiguate_names=True))

    # else:
    #     continue
    
    # 해당 이미지의 캡션 가져오기
    # caption = caption_dict.get(image_id, "")

    # prompt = question

    # prompt = get_prompt(question, scene_graphs[image_id])
    # prompt = get_prompt2(question, scene_graphs[image_id])
    # prompt = add_caption(question, caption)
    
    prompt = get_prompt_subgraph(question, scene_graphs[image_id], max_hop=2, disambiguate_names=False)
    
    prediction = models.generate_pali_answer(img, prompt, processor, model)

    results.append({
        "questionId": key,
        "prediction": prediction
    })

with open(OUTPUT_PATH, 'w') as f:
    json.dump(results, f)
