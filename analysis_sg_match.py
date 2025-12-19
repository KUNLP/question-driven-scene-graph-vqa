import json

import tqdm

def find_matching_triples(question, scene_graph):
    def format_attributes(attributes):
        if not attributes:
            return ""
        return " ".join(attributes)

    if not scene_graph or "objects" not in scene_graph:
        return ""
        
    obj_dict = scene_graph["objects"]
    question_words = set(word.lower() for word in question.split())
    matched_triples = []

    for obj_id, obj in obj_dict.items():
        obj_name = obj["name"]
        obj_attrs = format_attributes(obj.get("attributes", []))
        obj_rels = obj.get("relations", [])
        
        for rel in obj_rels:
            subj_id = rel["object"]
            subj = obj_dict.get(subj_id)
            subj_name = subj["name"]
            
            # 트리플의 각 요소가 질문에 포함되어 있는지 확인
            triple_words = [obj_name.lower(), rel['name'].lower(), subj_name.lower()]
            matched_words = [word for word in triple_words if word in question_words]
            
            if matched_words:
                matched_triples.append({
                    'triple': f"[ {obj_name}, {rel['name']}, {subj_name} ]",
                    'matched_words': matched_words
                })
    
    return matched_triples

with open('data/questions1.2/val_balanced_sampled_questions.json', 'r') as f:
    data = json.load(f)

with open('data/sceneGraphs/val_sceneGraphs.json', 'r') as f:
    scene_graphs = json.load(f)
    
total_questions = len(data)
matched_questions = 0

for qid, objs in tqdm.tqdm(data.items()):
    question = objs['question']
    scene_graph = scene_graphs[objs['imageId']]
    
    matched_triples = find_matching_triples(question, scene_graph)
    
    if matched_triples:
        matched_questions += 1
    
    # print(f"\n질문: {question}")
    # print("매칭된 트리플:")
    # for triple in matched_triples:
    #     print(f"트리플: {triple['triple']}")
    #     print(f"매칭된 단어: {triple['matched_words']}")
    #     print("-" * 30)

print(f"\n매칭된 트리플이 있는 질문의 비율: {matched_questions / total_questions * 100:.2f}%")
    