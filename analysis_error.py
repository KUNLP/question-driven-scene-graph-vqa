# %%
import json
import os
from PIL import Image
import matplotlib.pyplot as plt
from IPython.display import display
import tqdm
import networkx as nx
from collections import defaultdict

def load_data():
    # 질문 데이터 로드
    with open('data/questions1.2/val_balanced_sampled_questions.json', 'r') as f:
        questions_data = json.load(f)
    
    # questions1.2 데이터 로드
    with open('data/questions1.2/val_balanced_sampled_questions.json', 'r') as f:
        questions1_2_data = json.load(f)
    
    # 캡션 데이터 로드
    with open('data/val_question_driven_captions.json', 'r') as f:
        captions_data = json.load(f)
    
    # 예측 결과 로드
    with open('data/predictions/sampled_sg+pali_predictions.json', 'r') as f:
        sg_predictions_data = json.load(f)
    
    # 캡션 기반 예측 결과 로드
    with open('data/predictions/sampled_caption+pali_predictions.json', 'r') as f:
        caption_predictions_data = json.load(f)
    
    # Original 예측 결과 로드
    with open('data/predictions/sampled_original_pali_predictions.json', 'r') as f:
        original_predictions_data = json.load(f)
    
    # Scene Graph 데이터 로드
    with open("data/sceneGraphs/val_sceneGraphs.json", 'r') as f:
        scene_graph = json.load(f)
    
    return questions_data, questions1_2_data, captions_data, sg_predictions_data, caption_predictions_data, original_predictions_data, scene_graph

def get_triple_from_scene_graph(scene_graph): 
    obj_dict = scene_graph["objects"]
    matched_triples = []

    for obj in obj_dict.values():
        obj_name = obj["name"]
        obj_rels = obj.get("relations", [])
        
        for rel in obj_rels:
            subj_id = rel["object"]
            subj = obj_dict.get(subj_id)
            subj_name = subj["name"]
            
            # 트리플의 각 요소가 질문에 포함되어 있는지 확인
            triple_words = [obj_name.lower(), rel['name'].lower(), subj_name.lower()]
            matched_triples.append((obj_name, rel['name'], subj_name))
    
    return matched_triples

def visualize_scene_graph(ax, scene_graph, question=None):
    """
    Scene Graph를 시각화하는 함수
    """
    # NetworkX 그래프 생성
    G = nx.DiGraph()
    
    # 노드와 엣지 추가
    for obj_id, obj in scene_graph["objects"].items():
        obj_name = obj["name"]
        G.add_node(obj_name)
        
        # 관계 추가
        for rel in obj.get("relations", []):
            subj_id = rel["object"]
            subj = scene_graph["objects"].get(subj_id)
            if subj:
                subj_name = subj["name"]
                G.add_edge(obj_name, subj_name, label=rel['name'])
    
    # 그래프 시각화
    pos = nx.spring_layout(G, k=1, iterations=50)
    
    # 노드와 엣지 그리기
    nx.draw_networkx_nodes(G, pos, node_color='lightblue', node_size=2000, ax=ax)
    nx.draw_networkx_edges(G, pos, edge_color='gray', arrows=True, ax=ax)
    nx.draw_networkx_labels(G, pos, font_size=12, ax=ax)
    
    # 엣지 레이블 추가
    edge_labels = nx.get_edge_attributes(G, 'label')
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=10, ax=ax)
    
    # 질문이 있는 경우 제목에 추가
    title = "Scene Graph"
    if question:
        title += f"\nQuestion: {question}"
    ax.set_title(title, pad=20)
    
    ax.axis('off')

def analyze_incorrect_answers(questions_data, captions_data, sg_predictions_data, caption_predictions_data, original_predictions_data, scene_graph):
    incorrect_answers = []
    
    # 캡션과 예측을 이미지 ID로 매핑
    caption_dict = {item['imageId']: item for item in captions_data}
    sg_prediction_dict = {item['questionId']: item['prediction'] for item in sg_predictions_data}
    caption_prediction_dict = {item['questionId']: item['prediction'] for item in caption_predictions_data}
    original_prediction_dict = {item['questionId']: item['prediction'] for item in original_predictions_data}
    # tqdm을 사용하여 진행 상황 표시
    for qid, question_info in tqdm.tqdm(questions_data.items(), desc="Analyzing answers"):
        image_id = question_info['imageId']
        question = question_info['question']
        answer = question_info['answer']
        sg_prediction = sg_prediction_dict.get(qid)
        caption_prediction = caption_prediction_dict.get(qid)
        original_prediction = original_prediction_dict.get(qid)
        
        # 두 모델 중 하나라도 오답인 경우 포함
        # if sg_prediction != answer.lower() and sg_prediction != caption_prediction:

        if sg_prediction != answer.lower():
            caption_info = caption_dict.get(image_id, {})
            
            incorrect_answers.append({
                'questionId': qid,
                'imageId': image_id,
                'question': question,
                'answer': answer,
                'sg_prediction': sg_prediction,
                'caption_prediction': caption_prediction,
                'caption': caption_info.get('caption', ''),
                'scene_graph': scene_graph[image_id],
                'image_path': f"data/val_balanced_questions_images/{image_id}.jpg",
                'triples': get_triple_from_scene_graph(scene_graph[image_id])
            })
    
    return incorrect_answers

def display_error_analysis(error_data):
    # tqdm을 사용하여 진행 상황 표시
    for error in tqdm.tqdm(error_data, desc="Displaying errors"):
        print("\n" + "="*50)
        print(f"Question ID: {error['questionId']}")
        print(f"Image ID: {error['imageId']}")
        print(f"\nQuestion: {error['question']}")
        print(f"Correct Answer: {error['answer']}")
        print(f"SG Model Prediction: {error['sg_prediction']}")
        print(f"Caption Model Prediction: {error['caption_prediction']}")
        print(f"\nImage Caption: {error['caption']}")
        print(f"SG Triples: {error['triples']}")
        # 이미지와 Scene Graph를 나란히 표시
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 10))
        
        # Scene Graph 표시
        if error['scene_graph'] and error['scene_graph'].get("objects"):
            visualize_scene_graph(ax1, error['scene_graph'], error['question'])
        else:
            ax1.text(0.5, 0.5, "No Scene Graph data available", 
                    horizontalalignment='center', verticalalignment='center',
                    transform=ax1.transAxes)
            ax1.axis('off')
        
        # 이미지 표시
        try:
            img = Image.open(error['image_path'])
            ax2.imshow(img)
            ax2.axis('off')
            ax2.set_title("Original Image", pad=20)
        except Exception as e:
            ax2.text(0.5, 0.5, f"Error loading image: {e}", 
                    horizontalalignment='center', verticalalignment='center',
                    transform=ax2.transAxes)
            ax2.axis('off')
        
        plt.tight_layout()
        plt.show()
        
        input("다음으로 넘어가려면 Enter를 누르세요 → ")

def save_error_analysis(error_data, output_file='data/error_analysis.json'):
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(error_data, f, ensure_ascii=False, indent=2)
    print(f"Error analysis saved to {output_file}")

def analyze_prediction_patterns(questions_data, questions1_2_data, sg_predictions_data, caption_predictions_data, original_predictions_data):
    # 예측 결과를 질문 ID로 매핑
    sg_prediction_dict = {item['questionId']: item['prediction'] for item in sg_predictions_data}
    caption_prediction_dict = {item['questionId']: item['prediction'] for item in caption_predictions_data}
    original_prediction_dict = {item['questionId']: item['prediction'] for item in original_predictions_data}
    
    # 각 패턴별 질문 유형 카운트
    pattern_counts = defaultdict(lambda: {
        'structural_types': defaultdict(int),
        'semantic_types': defaultdict(int),
        'total': 0
    })
    
    for qid, question_info in tqdm.tqdm(questions_data.items(), desc="Analyzing patterns"):
        answer = question_info['answer']
        
        # 질문 정보에서 structural_type과 semantic_type 가져오기
        structural_type = question_info.get('types', {}).get('structural', 'unknown')
        semantic_type = question_info.get('types', {}).get('semantic', 'unknown')
        
        # 질문 유형이 unknown인 경우, questions1.2 데이터에서 찾기
        if structural_type == 'unknown' or semantic_type == 'unknown':
            if qid in questions1_2_data:
                question1_2_info = questions1_2_data[qid]
                structural_type = question1_2_info.get('types', {}).get('structural', 'unknown')
                semantic_type = question1_2_info.get('types', {}).get('semantic', 'unknown')
        
        original_pred = original_prediction_dict.get(qid, '').lower()
        caption_pred = caption_prediction_dict.get(qid, '').lower()
        sg_pred = sg_prediction_dict.get(qid, '').lower()
        answer = answer.lower()
        
        # 각 모델의 정답 여부 확인
        original_correct = original_pred == answer
        caption_correct = caption_pred == answer
        sg_correct = sg_pred == answer
        
        # 패턴 결정
        pattern = f"Original {'correct' if original_correct else 'incorrect'} | " \
                 f"Caption {'correct' if caption_correct else 'incorrect'} | " \
                 f"SG {'correct' if sg_correct else 'incorrect'}"
        
        # 해당 패턴의 카운트 증가
        pattern_counts[pattern]['structural_types'][structural_type] += 1
        pattern_counts[pattern]['semantic_types'][semantic_type] += 1
        pattern_counts[pattern]['total'] += 1
    
    return pattern_counts

def print_pattern_analysis(pattern_counts):
    print("\n=== Prediction Pattern Analysis ===")
    for pattern, counts in pattern_counts.items():
        print(f"\nPattern: {pattern}")
        print(f"Total Questions: {counts['total']}")
        
        print("\nStructural Types:")
        for stype, count in counts['structural_types'].items():
            percentage = (count / counts['total']) * 100
            print(f"  {stype}: {count} ({percentage:.1f}%)")
        
        print("\nSemantic Types:")
        for stype, count in counts['semantic_types'].items():
            percentage = (count / counts['total']) * 100
            print(f"  {stype}: {count} ({percentage:.1f}%)")
        
        print("\n" + "-"*50)
# %%
def main():
    # 데이터 로드
    print("Loading data...")
    questions_data, questions1_2_data, captions_data, sg_predictions_data, caption_predictions_data, original_predictions_data, scene_graph = load_data()
    
    # 오답 분석
    print("\nAnalyzing incorrect answers...")
    incorrect_answers = analyze_incorrect_answers(questions_data, captions_data, sg_predictions_data, caption_predictions_data, original_predictions_data, scene_graph)
    print(f"Total incorrect answers: {len(incorrect_answers)}")
    
    # 결과 저장
    print("\nSaving analysis results...")
    # save_error_analysis(incorrect_answers)
    
    # 오답 분석 결과 표시
    print("\nDisplaying error analysis...")
    display_error_analysis(incorrect_answers)

    # 예측 패턴 분석
    print("\nAnalyzing prediction patterns...")
    pattern_counts = analyze_prediction_patterns(questions_data, questions1_2_data, sg_predictions_data, caption_predictions_data, original_predictions_data)
    
    # 결과 출력
    print_pattern_analysis(pattern_counts)
    

if __name__ == "__main__":
    main()
# %%
