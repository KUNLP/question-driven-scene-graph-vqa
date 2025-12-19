import networkx as nx
import json
from networkx.readwrite import json_graph
import matplotlib.pyplot as plt
from collections import defaultdict

from sentence_transformers import SentenceTransformer, util
model = SentenceTransformer('all-MiniLM-L6-v2')

import spacy
nlp = spacy.load("en_core_web_sm")

def extract_keywords_from_question(question):
    doc = nlp(question.lower())
    keywords = [token.lemma_ for token in doc if token.pos_ in ["NOUN", "PROPN"]]
    # print(f"Extracted keywords: {keywords}")
    return keywords

def graph_to_text(G, max_sentences=None, question=None):
    """
    Convert a networkx scene graph to natural language description.
    
    Args:
        G (networkx.Graph or DiGraph): The scene graph.
        max_sentences (int, optional): Max number of sentences to return.
        question (str, optional): Question text to filter relevant nodes.

    Returns:
        str: A combined text of scene graph in natural language.
    """

    def format_node(node):
        return node.split('_', 1)[1].replace('_', ' ') if '_' in node else node

    def relation_to_sentence(subj, obj, rel):
        subj_name = format_node(subj)
        obj_name = format_node(obj)

        return f"A {subj_name} is {rel} the {obj_name}."

    # 질문이 주어진 경우 관련 노드만 필터링
    relevant_nodes = set()
    if question:
        question = question.lower()
        for node in G.nodes():
            node_name = format_node(node).lower()
            if node_name in question:
                relevant_nodes.add(node)

    sentences = []
    for u, v, data in G.edges(data=True):
        # 질문이 주어진 경우 관련 노드만 처리
        if question and (u not in relevant_nodes and v not in relevant_nodes):
            continue
            
        rel = data.get('label', 'related to')
        sentence = relation_to_sentence(u, v, rel)
        sentences.append(sentence)

    if max_sentences is not None:
        sentences = sentences[:max_sentences]

    return sentences

def scene_graph_to_summary(graph: nx.Graph, question=None) -> str:
    # 질문이 주어진 경우 관련 노드만 필터링
    relevant_nodes = set()
    if question:
        question = question.lower()
        for node in graph.nodes():
            node_name = node.split('_', 1)[1].replace('_', ' ').lower() if '_' in node else node.lower()
            if node_name in question:
                relevant_nodes.add(node)

    # 관련 노드만 선택
    if question:
        objects = sorted([node for node in graph.nodes() if node in relevant_nodes])
    else:
        objects = sorted(set(graph.nodes))
        
    relations = []

    # extract relation edges
    for u, v, data in graph.edges(data=True):
        # 질문이 주어진 경우 관련 노드만 처리
        if question and (u not in relevant_nodes and v not in relevant_nodes):
            continue
            
        rel = data.get("label")
        if rel:
            relations.append(f"{u} - {rel} - {v}")

    # 관련된 노드나 관계가 없는 경우 빈 문자열 반환
    if not objects and not relations:
        return ""

    # format as structured summary
    summary = "Scene Summary:\n"
    if objects:
        summary += "- Objects: " + ", ".join(objects) + "\n"
    if relations:
        summary += "- Relations:\n"
        for rel in relations:
            summary += f"  - {rel}\n"

    return summary

def json_to_graph(json_data, disambiguate_names=False):
    G = nx.DiGraph()
    name_to_id = {}
    name_counter = {}

    for obj_id, obj_data in json_data['objects'].items():
        original_name = obj_data['name']
        name = original_name

        if disambiguate_names:
            if original_name in name_counter:
                name_counter[original_name] += 1
                name = f"{original_name} ({name_counter[original_name]})"
            else:
                name_counter[original_name] = 1

        node_data = obj_data.copy()
        node_data['name'] = name

        G.add_node(obj_id, **node_data)
        name_to_id[obj_id] = name

    for obj_id, obj_data in json_data['objects'].items():
        for rel in obj_data.get('relations', []):
            G.add_edge(obj_id, rel['object'], name=rel['name'])

    return G, name_to_id


def graph_to_json(G, name_to_id):
    objects = {}
    for node_id, data in G.nodes(data=True):
        obj = data.copy()
        obj['relations'] = []
        objects[node_id] = obj

    for u, v, data in G.edges(data=True):
        objects[u]['relations'].append({
            'object': v,
            'name': data['name']
        })

    return {
        'objects': objects
    }

def extract_relevant_subgraph(question, json_data, max_hop=1, disambiguate_names=False):
    G, name_to_id = json_to_graph(json_data, disambiguate_names=disambiguate_names)
    
    keywords = extract_keywords_from_question(question)
    if not keywords:
        return {'objects': {}}

    keyword_embs = model.encode(keywords, convert_to_tensor=True)

    obj_nodes = []
    for node_id, data in G.nodes(data=True):
        obj_name = data.get("name", "")
        obj_emb = model.encode(obj_name.split(" (")[0], convert_to_tensor=True)
        
        try:
            max_sim = max(util.cos_sim(obj_emb, k_emb).item() for k_emb in keyword_embs)
        except ValueError:
            continue

        if max_sim > 0.6:
            obj_nodes.append(node_id)
        #     print(f"Keyword: {keywords}, Object: {obj_name}, Similarity: {max_sim:.2f} selected")
        # else:
        #     print(f"Keyword: {keywords}, Object: {obj_name}, Similarity: {max_sim:.2f}")

    # max_hop 이내 노드 확장
    sub_nodes = set(obj_nodes)
    for obj_id in obj_nodes:
        lengths = nx.single_source_shortest_path_length(G.to_undirected(), obj_id, cutoff=max_hop)
        sub_nodes.update(lengths.keys())

    subgraph = G.subgraph(sub_nodes).copy()
    return graph_to_json(subgraph, name_to_id)