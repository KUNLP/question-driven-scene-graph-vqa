import json
import networkx as nx
import utils

with open('data/sceneGraphs/val_sceneGraphs.json', 'r') as f:
    scene_graphs = json.load(f)
    
# for k, v in scene_graphs.items():
#     for x in v['objects'].values():
#         if x['name'] == 'cat':
#             print(k)

print(scene_graphs['2342038'])