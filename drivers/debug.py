import sys
sys.path.insert(0, "../")
from core import *
import config as c
import numpy as np

initCUDA(c.cuda)

data = loadFemData(c.femDataPath + '/10', AD=True,
                   noiseLevel=c.noiseLevel, noiseType='displacement')
data.convertToNumpy()

e = 0
print("=" * 80)
print("СРАВНЕНИЕ ПОРЯДКА УЗЛОВ И F ДЛЯ ПЕРВОГО ЭЛЕМЕНТА")
print("=" * 80)

# ===== ИЗ ОРИГИНАЛА =====
print("\n--- ОРИГИНАЛ ---")
conn_orig = [data.connectivity[a][e] for a in range(3)]
print(f"connectivity: {conn_orig}")

coords_orig = data.x_nodes[conn_orig]
print(f"Координаты:\n{coords_orig}")

u_orig = data.u_nodes[conn_orig]
print(f"Перемещения:\n{u_orig}")

gradNa_orig = np.array([data.gradNa[a][e] for a in range(3)])
print(f"gradNa:\n{gradNa_orig}")

# Вычисляем F как в оригинале
F_orig = np.zeros(4)
voigtMap = [[0,1],[2,3]]
for a in range(3):
    for i in range(2):
        for j in range(2):
            F_orig[voigtMap[i][j]] += u_orig[a,i] * gradNa_orig[a,j]
F_orig[0] += 1.0
F_orig[3] += 1.0
print(f"F (вычислено): {F_orig}")
print(f"F (из data):    {data.F[e]}")

# ===== ИЗ CSV (как в твоём коде) =====
import pandas as pd
import os

step_path = c.femDataPath + '/10'
nodes_csv = pd.read_csv(os.path.join(step_path, 'output_nodes.csv'))
elements_csv = pd.read_csv(os.path.join(step_path, 'output_elements.csv'))
integrator_csv = pd.read_csv(os.path.join(step_path, 'output_integrator.csv'))

print("\n--- ТВОЙ КОД (из CSV) ---")
conn_mine = elements_csv[['node1', 'node2', 'node3']].values.astype(int)[e]
print(f"connectivity: {conn_mine}")

coords_mine = nodes_csv[['x', 'y']].values[conn_mine]
print(f"Координаты:\n{coords_mine}")

u_mine = nodes_csv[['ux', 'uy']].values[conn_mine]
print(f"Перемещения:\n{u_mine}")

gradNa_mine = np.array([
    integrator_csv[['gradNa_node1_x', 'gradNa_node1_y']].values[e],
    integrator_csv[['gradNa_node2_x', 'gradNa_node2_y']].values[e],
    integrator_csv[['gradNa_node3_x', 'gradNa_node3_y']].values[e]
])
print(f"gradNa:\n{gradNa_mine}")

# Вычисляем F как в твоём коде
F_mine = np.zeros(4)
for a in range(3):
    for i in range(2):
        for j in range(2):
            F_mine[voigtMap[i][j]] += u_mine[a,i] * gradNa_mine[a,j]
F_mine[0] += 1.0
F_mine[3] += 1.0
print(f"F (вычислено из CSV): {F_mine}")

# ===== СРАВНЕНИЕ =====
print("\n--- СРАВНЕНИЕ ---")
print(f"connectivity совпадает: {list(conn_orig) == list(conn_mine)}")
print(f"u совпадает: {np.allclose(u_orig, u_mine)}")
print(f"gradNa совпадает: {np.allclose(gradNa_orig, gradNa_mine)}")
print(f"F orig: {F_orig}")
print(f"F mine: {F_mine}")
print(f"F совпадает: {np.allclose(F_orig, F_mine)}")
print(f"F из data совпадает с вычисленным: {np.allclose(F_orig, data.F[e])}")

# ===== ПРОВЕРКА ПО ДРУГОМУ =====
print("\n--- ПРОВЕРКА ПОЭЛЕМЕНТНО ---")
print(f"u_orig[0] * gradNa_orig[0] = {u_orig[0] * gradNa_orig[0]}")
print(f"u_orig[1] * gradNa_orig[1] = {u_orig[1] * gradNa_orig[1]}")
print(f"u_orig[2] * gradNa_orig[2] = {u_orig[2] * gradNa_orig[2]}")
print(f"Сумма = {u_orig[0]*gradNa_orig[0] + u_orig[1]*gradNa_orig[1] + u_orig[2]*gradNa_orig[2]}")
print(f"du/dX = {F_orig[0]-1, F_orig[1], F_orig[2], F_orig[3]-1}")