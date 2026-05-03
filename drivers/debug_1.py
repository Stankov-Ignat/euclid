import sys
sys.path.insert(0, "../")
from core import *
import config as c
import numpy as np
import os

initCUDA(c.cuda)

datasets = []
counter_load = -1

for loadstep in c.loadsteps:
    counter_load += 1
    data = loadFemData(c.femDataPath+'/'+str(loadstep), AD=True,
                       noiseLevel=c.noiseLevel, noiseType='displacement')
    datasets.append(data)
    data.convertToNumpy()

    numFeatures = getNumberOfFeatures()
    if counter_load == 0:
        LHS = np.zeros([numFeatures, numFeatures])
        RHS = np.zeros([numFeatures])
    LHS, RHS = extendLHSRHS(data, c, LHS, RHS)
    print(f'Step {loadstep}: LHS cond={np.linalg.cond(LHS):.2e}')

# Сохраняем
save_dir = r"C:\Users\751\progs\diplom\debug_matrices"
os.makedirs(save_dir, exist_ok=True)
np.save(os.path.join(save_dir, 'A_eqb_original_noiseless.npy'), LHS)
np.save(os.path.join(save_dir, 'B_eqb_original_noiseless.npy'), RHS)

print(f"\nrank={np.linalg.matrix_rank(LHS)}, cond={np.linalg.cond(LHS):.2e}")
print(f"Diag[:5]: {np.diag(LHS)[:5]}")
print(f"B_eqb[:5]: {RHS[:5]}")
print(f"Saved to {save_dir}")