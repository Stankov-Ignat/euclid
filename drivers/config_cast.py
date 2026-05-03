# If you need GPU-CUDA acceleration | -1: CPU, 0: CUDA0, 1: CUDA1
cuda = -1

# some essential definitions
dim = 2 
numNodesPerElement = 3
voigtMap = [[0,1],[2,3]]

#=====================================================================
# MODEL:
#=====================================================================
# str_model = 'NeoHookeanJ2'
#str_model = 'NeoHookeanJ4'
str_model = 'Isihara'
# str_model = 'HainesWilson'
# str_model = 'GentThomas'

#=====================================================================
# MESH:
#=====================================================================
str_mesh = 'plate_hole_60k'

#=====================================================================
# NOISE LEVEL:
#=====================================================================
noiseLevelData = '0'

if noiseLevelData == '0':
    str_noise = str_mesh # no noise
elif noiseLevelData == '1e-4' and str_mesh == 'plate_hole_60k':
    str_noise = 'denoised_60k_to_60k_noise=0.0001'
elif noiseLevelData == '1e-3' and str_mesh == 'plate_hole_60k':
    str_noise = 'denoised_60k_to_60k_noise=0.001'

# additional noise
# noiseLevel = 0
noiseLevel = 0.0001
# noiseLevel = 0.001

#=====================================================================
# DATA PATH:
#=====================================================================
femDataPath = '../FEM_data/' + str_noise + '/' + str_mesh + '_' + str_model

#=====================================================================
# LOAD STEPS:
#=====================================================================
if (str_model[-1] == '2') or (str_model[-1] == '4'):
    loadsteps = [10,20,30,40]
else:
    loadsteps = [10,20,30,40,50,60,70,80]

#=====================================================================
# (HYPER-)PARAMETERS - OPTIMIZED FOR MEMORY:
#=====================================================================
# hyperparameters for cost function
balance = 100

# Lp-regularization
penaltyLp = 1e-4 # initial lp-norm penalty parameter
penaltyLp_init = penaltyLp
p = 1.0/4.0 # type of lp-norm penalty

# REDUCED for memory optimization
numIncrements = 10 # was 5 - keep as is
factorIncrements = 5 # was 5 - keep as is

# fixed-point iteration solver
numGuesses = 200 # reduced from 5-10 for memory
numIterations = 200 # reduced from 400 for speed
lowestCost = -1
lowestCostGuessID = -1
threshold_iter = 1e-6 # absolute threshold parameter during fixed-point iteration

# final threshold
threshold = 1e-2 # absolute threshold parameter

# results
saveResultsName = str_model + '_cast'

#=====================================================================
# MEMORY OPTIMIZATION FLAGS:
#=====================================================================
# Set to True to enable additional memory saving features
MEMORY_SAFE_MODE = True

# Clear PyTorch cache after each loadstep
CLEAR_CACHE_EACH_STEP = True

# Print memory usage (requires psutil)
PRINT_MEMORY_USAGE = True

# Save intermediate results (in case of crash)
SAVE_INTERMEDIATE = True
INTERMEDIATE_SAVE_PATH = './intermediate_results/'