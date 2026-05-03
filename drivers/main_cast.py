#    ________ ___  ___ _______ ___     ___ ______
#   /  _____//  / /  //  ____//  /    /  //  _   \
#  /  _____//  /_/  //  /___ /  /___ /  //  /_|  |
# /_______//_______//______//______//__//_______/
# Efficient Unsupervised Constitutive Law Identification and Discovery
# https://euclid-code.github.io/
# 
#=====================================================================
# MEMORY-OPTIMIZED VERSION FOR 8 LOADSTEPS (GentThomas, etc.)
#=====================================================================

# sys and core
import sys
sys.path.insert(0, "../")
from core import *

# config
import config_cast as c

# memory management
import gc
import torch
import os
import numpy as np

# CUDA
initCUDA(c.cuda)

#=====================================================================
# MEMORY UTILITIES
#=====================================================================
def get_memory_usage():
    """Get current memory usage in GB"""
    try:
        import psutil
        process = psutil.Process(os.getpid())
        return process.memory_info().rss / 1024 / 1024 / 1024  # GB
    except ImportError:
        return -1

def print_memory_usage(label=""):
    """Print current memory usage"""
    if not c.PRINT_MEMORY_USAGE:
        return
    mem = get_memory_usage()
    if mem > 0:
        print(f"  💾 Memory {label}: {mem:.2f} GB")

def clear_memory():
    """Aggressive memory cleanup"""
    torch.cuda.empty_cache()
    gc.collect()
    
    # Force Python garbage collection multiple times
    for _ in range(3):
        gc.collect()

def strip_data_for_physics(data):
    """Create lightweight copy with only essential attributes"""
    data_stripped = type('', (), {})()
    
    # Essential attributes for physics checks
    data_stripped.numElements = data.numElements
    data_stripped.numNodes = data.numNodes
    data_stripped.qpWeights = data.qpWeights
    data_stripped.featureSet = data.featureSet
    data_stripped.dirichlet_nodes = data.dirichlet_nodes
    data_stripped.reactions = data.reactions
    data_stripped.connectivity = data.connectivity
    data_stripped.gradNa = data.gradNa
    data_stripped.dI1dF = data.dI1dF
    data_stripped.dI3dF = data.dI3dF
    
    return data_stripped

def save_checkpoint(step, LHS, RHS, datasets_stripped):
    """Save intermediate results in case of crash"""
    if not c.SAVE_INTERMEDIATE:
        return
    
    os.makedirs(c.INTERMEDIATE_SAVE_PATH, exist_ok=True)
    
    checkpoint = {
        'step': step,
        'LHS': LHS,
        'RHS': RHS,
        'num_datasets': len(datasets_stripped),
        'loadstep': c.loadsteps[step] if step < len(c.loadsteps) else None
    }
    
    save_path = os.path.join(c.INTERMEDIATE_SAVE_PATH, f'checkpoint_step_{step}.npz')
    np.savez(save_path, **checkpoint)
    print(f"  📁 Checkpoint saved: {save_path}")

def load_checkpoint():
    """Load latest checkpoint if exists"""
    if not os.path.exists(c.INTERMEDIATE_SAVE_PATH):
        return None, None, None, -1
    
    checkpoints = sorted([f for f in os.listdir(c.INTERMEDIATE_SAVE_PATH) if f.startswith('checkpoint')])
    if not checkpoints:
        return None, None, None, -1
    
    latest = checkpoints[-1]
    data = np.load(os.path.join(c.INTERMEDIATE_SAVE_PATH, latest), allow_pickle=True)
    
    LHS = data['LHS'].item() if hasattr(data['LHS'], 'item') else data['LHS']
    RHS = data['RHS'].item() if hasattr(data['RHS'], 'item') else data['RHS']
    step = int(data['step'])
    
    print(f"📂 Loaded checkpoint from step {step}")
    return LHS, RHS, [], step

#=====================================================================
# MAIN OPTIMIZED LOOP
#=====================================================================
print("\n" + "="*70)
print("🚀 EUCLID - Memory Optimized CAST Version")
print("="*70)
print(f"Model: {c.str_model}")
print(f"Mesh: {c.str_mesh}")
print(f"Load steps: {c.loadsteps}")
print(f"Memory safe mode: {c.MEMORY_SAFE_MODE}")
print("="*70)

# Check for existing checkpoint
LHS, RHS, datasets_stripped, start_step = load_checkpoint()

if LHS is None:
    # Initialize fresh
    numFeatures = getNumberOfFeatures()
    print(f"Number of features: {numFeatures}")
    LHS = np.zeros([numFeatures, numFeatures])
    RHS = np.zeros([numFeatures])
    datasets_stripped = []
    start_step = -1

print_memory_usage("at start")

#=====================================================================
# PROCESS EACH LOADSTEP
#=====================================================================
total_steps = len(c.loadsteps)
print(f"\n📊 Processing load steps...")
print("-"*70)

for counter_load in range(start_step + 1, total_steps):
    loadstep = c.loadsteps[counter_load]
    
    print(f"\n🔹 [Step {counter_load+1}/{total_steps}] Loadstep {loadstep}")
    print_memory_usage("before")
    
    try:
        #=============================================================
        # DATA LOADING
        #=============================================================
        data_path = c.femDataPath + '/' + str(loadstep)
        print(f"  Loading: {data_path}")
        
        data = loadFemData(
            data_path, 
            AD=True, 
            noiseLevel=c.noiseLevel, 
            noiseType='displacement'
        )
        
        print(f"  ✅ Loaded: {data.numNodes} nodes, {data.numElements} elements")
        print_memory_usage("after loading")
        
        #=============================================================
        # CONVERT AND STRIP
        #=============================================================
        data.convertToNumpy()
        
        if c.MEMORY_SAFE_MODE:
            data_stripped = strip_data_for_physics(data)
            datasets_stripped.append(data_stripped)
            print(f"  📦 Stripped data stored (total: {len(datasets_stripped)})")
        else:
            datasets_stripped.append(data)
        
        #=============================================================
        # UPDATE LHS AND RHS
        #=============================================================
        LHS, RHS = extendLHSRHS(data, c, LHS, RHS)
        print(f"  📐 LHS: {LHS.shape}, RHS: {RHS.shape}")
        print(f"  📐 LHS cond: {np.linalg.cond(LHS):.2e}")
        
        #=============================================================
        # SAVE CHECKPOINT
        #=============================================================
        if c.SAVE_INTERMEDIATE:
            save_checkpoint(counter_load, LHS, RHS, datasets_stripped)
        
        #=============================================================
        # CLEANUP
        #=============================================================
        del data
        if c.CLEAR_CACHE_EACH_STEP:
            clear_memory()
        
        print_memory_usage("after cleanup")
        
    except Exception as e:
        print(f"\n❌ ERROR at step {loadstep}: {e}")
        print("Saving emergency checkpoint...")
        save_checkpoint(counter_load, LHS, RHS, datasets_stripped)
        raise

#=====================================================================
# FINAL OPTIMIZATION
#=====================================================================
print("\n" + "="*70)
print("🎯 STARTING Lp-NORM PENALTY OPTIMIZATION")
print("="*70)
print_memory_usage("before optimization")

print(f"Using {len(datasets_stripped)} datasets for physics check")
print(f"LHS condition number: {np.linalg.cond(LHS):.2e}")
print(f"Parameters: p={c.p}, penalty={c.penaltyLp}, guesses={c.numGuesses}")

try:
    theta = applyPenaltyLpIteration(datasets_stripped, LHS, RHS, c)
except Exception as e:
    print(f"\n❌ Optimization error: {e}")
    # Save what we have
    np.save('LHS_final.npy', LHS)
    np.save('RHS_final.npy', RHS)
    print("Saved LHS and RHS to LHS_final.npy and RHS_final.npy")
    raise

#=====================================================================
# SAVE RESULTS
#=====================================================================
print("\n" + "="*70)
print("💾 SAVING RESULTS")
print("="*70)

saveResultsLp(theta, c, counter_load=counter_load)

#=====================================================================
# DISPLAY RESULTS
#=====================================================================
print("\n" + "="*70)
print("📋 FINAL MATERIAL PARAMETERS")
print("="*70)

# Feature names mapping
def get_feature_name(idx):
    N, M = 7, 7
    if idx < 35:
        counter = 0
        for p in range(1, N+1):
            for q in range(p+1):
                if counter == idx:
                    if p-q == 0:
                        return f"K2^{q}"
                    elif q == 0:
                        return f"K1^{p}"
                    else:
                        return f"K1^{p-q}·K2^{q}"
                counter += 1
    elif idx < 42:
        m = idx - 35 + 1
        return f"(J-1)^{2*m}"
    else:
        return "log((K2+3)/3)"
    return f"Feature_{idx}"

active_count = 0
print("\nActive features (non-zero):")
print("-"*50)
for i, coef in enumerate(theta):
    if abs(coef) > c.threshold:
        name = get_feature_name(i)
        print(f"  θ[{i:2d}] = {coef:12.6f}  →  {name}")
        active_count += 1

print(f"\n✅ Total active features: {active_count}/{len(theta)}")

# Expected GentThomas model: K1 and log term
print("\n🔍 Expected GentThomas model: μ/2·(Ī₁-3) + C·log(Ī₂/3)")
if active_count == 2:
    print("   ✅ Found exactly 2 parameters!")
else:
    print(f"   ⚠️ Found {active_count} parameters (expected 2)")

#=====================================================================
# CLEANUP
#=====================================================================
print("\n" + "="*70)
print("🧹 CLEANING UP")
print("="*70)

del datasets_stripped
clear_memory()
print_memory_usage("final")

print("\n" + "="*70)
print("✅ COMPLETED SUCCESSFULLY!")
print("="*70)

# Optional: remove intermediate checkpoints if successful
if c.SAVE_INTERMEDIATE:
    import shutil
    if os.path.exists(c.INTERMEDIATE_SAVE_PATH):
        shutil.rmtree(c.INTERMEDIATE_SAVE_PATH)
        print("🗑️  Removed intermediate checkpoints")