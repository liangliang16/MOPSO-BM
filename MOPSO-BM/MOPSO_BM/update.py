import numpy as np
import torch
from . import NDsort


# Update particle velocities
def update_vel(vel, Vmin, Vmax, pos, pbestPos, gbestPos, t):
    w = 0.6
    c1 = 1.0 + np.cos(1/2 * np.pi * (t/80)) * 0.5
    c2 = 1.0 + np.sin(1/2 * np.pi * (t/80)) * 0.5
    NA, D = vel.shape
    r1 = torch.rand(NA, 1).repeat(1, D)
    r2 = torch.rand(NA, 1).repeat(1, D)
    vel_temp = w * vel + c1 * r1 * (pbestPos - pos) + c2 * r2 * (gbestPos - pos)
    Upper = Vmax.repeat(NA, 1)
    Lower = Vmin.repeat(NA, 1)
    vel_temp = torch.max(torch.min(Upper, vel_temp), Lower)
    return vel_temp


# Update particle positions
def update_pos(pos, vel, Xmin, Xmax):
    NA, D = pos.shape
    pos_temp = pos + vel
    Upper = Xmax.repeat(NA, 1)
    Lower = Xmin.repeat(NA, 1)
    pos_temp = torch.max(torch.min(Upper, pos_temp), Lower)
    return pos_temp


# Update personal best positions and fitness values
def update_pbest(pos, fitness, pbestPos, pbestFit):
    pos_np = pos.numpy()
    fitness_np = fitness.numpy()
    pbestPos_np = pbestPos.numpy()
    pbestFit_np = pbestFit.numpy()
    temp = pbestFit_np - fitness_np
    Dominate = np.int64(np.any(temp < 0, axis=1)) - np.int64(np.any(temp > 0, axis=1))
    remained_1 = Dominate == -1
    pbestFit_np[remained_1] = fitness_np[remained_1]
    pbestPos_np[remained_1] = pos_np[remained_1]
    remained_2 = Dominate == 0
    remained_temp_rand = np.random.rand(len(Dominate),) < 0.5
    remained_final = remained_2 & remained_temp_rand
    pbestFit_np[remained_final] = fitness_np[remained_final]
    pbestPos_np[remained_final] = pos_np[remained_final]
    pbestPos = torch.from_numpy(pbestPos_np)
    pbestFit = torch.from_numpy(pbestFit_np)
    return pbestPos, pbestFit


# Update the external archive
def update_archive(pos, fitness, archivePos, archiveFit, thresh, mesh_div):
    pos_np = pos.numpy()
    fitness_np = fitness.numpy()
    archivePos_np = archivePos.numpy()
    archiveFit_np = archiveFit.numpy()
    total_Pos = np.vstack((archivePos_np, pos_np))
    total_Fit = np.vstack((archiveFit_np, fitness_np))
    FrontValue_1_index = NDsort.NDSort(total_Fit, total_Pos.shape[0])[0] == 1
    FrontValue_1_index = np.reshape(FrontValue_1_index,(-1,))
    archivePos_np = total_Pos[FrontValue_1_index]
    archiveFit_np = total_Fit[FrontValue_1_index]

    if archivePos_np.shape[0] > thresh:
        Del_index = Delete(archiveFit_np, archivePos_np.shape[0] - thresh, mesh_div)
        archivePos_np = np.delete(archivePos_np, Del_index, 0)
        archiveFit_np = np.delete(archiveFit_np, Del_index, 0)
    archivePos = torch.from_numpy(archivePos_np)
    archiveFit = torch.from_numpy(archiveFit_np)
    return archivePos, archiveFit


# Delete solutions from the external archive
def Delete(archiveFit, K, mesh_div):
    Nop, num_obj = archiveFit.shape
    fmax = np.max(archiveFit, axis=0)
    fmin = np.min(archiveFit, axis=0)
    d = (fmax - fmin) / mesh_div
    fmin = np.tile(fmin, (Nop, 1))
    d = np.tile(d, (Nop, 1))
    Gloc = np.floor((archiveFit - fmin) / d)
    Gloc[Gloc >= mesh_div] = mesh_div - 1
    Gloc[np.isnan(Gloc)] = 0
    _, _, Site = np.unique(Gloc, return_index=True, return_inverse=True, axis=0)
    CrowdG = np.histogram(Site, np.max(Site)+1)[0]
    CrowdG_ =CrowdG.copy()
    Del_index = np.zeros(Nop,) == 1
    while np.sum(Del_index) < K:
        maxGrid = np.where(CrowdG == max(CrowdG))[0]
        Temp = np.random.randint(0,len(maxGrid))
        Grid = maxGrid[Temp]
        InGrid = np.where(Site==Grid)[0]
        Temp = np.random.randint(0,len(InGrid))
        p = InGrid[Temp]
        Del_index[p] = True
        Site[p] = -100
        CrowdG[Grid] = CrowdG[Grid] -1
    return torch.from_numpy(np.where(Del_index==1)[0])


# Update global best positions and fitness values
def update_gbest(archivePos, archiveFit, mesh_div, NA):
    archiveFit_np = archiveFit.numpy()
    archivePos_np = archivePos.numpy()
    Nop,num_obj = archiveFit_np.shape
    fmax = np.max(archiveFit_np, axis=0)
    fmin = np.min(archiveFit_np, axis=0)
    d = (fmax-fmin)/mesh_div
    fmin = np.tile(fmin, (Nop, 1))
    d = np.tile(d, (Nop, 1))
    Gloc = np.floor((archiveFit_np - fmin) / d)
    Gloc[Gloc>=mesh_div] = mesh_div-1
    Gloc[np.isnan(Gloc)] = 0
    _,_,Site = np.unique(Gloc, return_index=True,return_inverse=True,axis=0)
    CrowdG = np.histogram(Site,np.max(Site)+1)[0]
    TheGrid = RouletteWheelSelection(NA, CrowdG)
    ReP = np.zeros(NA, )
    for i in range(NA):
        InGrid = np.where(Site==TheGrid[i])[0]
        Temp = np.random.randint(0, len(InGrid))
        ReP[i] = InGrid[Temp]
    ReP = np.int64(ReP)
    gbestPos = torch.from_numpy(archivePos_np[ReP])
    gbestFit = torch.from_numpy(archiveFit_np[ReP])
    return gbestPos, gbestFit


# Roulette wheel selection
def RouletteWheelSelection(N,Fitness):
    Fitness = np.reshape(Fitness, (-1,))
    Fitness = Fitness + np.minimum(np.min(Fitness),0)
    Fitness = np.cumsum(1/Fitness)
    Fitness = Fitness/np.max(Fitness)
    index = np.sum(np.int64(~(np.random.rand(N , 1)<Fitness)), axis=1)
    return index







