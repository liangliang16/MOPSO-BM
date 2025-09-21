import numpy as np
import torch
from . import NDsort


# initialize particle positions
def init_position(NA, lse_pos):
    in_dim = lse_pos.size(0)
    num_rule = sum(lse_pos == 1)
    lse_rule_param = lse_pos[num_rule:]
    in_pos = []
    for _ in range(NA-1):
        ind = torch.randint(low=0, high=2, size=(num_rule,))
        param = torch.empty(in_dim-num_rule)
        for i, value in enumerate(lse_rule_param):
            value1 = value - value * 0.1
            value2 = value + value * 0.1
            min_value = torch.min(value1,value2)
            max_value = torch.max(value1,value2)
            param[i] = torch.empty(1).uniform_(min_value, max_value)
        pos = torch.cat([ind,param])
        in_pos.append(pos)
    in_pos.insert(0, lse_pos)
    in_pos = torch.stack(in_pos)
    return in_pos


# initialize particle velocities
def init_velocity(NA, Vmax, Vmin):
    v_dim = len(Vmax)
    in_vel = torch.zeros((NA, v_dim))
    return in_vel


# initialize personal best positions and fitness values
def init_pbest(pos, fitness):
    return pos, fitness


# initialize the external archive
def init_archive(pos,fitness):
    pos_np = pos.numpy()
    fitness_np = fitness.numpy()
    FrontValue_1_index = NDsort.NDSort(fitness_np, pos_np.shape[0])[0] == 1
    FrontValue_1_index = np.reshape(FrontValue_1_index,(-1,))
    curr_archiving_in_np = pos_np[FrontValue_1_index]
    curr_archiving_fit_np = fitness_np[FrontValue_1_index]
    curr_archiving_in = torch.from_numpy(curr_archiving_in_np)
    curr_archiving_fit = torch.from_numpy(curr_archiving_fit_np)
    return curr_archiving_in,curr_archiving_fit


