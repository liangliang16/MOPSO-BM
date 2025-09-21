import torch
from . import init
from . import update


class MOPSO:
    def __init__(self, NA, problem, lse_pos, thresh, mutation_rate, mesh_div):
        """
        :param NA: number of particles.
        :param problem: problem instance.
        :param lse_pos: the first particle of the initial population.
        :param thresh: threshold for the external archive.
        :param mutation_rate: mutation rate.
        :param mesh_div: number of grid divisions.
        """

        self.NA = NA
        self.problem = problem
        self.lse_pos = lse_pos
        self.D = self.lse_pos.size(0)
        self.num_rule = sum(lse_pos == 1)
        self.thresh = thresh
        self.mutation_rate = mutation_rate
        self.mesh_div = mesh_div
        self.Xmax = torch.ones(self.D, )
        self.Xmin = torch.cat([0 * torch.ones(self.num_rule, ), -1 * torch.ones(self.D-self.num_rule, )])
        self.Vmax = 10 * torch.ones(self.D, )
        self.Vmin = -10 * torch.ones(self.D, )


    # evaluate fitness values
    def evaluation_fitness(self):
        self.fitness = torch.zeros((self.NA, 2))
        self.fitness[:, 0] = self.problem.CalErr(self.pos)
        self.fitness[:, 1] = self.problem.CalRuleCount(self.pos, False)


    # the first mutation operator
    def mutation1(self):
        NM = round(self.NA * self.mutation_rate)
        chosen_indices = torch.multinomial(torch.ones(self.NA), NM)
        for i in range(NM):
            for j in range(self.D):
                if torch.rand(1) < 0.05:
                    particle_ind = chosen_indices[i]
                    self.pos[particle_ind,j] = torch.rand(1)


    # the second mutation operator
    def mutation2(self):
        num_rule = sum(self.lse_pos == 1)
        r = torch.round(num_rule * 0.1).int().item()
        indices = self.problem.KNN(k = r)
        rule = self.pos[:,0:num_rule]
        NM = round(self.NA * self.mutation_rate)
        chosen_indices = torch.multinomial(torch.ones(self.NA), NM)
        chosen_rule = rule[chosen_indices]
        for i in range(NM):
            for j in range(num_rule):
                if torch.rand(1) < 0.5:
                    particle_ind = chosen_indices[i]
                    sam_ind = indices[j]
                    similar_rule = chosen_rule[i,sam_ind]
                    similar_rule = torch.where(similar_rule > 0.5, torch.tensor(1), torch.tensor(0))
                    count = torch.sum(similar_rule)
                    if count <= round(r/2):
                        self.pos[particle_ind, j] = (1 + 0.3) * self.pos[particle_ind, j]
                    else:
                        self.pos[particle_ind, j] = (1 - 0.3) * self.pos[particle_ind, j]


    # the Bi-Mutation operator
    def mutation3(self):
        NM = round(self.NA * self.mutation_rate)
        num_rule = sum(self.lse_pos == 1)
        r = torch.round(num_rule * 0.1).int().item()
        chosen_indices = torch.multinomial(torch.ones(self.NA), NM)
        indices = self.problem.KNN(k = r)
        rule = self.pos[:, 0:num_rule]
        chosen_rule = rule[chosen_indices]
        for i in range(NM):
            if torch.rand(1) < 0.5:
                for j in range(self.D):
                    if torch.rand(1) < 0.05:
                        particle_ind = chosen_indices[i]
                        self.pos[particle_ind, j] = torch.rand(1)
            else:
                for j in range(num_rule):
                    if torch.rand(1) < 0.5:
                        particle_ind = chosen_indices[i]
                        sam_ind = indices[j]
                        similar_rule = chosen_rule[i, sam_ind]
                        similar_rule = torch.where(similar_rule > 0.5, torch.tensor(1), torch.tensor(0))
                        count = torch.sum(similar_rule)
                        if count <= round(r/2) :
                            self.pos[particle_ind, j] = (1 + 0.3) * self.pos[particle_ind, j]
                        else:
                            self.pos[particle_ind, j] = (1 - 0.3) * self.pos[particle_ind, j]


    def initialize(self):
        self.pos = init.init_position(self.NA, self.lse_pos)
        self.vel = init.init_velocity(self.NA, self.Vmax, self.Vmin)
        self.evaluation_fitness()
        self.pbestPos, self.pbestFit = init.init_pbest(self.pos, self.fitness)
        self.archivePos, self.archiveFit = init.init_archive(self.pos, self.fitness)
        self.gbestPos, self.gbestFit = update.update_gbest(self.archivePos, self.archiveFit, self.mesh_div, self.NA)


    def update(self,t):
        self.vel = update.update_vel(self.vel, self.Vmin, self.Vmax, self.pos, self.pbestPos, self.gbestPos, t)
        self.pos = update.update_pos(self.pos, self.vel, self.Xmin, self.Xmax)
        #self.mutation1()
        #self.mutation2()
        self.mutation3()
        self.evaluation_fitness()
        self.pbestPos, self.pbestFit = update.update_pbest(self.pos, self.fitness, self.pbestPos, self.pbestFit)
        self.archivePos, self.archiveFit = update.update_archive(self.pos, self.fitness, self.archivePos,
                                                                   self.archiveFit,self.thresh, self.mesh_div)
        self.gbestPos, self.gbestFit = update.update_gbest(self.archivePos, self.archiveFit, self.mesh_div, self.NA)


    def done(self,cycle):
        self.initialize()
        for i in range(cycle):
            self.update(i)
        return self.archivePos, self.archiveFit


