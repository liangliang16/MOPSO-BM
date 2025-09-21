import torch
import torch.nn as nn


class MOPSO_TSK(nn.Module):
    def __init__(self, in_dim, out_dim, tra_sam, param, sigma, tnorm='prod'):
        """
        First-order TSK fuzzy system.
        :param in_dim: input dimension.
        :param out_dim: output dimension.
        :param tra_sam: training samples.
        :param tra_label: training labels.
        :param sigma: standard deviation of the membership function.
        :param tnorm: for computing firing strength, {'prod'(default),'min'}.
        """
        super(MOPSO_TSK, self).__init__()

        self.in_dim = in_dim
        self.out_dim = out_dim
        self.tra_sam = tra_sam
        self.param = param
        self.tnorm = tnorm
        self.centers = tra_sam
        self.num_rule = self.centers.size(0)
        self.spreads = sigma * torch.ones([self.num_rule, self.in_dim], dtype=torch.float64)
        self.con_param = torch.zeros([self.out_dim, self.num_rule, self.in_dim + 1], dtype=torch.float64)
        self.num_con_param = self.out_dim * self.num_rule * (self.in_dim + 1)
        self.setparams()


    # set model parameters
    def setparams(self):
        global rule_ind
        rule_ind = self.param[0 : self.num_rule]
        rule_ind = torch.where(rule_ind > 0.5 , torch.tensor(1), torch.tensor(0))
        con_param = self.param[self.num_rule : self.num_rule + self.num_con_param]
        self.con_param = con_param.reshape(self.out_dim, self.num_rule, self.in_dim + 1)


    # forward propagation
    def forward(self, model_input):
        global fir_str
        model_input = model_input.double()
        membership_value = membership_fun(model_input.unsqueeze(1), self.centers, self.spreads)
        in_dim = self.in_dim
        if self.tnorm == 'prod':
            fir_str = membership_value[:,:, range(in_dim)].prod(dim=2)
        elif self.tnorm == 'min':
            fir_str = membership_value[:,:, range(in_dim)].min(dim=2).values
        fir_str = fir_str * rule_ind
        fir_str_bar = fir_str / torch.sum(fir_str, 1).unsqueeze(1)
        rule_output = (self.con_param[:, :, 1:] @ model_input.T).T + self.con_param[:, :, 0].T
        model_output = torch.einsum('NRC,NR->NC', rule_output, fir_str_bar)
        return model_output, self.con_param.data


def membership_fun(x, m, sigma):
    return torch.exp(-(x - m) ** 2 / (2 * sigma ** 2))