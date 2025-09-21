import torch
import torch.nn as nn


class Basic_TSK(nn.Module):
    def __init__(self, in_dim, out_dim, tra_sam, tra_label, sigma, tnorm='prod'):
        """
        First-order TSK fuzzy system.
        :param in_dim: input dimension.
        :param out_dim: output dimension.
        :param tra_sam: training samples.
        :param tra_label: training labels.
        :param sigma: standard deviation of the membership function.
        :param tnorm: for computing firing strength, {'prod'(default),'min'}.
        """
        super(Basic_TSK, self).__init__()

        self.in_dim = in_dim
        self.out_dim = out_dim
        self.tra_sam = tra_sam
        self.tra_label = tra_label
        self.tnorm = tnorm
        self.centers = None
        self.reinit_center(model_input=tra_sam)
        self.spreads = sigma * torch.ones([self.num_rule, in_dim], dtype=torch.float64)
        self.con_param = torch.zeros([self.out_dim, self.num_rule, self.in_dim + 1], dtype=torch.float64)


    # Sample Filtering 
    def reinit_center(self, model_input):
        model_input = model_input.float()
        while model_input.size(0) > 200:
            N = model_input.size(0)
            k = int (N * 0.1)
            distance_matrix = torch.cdist(model_input, model_input)
            knn_distance = torch.topk(distance_matrix, k + 1, largest=False, sorted=True).values[:, 1:].sum(dim=1)
            index = torch.argmin(knn_distance)
            model_input = torch.cat((model_input[:index], model_input[index + 1:]))
        centers = model_input
        self.centers = centers
        self.num_rule = self.centers.size(0)
        return centers


    # forward propagation
    def forward(self, model_input):
        global fir_str
        model_input = model_input.double()
        membership_value = membership_fun(model_input.unsqueeze(1), self.centers, self.spreads)
        in_dim= self.in_dim
        if self.tnorm == 'prod':
            fir_str = membership_value[:, :, range(in_dim)].prod(dim=2)
        elif self.tnorm == 'min':
            fir_str = membership_value[:, :, range(in_dim)].min(dim=2).values
        fir_str_bar = fir_str / torch.sum(fir_str, 1).unsqueeze(1)
        rule_output = (self.con_param[:, :, 1:] @ model_input.T).T + self.con_param[:, :, 0].T
        model_output = torch.einsum('NRC,NR->NC', rule_output, fir_str_bar)
        return model_output, fir_str_bar


    # get model parameters
    def get_parameter(self):
        initial_centers = self.centers.data.clone()
        initial_spreads = self.spreads.data.clone()
        initial_con_param = self.con_param.data.clone()
        return initial_centers, initial_spreads, initial_con_param


    # train the model
    def train(self, model_input, target_output):
        global fir_str
        model_input = model_input.double()
        target_output = target_output.double()
        num_sam = model_input.size(0)
        membership_value = membership_fun(model_input.unsqueeze(1), self.centers, self.spreads)
        in_dim = self.in_dim
        if self.tnorm == 'prod':
            fir_str = membership_value[:, :, range(in_dim)].prod(dim=2)
        elif self.tnorm == 'min':
            fir_str = membership_value[:, :, range(in_dim)].min(dim=2).values
        fir_str_bar = fir_str / torch.sum(fir_str, 1).unsqueeze(1)
        fir_str_bar_extend = extend_matrix(fir_str_bar, in_dim)
        ones_column = torch.ones(num_sam, 1, dtype=model_input.dtype)
        model_input_extend = torch.cat((ones_column,model_input), dim=1)
        model_input_extend = model_input_extend.repeat(1, self.num_rule)
        H = fir_str_bar_extend * model_input_extend
        H_t = H.t()
        HH = torch.matmul(H_t, H)
        I = 1 * torch.eye(HH.size(0))
        HH_pinv = torch.inverse(HH + I)
        P = torch.matmul(torch.matmul(HH_pinv, H_t),target_output)
        P_t = P.t()
        con_param = P_t.flatten().reshape(self.out_dim, self.num_rule, self.in_dim + 1)
        self.con_param = con_param
        return con_param


def extend_matrix(F, in_dim):
    rows, cols = F.size()
    F_extend = torch.zeros(rows, cols * (in_dim+1))
    for i in range(cols):
        col_data = F[:, i].unsqueeze(1)
        extended_col = col_data.repeat(1, (in_dim+1))
        F_extend[:, i*(in_dim+1):(i+1)*(in_dim+1)] = extended_col
    return F_extend


def membership_fun(x, m, sigma):
    return torch.exp(-(x - m) ** 2 / (2 * sigma ** 2))

