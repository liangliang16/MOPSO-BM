from fuzzysys.MOPSO_TSK import *
from sklearn import metrics


class Problem:
    def __init__(self, tra_sam, tra_label, centers, sigma):
        self.tra_sam = tra_sam
        self.tra_label = tra_label
        self.num_tra_sam, self.num_fea = tra_sam.shape
        self.centers = centers
        self.num_class = tra_label.size(1)
        self.num_rule = centers.size(0)
        self.sigma = sigma


    # K-nearest neighbors
    def KNN(self, k):
        X1 = self.centers.unsqueeze(1).expand(self.num_rule, self.num_rule, self.num_fea)
        X2 = self.centers.unsqueeze(0).expand(self.num_rule, self.num_rule, self.num_fea)
        distance_matrix = torch.sqrt(torch.sum((X1 - X2) ** 2, dim=2))
        _, indices = torch.topk(distance_matrix, k=k + 1, dim=1, largest=False)
        indices = indices[:, 1:]
        return indices


    # Calculate classification error rate
    def CalErr(self, PopDec):
        NA, _ = PopDec.shape
        error = torch.zeros(NA)
        for i in range(NA):
            tsk_train = MOPSO_TSK(in_dim=self.num_fea, out_dim=self.num_class, tra_sam=self.centers, param=PopDec[i], sigma=self.sigma)
            model_output, _ = tsk_train.forward(self.tra_sam)
            target_output = self.tra_label.double()
            acc = metrics.accuracy_score(target_output.argmax(dim=1), model_output.argmax(dim=1))
            error[i] = 1-torch.tensor(acc)
        return error


    # Calculate rule count
    def CalRuleCount(self, PopDec, normal):
        rule = PopDec[:, 0:self.num_rule]
        rule_ind = torch.where(rule > 0.5 , torch.tensor(1), torch.tensor(0))
        count = torch.sum(rule_ind, dim=1)
        if normal:
            count = count / self.num_rule
        return count


# Get the first particle
def GetTSKParams(num_rule, initial_con_param):
    num_rule = num_rule
    rule_ind = torch.ones(num_rule)
    rule_param = initial_con_param.flatten()
    lse_pos = torch.cat([rule_ind, rule_param])
    return lse_pos
