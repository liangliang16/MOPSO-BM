from sklearn.model_selection import train_test_split
from MOPSO_BM.MOPSO import *
from Problem.test import *
from fuzzysys.Basic_TSK import *
from Problem.Problem import *
from skrebate import ReliefF
import numpy as np


# hyper-parameter
tra_rate = 0.8
sigma = 0.5
NA = 80
cycle = 80
mesh_div = 10
thresh = 15
mutation_rate = 0.1

# load dataset
dataset_name = r'Pima'
dataset = torch.load(fr'datasets/{dataset_name}.pt')
sam, sam_label = dataset.data, dataset.label

# feature selection (if the number of dimensions > 100)
if sam.size(1) > 100:
    X = sam.numpy()
    y = sam_label.numpy().ravel()
    fs = ReliefF(n_neighbors=5, n_features_to_select=20)
    fs.fit(X, y)
    selected_feature_indices = np.argsort(fs.feature_importances_)[::-1][:20]
    selected_X = X[:, selected_feature_indices]
    sam = torch.tensor(selected_X)
sam_label = onehot(sam_label)

# split train-test samples
tra_sam, test_sam, tra_label, test_label = train_test_split(sam, sam_label, train_size=tra_rate, stratify=sam_label)

# preprocessing, linearly normalize the training and test samples into the interval [0,1]
min_max_scaler = preprocessing.MinMaxScaler(feature_range=(0, 1))
tra_sam = torch.Tensor(min_max_scaler.fit_transform(tra_sam))
test_sam = torch.Tensor(min_max_scaler.transform(test_sam))
num_tra_sam, num_fea = tra_sam.shape
num_class = tra_label.size(1)

# init the model
initial_tsk = Basic_TSK(in_dim=num_fea, out_dim=num_class, tra_sam=tra_sam, tra_label=tra_label,
                        sigma=sigma, tnorm='prod')
initial_con_param = initial_tsk.train(model_input=tra_sam, target_output=tra_label)
initial_tra_loss, initial_tra_acc = test(model_input=tra_sam, model=initial_tsk, target_output=tra_label)
initial_test_loss, initial_test_acc = test(model_input=test_sam, model=initial_tsk, target_output=test_label)
print('initial model, training acc: {:.4f}, test acc: {:.4f}'.format(initial_tra_acc, initial_test_acc))
initial_centers, _, _ = initial_tsk.get_parameter()
num_rule = initial_centers.size(0)
lse_pos = GetTSKParams(num_rule, initial_con_param)

# optimize the model
problem = Problem(tra_sam=tra_sam, tra_label=tra_label, centers=initial_centers, sigma=sigma)
mopso = MOPSO(NA, problem, lse_pos, thresh, mutation_rate, mesh_div)
archivePos, archiveFit = mopso.done(cycle)
print('Pareto frontier: {}'.format(archiveFit))

for i in range(archivePos.size(0)):
    best_tsk = MOPSO_TSK(in_dim=num_fea, out_dim=num_class, tra_sam=initial_centers, param=archivePos[i],
                         sigma=sigma)
    best_tra_loss, best_tra_acc = test(model_input=tra_sam, model=best_tsk, target_output=tra_label)
    best_test_loss, best_test_acc = test(model_input=test_sam, model=best_tsk, target_output=test_label)
    print('optimized model, training acc: {:.4f}, test acc: {:.4f}'.format(best_tra_acc, best_test_acc))


