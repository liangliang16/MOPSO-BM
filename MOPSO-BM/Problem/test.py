from sklearn import preprocessing
from fuzzysys.Basic_TSK import *
from sklearn import metrics


def test(model_input, model, target_output):
    model_input = model_input.double()
    target_output = target_output.double()
    model_output, _ = model.forward(model_input)
    criterion = my_loss_fun
    loss = criterion(model_output, target_output)
    acc = metrics.accuracy_score(target_output.argmax(dim=1), model_output.argmax(dim=1))
    return loss, acc


def my_loss_fun(y: torch.tensor = None, z: torch.tensor = None):
    return ((y - z) ** 2).sum() / (2 * y.size(0))


def onehot(vec):
    enc = preprocessing.OneHotEncoder().fit(vec)
    return torch.Tensor(enc.transform(vec).toarray())


def get_sam_label(dataset_file: str):
    dataset = torch.load(dataset_file)
    return dataset.data, dataset.label


def euclidean_distance(point1, point2):
    return torch.sqrt(torch.sum((point1 - point2)**2))




