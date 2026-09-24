import os

os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"
from sklearn.preprocessing import MinMaxScaler
import numpy as np
from torch.utils.data import Dataset
import scipy.io
import torch

from im_dataset import get_imbalance_dataset
import h5py


class BDGP(Dataset):
    def __init__(self, path):
        data1 = scipy.io.loadmat(path + 'BDGP.mat')['X1'].astype(np.float32)
        data2 = scipy.io.loadmat(path + 'BDGP.mat')['X2'].astype(np.float32)
        labels = scipy.io.loadmat(path + 'BDGP.mat')['Y'].transpose()
        self.x1 = data1
        self.x2 = data2
        self.y = labels
        self.data = [self.x1, self.x2]
        self.targets = labels.reshape(-1).astype(np.int32)

    def __len__(self):
        return self.data[0].shape[0]

    def __getitem__(self, idx):
        return [torch.from_numpy(self.data[0][idx]), torch.from_numpy(self.data[1][idx])], \
            torch.from_numpy(np.array(self.targets[idx]).reshape(1)), \
            torch.from_numpy(np.array(idx)).long()


class Hdigit():
    def __init__(self, path):
        data = scipy.io.loadmat(path + 'Hdigit.mat')
        self.Y = data['truelabel'][0][0].astype(np.int32).reshape(10000, )
        self.V1 = data['data'][0][0].T.astype(np.float32)
        self.V2 = data['data'][0][1].T.astype(np.float32)
        self.data = [self.V1, self.V2]
        self.targets = self.Y

    def __len__(self):
        return (len(self.targets))

    def __getitem__(self, idx):
        x1 = self.V1[idx]
        x2 = self.V2[idx]
        return [torch.from_numpy(x1), torch.from_numpy(x2)], self.Y[idx], torch.from_numpy(np.array(idx)).long()


class Fashion(Dataset):
    def __init__(self, path):
        self.Y = scipy.io.loadmat(path + 'Fashion.mat')['Y'].astype(np.int32).reshape(10000, )
        self.V1 = scipy.io.loadmat(path + 'Fashion.mat')['X1'].astype(np.float32)
        self.V2 = scipy.io.loadmat(path + 'Fashion.mat')['X2'].astype(np.float32)
        self.V3 = scipy.io.loadmat(path + 'Fashion.mat')['X3'].astype(np.float32)
        self.data = [self.V1, self.V2, self.V3]
        self.targets = self.Y

    def __len__(self):
        return (len(self.targets))

    def __getitem__(self, idx):
        x1 = self.V1[idx].reshape(784)
        x2 = self.V2[idx].reshape(784)
        x3 = self.V3[idx].reshape(784)

        return [torch.from_numpy(x1), torch.from_numpy(x2), torch.from_numpy(x3)], self.Y[idx], torch.from_numpy(
            np.array(idx)).long()


class Caltech(Dataset):
    def __init__(self, path):
        data = scipy.io.loadmat(path + 'Caltech-5V.mat')

        self.V1 = data['X1'].astype(np.float32)
        self.V2 = data['X2'].astype(np.float32)
        self.V3 = data['X3'].astype(np.float32)
        self.V4 = data['X4'].astype(np.float32)
        self.V5 = data['X5'].astype(np.float32)

        self.Y = data['Y'].astype(np.int32).reshape(-1)

        self.data = [self.V1, self.V2, self.V3, self.V4, self.V5]
        self.targets = self.Y

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        x1 = self.V1[idx]
        x2 = self.V2[idx]
        x3 = self.V3[idx]
        x4 = self.V4[idx]
        x5 = self.V5[idx]

        return [
            torch.from_numpy(x1),
            torch.from_numpy(x2),
            torch.from_numpy(x3),
            torch.from_numpy(x4),
            torch.from_numpy(x5),
        ], self.Y[idx], torch.from_numpy(np.array(idx)).long()


class COIL(Dataset):
    def __init__(self, path):
        data = scipy.io.loadmat(path + 'COIL20_3views.mat')

        self.V1 = data['x1'].astype(np.float32)
        self.V2 = data['x2'].astype(np.float32)
        self.V3 = data['x3'].astype(np.float32)

        self.Y = data['gt'].astype(np.int32).reshape(-1)

        self.data = [self.V1, self.V2, self.V3]
        self.targets = self.Y

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        x1 = self.V1[idx]
        x2 = self.V2[idx]
        x3 = self.V3[idx]

        return [
            torch.from_numpy(x1),
            torch.from_numpy(x2),
            torch.from_numpy(x3),
        ], self.Y[idx], torch.from_numpy(np.array(idx)).long()


class LandUse(Dataset):
    def __init__(self, path):
        data = scipy.io.loadmat(path + 'LandUse-21.mat', squeeze_me=True)

        self.Y = np.array(data['Y']).astype(np.int32).reshape(-1)
        sample_num = len(self.Y)

        views = np.array(data['X'], dtype=object).reshape(-1)

        self.V1 = self._format_view(views[0], sample_num)
        self.V2 = self._format_view(views[1], sample_num)
        self.V3 = self._format_view(views[2], sample_num)

        self.data = [self.V1, self.V2, self.V3]
        self.targets = self.Y

    def _format_view(self, x, sample_num):
        x = np.array(x).astype(np.float32)

        if x.shape[0] == sample_num:
            return x.reshape(sample_num, -1)
        elif x.shape[-1] == sample_num:
            return x.T.reshape(sample_num, -1)
        else:
            raise ValueError(f"Cannot infer sample dimension for view with shape {x.shape}")

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        x1 = self.V1[idx]
        x2 = self.V2[idx]
        x3 = self.V3[idx]

        return [
            torch.from_numpy(x1),
            torch.from_numpy(x2),
            torch.from_numpy(x3),
        ], self.Y[idx], torch.from_numpy(np.array(idx)).long()


class Scene15(Dataset):
    def __init__(self, path):
        data = scipy.io.loadmat(path + 'Scene15.mat', squeeze_me=True)

        self.Y = np.array(data['Y']).astype(np.int32).reshape(-1)
        sample_num = len(self.Y)

        views = np.array(data['X'], dtype=object).reshape(-1)

        self.V1 = self._format_view(views[0], sample_num)
        self.V2 = self._format_view(views[1], sample_num)
        self.V3 = self._format_view(views[2], sample_num)

        self.data = [self.V1, self.V2, self.V3]
        self.targets = self.Y

    def _format_view(self, x, sample_num):
        x = np.array(x).astype(np.float32)

        if x.shape[0] == sample_num:
            return x.reshape(sample_num, -1)
        elif x.shape[-1] == sample_num:
            return x.T.reshape(sample_num, -1)
        else:
            raise ValueError(f"Cannot infer sample dimension for view with shape {x.shape}")

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        x1 = self.V1[idx]
        x2 = self.V2[idx]
        x3 = self.V3[idx]

        return [
            torch.from_numpy(x1),
            torch.from_numpy(x2),
            torch.from_numpy(x3),
        ], self.Y[idx], torch.from_numpy(np.array(idx)).long()


class Handwritten(Dataset):
    def __init__(self, path):
        data = scipy.io.loadmat(path + 'handwritten.mat')

        self.Y = data['Y'].astype(np.int32).reshape(-1)
        if self.Y.min() == 1:
            self.Y = self.Y - 1

        self.views = [data[f'X{v}'].astype(np.float32) for v in range(1, 7)]
        self.data = self.views
        self.targets = self.Y

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        return [torch.from_numpy(v[idx]) for v in self.views], \
            self.Y[idx], torch.from_numpy(np.array(idx)).long()


class MNIST_USPS(Dataset):
    def __init__(self, path):
        data = scipy.io.loadmat(path + 'MNIST_USPS.mat', squeeze_me=True)

        self.Y = np.array(data['Y']).astype(np.int32).reshape(-1)
        sample_num = len(self.Y)

        self.V1 = np.array(data['X1']).astype(np.float32).reshape(sample_num, -1)
        self.V2 = np.array(data['X2']).astype(np.float32).reshape(sample_num, -1)

        self.data = [self.V1, self.V2]
        self.targets = self.Y

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        return [torch.from_numpy(self.V1[idx]), torch.from_numpy(self.V2[idx])], \
            self.Y[idx], torch.from_numpy(np.array(idx)).long()


def load_data(dataset, imbalance_ratio):
    if dataset == "BDGP":
        dataset = BDGP('./data/')
        if imbalance_ratio != 1:
            im_dataset, im_data_size = get_imbalance_dataset(dataset, 5, imbalance_ratio, split="train")
        dims = [1750, 79]
        view = 2
        data_size = 2500
        class_num = 5
    elif dataset == "Hdigit":
        dataset = Hdigit('./data/')
        if imbalance_ratio != 1:
            im_dataset, im_data_size = get_imbalance_dataset(dataset, 10, imbalance_ratio, split="train")
        dims = [784, 256]
        view = 2
        data_size = 10000
        class_num = 10
    elif dataset == "Fashion":
        dataset = Fashion('./data/')
        if imbalance_ratio != 1:
            im_dataset, im_data_size = get_imbalance_dataset(dataset, 10, imbalance_ratio, split="train")
        dims = [784, 784, 784]
        view = 3
        data_size = 10000
        class_num = 10
    elif dataset == "Caltech-5V":
        dataset = Caltech('./data/')
        if imbalance_ratio != 1:
            im_dataset, im_data_size = get_imbalance_dataset(dataset, 7, imbalance_ratio, split="train")
        dims = [40, 254, 1984, 512, 928]
        view = 5
        data_size = 1400
        class_num = 7
    elif dataset == "COIL20_3views":
        dataset = COIL('./data/')
        if imbalance_ratio != 1:
            im_dataset, im_data_size = get_imbalance_dataset(dataset, 20, imbalance_ratio, split="train")
        dims = [1024, 944, 4096]
        view = 3
        data_size = 1440
        class_num = 20
    elif dataset == "LandUse-21":
        dataset = LandUse('./data/')
        if imbalance_ratio != 1:
            im_dataset, im_data_size = get_imbalance_dataset(dataset, 21, imbalance_ratio, split="train")
        dims = [dataset.data[v].shape[1] for v in range(3)]
        view = 3
        data_size = 2100
        class_num = 21
    elif dataset == "Scene15":
        dataset = Scene15('./data/')
        if imbalance_ratio != 1:
            im_dataset, im_data_size = get_imbalance_dataset(dataset, 15, imbalance_ratio, split="train")
        dims = [dataset.data[v].shape[1] for v in range(3)]
        view = 3
        data_size = 4485
        class_num = 15
    elif dataset == "handwritten":
        dataset = Handwritten('./data/')
        if imbalance_ratio != 1:
            im_dataset, im_data_size = get_imbalance_dataset(dataset, 10, imbalance_ratio, split="train")
        dims = [dataset.data[v].shape[1] for v in range(6)]  # 216,76,64,6,240,47
        view = 6
        data_size = 2000
        class_num = 10
    elif dataset == "MNIST_USPS":
        dataset = MNIST_USPS('./data/')
        if imbalance_ratio != 1:
            im_dataset, im_data_size = get_imbalance_dataset(dataset, 10, imbalance_ratio, split="train")
        dims = [dataset.data[v].shape[1] for v in range(2)]  # 768, 784
        view = 2
        data_size = 5000
        class_num = 10
    else:
        raise NotImplementedError
    if imbalance_ratio == 1:
        return dataset, dims, view, data_size, class_num
    else:
        return im_dataset, dims, view, im_data_size, class_num
