import time

import numpy as np

from loss import Loss
from network import Network
from metric import valid
from torch.utils.data import Dataset
import argparse
from dataloader import load_data
import os
import torch.nn.functional as F
import torch

from train import pretrain, contrastive_train

# Hdigit
# Fashion
# BDGP
# COIL20_3views
# Scene15
# LandUse-21
# handwritten
# MNIST_USPS
DatasetList = ["BDGP", "COIL20_3views", "Scene15", "handwritten", "Fashion"]
IM_ratios = [0.1, 0.5, 0.9]

result_f = open('result.txt', 'a')  # 追加'a',写入'w'
show_f = open('show.txt', 'a')


def log_result(text):
    result_f.write(text + '\n')
    result_f.flush()


for Dataname in DatasetList:
    for IM_ratio in IM_ratios:
        print("DataName:", Dataname)
        log_result(f"DataName: {Dataname}")
        log_result(f"Imbalance ratio: {IM_ratio}")

        parser = argparse.ArgumentParser(description='train')
        parser.add_argument('--dataset', default=Dataname)
        parser.add_argument('--batch_size', default=256, type=int)
        parser.add_argument("--temperature_f", default=0.5)
        parser.add_argument("--temperature_l", default=1.0)
        parser.add_argument("--learning_rate", default=0.0003)
        parser.add_argument("--weight_decay", default=0)
        parser.add_argument("--workers", default=8)

        parser.add_argument("--mse_epochs", default=200)
        parser.add_argument("--con_epochs", default=100)

        parser.add_argument("--feature_dim", default=1200)
        parser.add_argument("--high_feature_dim", default=200)
        parser.add_argument("--hidden_dim", default=200)

        parser.add_argument('--activation', type=str, default='relu', help='Activation function.')
        parser.add_argument('--views', type=int, default=2, help='Number of views.')
        parser.add_argument('--use_bn', type=bool, default=False, help='Whether to use batch normalization.')
        parser.add_argument('--mlp_layers', type=int, default=1, help='Number of MLP layers.')
        parser.add_argument("--alpha", default=1, help='Contrast loss hyperparameters.')
        parser.add_argument("--beta", default=0.05, help='Label alignment loss hyperparameters.')

        parser.add_argument("--gamma", default=1.0, type=float, help='Imbalance-aware attention strength.')

        args = parser.parse_args()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print("device:", device)
        if args.dataset == "Hdigit":
            args.views = 2
            # args.con_epochs = 200
            seed = 10

        if args.dataset == "Fashion":
            # args.con_epochs = 80
            args.views = 3
            seed = 10

        if args.dataset == "BDGP":
            # args.con_epochs = 150
            args.views = 2
            seed = 13

        if args.dataset == "COIL20_3views":
            args.views = 3
            seed = 10

        if args.dataset == "Scene15":
            args.views = 3
            seed = 10

        if args.dataset == "LandUse-21":
            args.views = 3
            seed = 10

        if args.dataset == "handwritten":
            args.views = 6
            seed = 10

        if args.dataset == "MNIST_USPS":
            args.views = 2
            seed = 10


        def setup_seed(seed):
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True


        dataset, dims, view, data_size, class_num = load_data(args.dataset, IM_ratio)

        data_loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=True,
            drop_last=True,
        )

        accs = []
        nmis = []
        purs = []
        if not os.path.exists('./models'):
            os.makedirs('./models')

        T = 1
        start_time = time.time()

        for i in range(T):
            print("ROUND:{}".format(i + 1))
            setup_seed(seed)
            model = Network(view, args, dims, args.feature_dim, args.high_feature_dim, class_num, device)
            model = model.to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
            criterion = Loss(args.batch_size, class_num, args.temperature_f, args.temperature_l, device).to(device)

            epoch = 1
            while epoch <= args.mse_epochs:
                pretrain(epoch, data_loader, view, device, optimizer, model)
                epoch += 1
            accuracies = []
            nmis = []
            purs = []
            losses = []
            while epoch <= args.mse_epochs + args.con_epochs:
                tot_loss = contrastive_train(epoch, data_loader, view, device, optimizer, model, criterion, args)
                # if epoch == args.mse_epochs + args.con_epochs:
                if epoch > args.mse_epochs and epoch % 10 == 0:
                    acc, nmi, pur = valid(model, args, device, dataset, view, data_size)
                    result_f.write(f"Epoch {epoch} Loss:{tot_loss:.6f} ACC={acc:.4f} NMI={nmi:.4f} PUR={pur:.4f}\n")
                    result_f.flush()
                    # state = model.state_dict()
                    # torch.save(state, './models/' + args.dataset + '.pth')
                    # print('Saving..')
                    accs.append(acc)
                    nmis.append(nmi)
                    purs.append(pur)
                epoch += 1

        end_time = time.time()
        print('Time: \033[94m{:.1f}s\033[0m'.format(end_time - start_time))
        log_result('Time: {:.1f}s'.format(end_time - start_time))

        best_i = int(np.argmax(accs))
        best_line = (f"{Dataname}\tIM_ratio={IM_ratio}\t"
                     f"ACC={accs[best_i]:.4f} NMI={nmis[best_i]:.4f} PUR={purs[best_i]:.4f}")
        log_result(best_line)
        log_result('')
        show_f.write(best_line + '\n')
        show_f.flush()

result_f.close()
show_f.close()
