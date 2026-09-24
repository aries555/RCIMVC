import torch.nn.functional as F
import torch


def pretrain(epoch, data_loader, view, device, optimizer, model):
    tot_loss = 0.
    criterion = torch.nn.MSELoss()
    for batch_idx, (xs, _, _) in enumerate(data_loader):
        for v in range(view):
            xs[v] = xs[v].to(device)
        optimizer.zero_grad()
        _, _, xrs, _, _, _ = model(xs)
        loss_list = []
        for v in range(view):
            loss_list.append(criterion(xs[v], xrs[v]))
        loss = sum(loss_list)
        loss.backward()
        optimizer.step()
        tot_loss += loss.item()
    if epoch % 10 == 0:
        print('Epoch {}'.format(epoch), 'Loss:{:.6f}'.format(tot_loss / len(data_loader)))


def contrastive_train(epoch, data_loader, view, device, optimizer, model, criterion, args):
    tot_loss = 0.
    mes = torch.nn.MSELoss()
    for batch_idx, (xs, _, _) in enumerate(data_loader):
        for v in range(view):
            xs[v] = xs[v].to(device)
        optimizer.zero_grad()
        hs, qs, xrs, zs, commonZ, label = model(xs)
        # 算频率权重
        pseudo_label = torch.argmax(label.detach(), dim=1)
        class_freq = torch.bincount(pseudo_label, minlength=criterion.class_num)
        loss_list = []
        for v in range(view):
            for w in range(v + 1, view):
                loss_list.append(criterion.forward_feature(hs[v], hs[w]) * args.alpha)
                # 类别加权损失
                # loss_list.append(criterion.forward_label(qs[v], qs[w]) * args.alpha)  # 均衡时的损失
                loss_list.append(criterion.forward_label(qs[v], qs[w], class_freq) * args.alpha)
            loss_list.append(F.kl_div(F.log_softmax(label, dim=1), F.softmax(qs[v], dim=1), reduction='sum') * args.beta)
            loss_list.append(mes(xs[v], xrs[v]))
        loss = sum(loss_list)
        loss.backward()
        optimizer.step()
        tot_loss += loss.item()
    if epoch % 10 == 0:
        print('Epoch {}'.format(epoch), 'Loss:{:.6f}'.format(tot_loss / len(data_loader)))
    return tot_loss
