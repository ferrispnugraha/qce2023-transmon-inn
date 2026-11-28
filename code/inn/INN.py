# Inspired from https://github.com/vislearn/FrEIA

import torch
import torch.nn as nn
import torch.optim
import os

from FrEIA.framework import InputNode, OutputNode, Node, ReversibleGraphNet, InvertibleModule, GraphINN
from FrEIA.modules import (
    PermuteRandom,
    RNVPCouplingBlock,
)

def subnet_fc(c_in, c_out):
    # return nn.Sequential(nn.Linear(c_in, 256), nn.ReLU(), nn.Linear(256, c_out))
    first_layer = nn.Linear(c_in, 256)
    nn.init.xavier_uniform_(first_layer.weight)
    second_layer = nn.Linear(256, c_out)
    nn.init.xavier_uniform_(second_layer.weight)
    return nn.Sequential(first_layer, nn.ReLU(), second_layer)

# create swapping block
# class SwappingBlock(nn.Module):
class SwappingBlock(InvertibleModule):
    def __init__(self, dims_in, dims_c=[]):
        super().__init__(dims_in)
        self.dims_in = dims_in

    def forward(self, x, rev=False, jac=True):
        # in this case, the forward and reverse operations are identical
        # so we don't use the rev argument
        channel = self.dims_in[0][0]
        self.ndims = len(self.dims_in[0])
        self.split_len1 = channel // 2
        self.split_len2 = channel - channel // 2

        x = x[0]

        # split x into x1 and x2 to 2 tensors
        x1, x2 = torch.split(x, [self.split_len1, self.split_len2], dim=1)

        # swap x1 and x2
        # x = torch.cat([x2, x1], dim=1).unsqueeze(0)
        x = torch.cat([x2, x1], dim=1)
        # print('Swapping blk forward', x.shape)

        # return x
        return [x],0 #modif #PROBLEM

    def output_dims(self, input_dims):
        return input_dims


class INN():
    def __init__(self, ndim_tot, n_stack, n_repeat):
        super(INN, self).__init__()
        self.model_list = []
        for _ in range(n_repeat):
            nodes = [InputNode(ndim_tot, name="input")]

            k = 0
            while k < (n_stack - 1):

                nodes.append(
                    Node(
                        nodes[-1],
                        RNVPCouplingBlock,
                        {"subnet_constructor": subnet_fc},
                        name=f"coupling_{k}",
                    )
                )

                nodes.append(
                    Node(nodes[-1], PermuteRandom, {"seed": k}, name=f"permute_{k}")
                )

                nodes.append(Node(nodes[-1], SwappingBlock, {}, name=f"swap_{k}"))
                k += 1

            nodes.append(
                Node(
                    nodes[-1],
                    RNVPCouplingBlock,
                    {"subnet_constructor": subnet_fc},
                    name=f"coupling_{k}",
                )
            )

            nodes.append(
                Node(nodes[-1], PermuteRandom, {"seed": k}, name=f"permute_{k}")
            )

            nodes.append(OutputNode(nodes[-1], name="output"))
            # model = ReversibleGraphNet(nodes, verbose=False) #will deprecate
            model = GraphINN(nodes, verbose=False)
            self.model_list.append(model)

    def load(self, dirname):
        model_names = os.listdir(dirname)
        model_names = [dirname + '/'+model_name for model_name in model_names]

        for i in range(len(model_names)):
            model = self.model_list[i]
            model.load_state_dict(torch.load(model_names[i]))

    def save(self, dirname):
        # if dirname doesn't exist, create it
        if not os.path.exists(dirname):
            os.makedirs(dirname)
        for i in range(len(self.model_list)):
            torch.save(self.model_list[i].state_dict(), dirname+f'/model_{i}.pt')

def MMD_multiscale(x, y):
    xx, yy, zz = torch.mm(x,x.t()), torch.mm(y,y.t()), torch.mm(x,y.t())

    rx = (xx.diag().unsqueeze(0).expand_as(xx))
    ry = (yy.diag().unsqueeze(0).expand_as(yy))

    dxx = rx.t() + rx - 2.*xx
    dyy = ry.t() + ry - 2.*yy
    dxy = rx.t() + ry - 2.*zz

    XX, YY, XY = (torch.zeros(xx.shape),
                  torch.zeros(xx.shape),
                  torch.zeros(xx.shape))

    for a in [0.05, 0.2, 0.9]: # hyperparameters?
        XX += a**2 * (a**2 + dxx)**-1
        YY += a**2 * (a**2 + dyy)**-1
        XY += a**2 * (a**2 + dxy)**-1

    return torch.mean(XX + YY - 2.*XY)


def fit(input, target):
    return torch.mean((input - target)**2)