"""
案例：
    演示CNN的综合案例，图像分类.
回顾：深度学习项日的步骤
1. 准备数据集.
    这里我们用的时候 计算机视觉模块 torchvision白带的CJEAR10数据集，包含6W张（32，32，3）的图片，5W张训练集，1W张测试集，10个分类，每个分类6K张图片。
    你需要单独安装一下 torchvision包，即：pip install torchvision
2. 搭建（卷积）神经网络
3． 模型训练。
4. 模型测试。
卷积层：
    提取图像的局部特征—特征图（Feature Map），计算方式：N = （W - F + 2P） //S+1
    每个卷积核都是1个神经元。
池化层：
    降维，有最大池化机严均池化。
    池化只在HW上做调整，通道上不改变
"""

# 导包
import torch
import torch.nn as nn
from dask.array import argmax
from torchvision.datasets import CIFAR10
from torchvision. transforms import ToTensor
import torch.optim as optim
from torch. utils.data import DataLoader
import time
import matplotlib.pyplot as plt
from torchsummary import summary


device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

def create_dataset():
    dataset_train = CIFAR10(train=True, root='./data', transform=ToTensor(), download=True)
    dataset_test = CIFAR10(train=False, root='./data', transform=ToTensor(), download=True)

    return dataset_train, dataset_test


class CNNModel(nn.Module):
    def __init__(self):
        super(CNNModel, self).__init__()
        self.model = nn.Sequential(
            nn.Conv2d(in_channels=3,out_channels=6,kernel_size=3,stride=1,padding=0),
            nn.BatchNorm2d(num_features=6, eps=1e-5, momentum=0.1, affine=True),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2,stride=1),

            nn.Conv2d(in_channels=6,out_channels=16,kernel_size=3,stride=1,padding=0),
            nn.BatchNorm2d(num_features=16, eps=1e-5, momentum=0.1, affine=True),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2,stride=1),

            nn.Conv2d(in_channels=16,out_channels=32,kernel_size=3,stride=1,padding=0),
            nn.BatchNorm2d(num_features=32, eps=1e-5, momentum=0.1, affine=True),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2,stride=1),

            nn.Flatten(),
            nn.Linear(in_features=32*529,out_features=576,bias=True,dtype=torch.float32),
            nn.ReLU(),

            nn.Linear(in_features=576,out_features=120 ,bias=True,dtype=torch.float32),
            nn.ReLU(),
            nn.Dropout(p=0.4), # Dropout 放在全连接层中间，不放在最后输出后面。

            nn.Linear(in_features=120,out_features=10 ,bias=True,dtype=torch.float32),



        )

    def forward(self,x):
        return self.model(x)


def train():

    datasets_train,_ = create_dataset()
    train_dataloader = DataLoader(dataset=datasets_train,batch_size=8,shuffle=True)

    model = CNNModel().to(device)
    model.train()


    epochs = 20
    loss_list = []
    train_acc = []

    loss_fn = nn.CrossEntropyLoss()
    criterion = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(epochs):

        num = 0
        corrrect_num = 0
        loss_list = []

        for x,y in train_dataloader:
            x = x.to(device)
            y = y.to(device)
            y_pred = model(x)
            loss = loss_fn(y_pred,y)
            loss_list.append(loss.item())

            criterion.zero_grad()
            loss.backward()
            criterion.step()

            num += len(y)
            corrrect_num += ((torch.argmax(y_pred,dim=1))== y).sum()

        print(f"{time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())},epoch/epochs:{epoch}/{epochs},loss:{loss_list[epoch]},train_acc:{corrrect_num/num}")

    torch.save(model.state_dict(),"./model/CNNModel1.pth")


def evaluate():
    model = CNNModel().to(device)
    model.load_state_dict(torch.load("./model/CNNModel1.pth"))


    _,datasets_test = create_dataset()
    test_dataloader = DataLoader(datasets_test,shuffle=False,batch_size=8)

    num = 0
    correct_num = 0
    for x,y in test_dataloader:
        num += len(y)

        x = x.to(device)
        y = y.to(device)
        y_pred = model(x)

        correct_num += ((torch.argmax(y_pred,dim=1))==y).sum()
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S',time.localtime())},test_acc:{correct_num/num}")






















if __name__ == '__main__':
    train()
    evaluate()




