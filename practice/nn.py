import torch
import torchvision
from torch.utils.data import DataLoader
from torch import nn
from torch.nn import Conv2d, MaxPool2d, Linear
from torch.utils.tensorboard import SummaryWriter

test_set=torchvision.datasets.CIFAR10("../official_dataset", train=False, transform=torchvision.transforms.ToTensor())
test_loader=DataLoader(dataset=test_set,batch_size=64,drop_last=True)

class MyModel_conv2d(nn.Module):
    def __init__(self):
        super(MyModel_conv2d,self).__init__()
        self.conv1=Conv2d(in_channels=3,out_channels=3,kernel_size=3)
    def forward(self,x):
        x=self.conv1(x)
        return x

class MyModel_maxPool2d(nn.Module):
    def __init__(self):
        super(MyModel_maxPool2d,self).__init__()
        self.maxPool1=MaxPool2d(kernel_size=3)
    def forward(self,x):
        x=self.maxPool1(x)
        return x

class MyModel_linear(nn.Module):
    def __init__(self):
        super(MyModel_linear,self).__init__()
        self.linear1=Linear(196608,10)
    def forward(self,x):
        x=self.linear1(x)
        return x

myModel_conv2d=MyModel_conv2d()
myModel_maxPool2d=MyModel_maxPool2d()
myModel_linear=MyModel_linear()

writer=SummaryWriter("../logs/practice_logs/nn_logs")
step=1
for item in test_loader:
    imgs,targets=item
    writer.add_images("input imgs",imgs,step)

    #conv2d
    output_conv2d=myModel_conv2d(imgs)
    writer.add_images("output_conv2d imgs",output_conv2d,step)

    #maxPool2d
    output_maxPool2d=myModel_maxPool2d(imgs)
    writer.add_images("output_maxPool2d imgs",output_maxPool2d,step)

    #linear
    imgs_flatten=torch.flatten(imgs)
    if step==3:
        print(imgs_flatten.shape)
    output_linear=myModel_linear(imgs_flatten)
    if step==3:
        print(output_linear.shape)

    step+=1
writer.close()