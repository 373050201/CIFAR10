import torch.optim
import torchvision
from torch import nn
from torch.nn import Sequential, Conv2d, MaxPool2d, Flatten, Linear
from torch.utils.data import DataLoader



test_set=torchvision.datasets.CIFAR10("../official_dataset", train=False, transform=torchvision.transforms.ToTensor())
test_loader=DataLoader(dataset=test_set,batch_size=1,drop_last=True)

class MyModel(nn.Module):
    def __init__(self):
        super(MyModel,self).__init__()
        self.model1=Sequential(
            Conv2d(3,32,5,padding=2),
            MaxPool2d(2),
            Conv2d(32,32,5,padding=2),
            MaxPool2d(2),
            Conv2d(32,64,5,padding=2),
            MaxPool2d(2),
            Flatten(),
            Linear(1024,64),
            Linear(64,10)
        )

    def forward(self,x):
        x=self.model1(x)
        return x

myModel=MyModel()
myModel=myModel.cuda()
loss=nn.CrossEntropyLoss()
loss=loss.cuda()
optim=torch.optim.SGD(myModel.parameters(),lr=0.01)

for epoch in range(5):
    epoch_loss=0.0
    for item in test_loader:
        imgs,targets=item
        imgs=imgs.cuda()
        targets=targets.cuda()
        outputs=myModel(imgs)
        result_loss=loss(outputs,targets)
        optim.zero_grad()
        result_loss.backward()
        optim.step()
        epoch_loss+=result_loss
    print(epoch_loss)