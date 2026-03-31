import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision.transforms import transforms
from model import MyModel



train_val_transforms=transforms.Compose([
    transforms.RandomCrop(32,padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.2,0.2),
    transforms.ToTensor(),
    transforms.Normalize((0.4912,0.4820,0.4464),(0.2471,0.2436,0.2617))#使用Calculate.py算出的mean和std
])

train_val_data=torchvision.datasets.CIFAR10(root="official_dataset",train=True,transform=train_val_transforms)
train_size=int(0.9*len(train_val_data))
val_size=len(train_val_data)-train_size
train_data,val_data=random_split(train_val_data,[train_size,val_size],torch.Generator().manual_seed(42))
train_dataloader=DataLoader(dataset=train_data,batch_size=64,drop_last=True)
val_dataloader=DataLoader(dataset=val_data,batch_size=64,drop_last=True)

#现有模型resnet18
# myModel=torchvision.models.resnet18()#引入模型
# myModel.conv1=nn.Conv2d(3,64,3,1,1,bias=False)#修改此层
# myModel.maxpool=nn.Identity()#删去此层
# myModel.fc=nn.Linear(512,10)#修改此层
myModel=MyModel()
myModel=myModel.cuda()#使用cuda的地方：模型，损失，输入
loss=nn.CrossEntropyLoss()
loss=loss.cuda()
optim=torch.optim.SGD(myModel.parameters(),lr=0.04)#0.04

total_train=0
epoch=10
for i in range(epoch):
    print("第{}轮训练开始...".format(i+1))
    for item in train_dataloader:
        imgs,targets=item#获取输入
        imgs=imgs.cuda()
        targets=targets.cuda()

        outputs=myModel(imgs)#输出
        res_loss=loss(outputs,targets)#计算损失

        optim.zero_grad()#优化器梯度清零
        res_loss.backward()#反向传播
        optim.step()#优化器优化
        total_train+=1
    print("此轮已累计训练了{}次".format(total_train))

    total_loss=0
    total_trueSum=0#验证集中预测正确的总数
    with torch.no_grad():#每一个epoch，用验证集评估一次，过程中不允许优化模型
        for item in val_dataloader:
            imgs,targets=item#获取输入
            imgs=imgs.cuda()
            targets=targets.cuda()

            outputs=myModel(imgs)#输出
            #print(outputs)
            #print(outputs.argmax(1))
            #print(targets)
            res_loss=loss(outputs,targets)#计算损失
            total_loss+=res_loss

            trueSum=(outputs.argmax(1)==targets).sum()#计算一个batch里预测正确的数目
            total_trueSum+=trueSum
    accuracy=total_trueSum/len(val_data)#准确率
    print("测试集的总损失：{}".format(total_loss))
    print("预测准确率：{}".format(accuracy))
print("训练结束")
torch.save(myModel.state_dict(),"myModel_{}.pt".format(epoch))#保存模型