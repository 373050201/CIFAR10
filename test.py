import torch
import torchvision
from torch.utils.data import DataLoader
from torchvision.transforms import transforms
from model import MyModel
import matplotlib.pyplot as plt



test_transforms=transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4912,0.4820,0.4464),(0.2471,0.2436,0.2617))
])

test_data=torchvision.datasets.CIFAR10("dataset", train=False, transform=test_transforms)
test_dataloader=DataLoader(test_data,64,drop_last=True,shuffle=True)

myModel=MyModel()
myModel=myModel.cuda()
myModel.load_state_dict(torch.load("myModel_10.pt"))

trueSum=0
for item in test_dataloader:
    imgs,targets=item
    imgs=imgs.cuda()
    targets=targets.cuda()

    outputs=myModel(imgs)
    trueSum+=(outputs.argmax(1)==targets).sum()
accuracy=trueSum/len(test_data)
print("预测准确率：{}".format(accuracy))

show_nums=4#随机在测试集抽show_nums张图展示
count=0
for item in test_dataloader:
    imgs,targets=item
    count+=1
    if count<=show_nums:
        img=imgs[0]
        target=targets[0]

        resize = transforms.Resize((250, 250))
        img_resize = resize(img)
        img_resize_HWC=img_resize.permute(1,2,0)#将tensor的CHW转化为HWC
        img_np=img_resize_HWC.numpy()#tensor转化为np
        plt.imshow(img_np)
        plt.axis("off")

        print("目标值为{}".format(target))#0-飞机，1-手机，2-鸟，3-猫，4-鹿，5-狗，6-蛙，7-马，8-船，9-卡车
        img=img.unsqueeze(0)#在开头加一个长度为1的维度，代表图片数量，符合输入
        img=img.cuda()#模型和输入都在GPU上
        output=myModel(img)#同样方法计算预测值
        predict=output.argmax(1).item()
        print("预测值为{}\n".format(predict))
        plt.show()

    if count==show_nums:
        break