from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import torchvision



trans_toTensor=torchvision.transforms.ToTensor()#下载官方CIFAR10数据集
#train_set=torchvision.datasets.CIFAR10("./official_dataset",train=True,transform=trans_toTensor)
test_set=torchvision.datasets.CIFAR10("../official_dataset", train=False, transform=trans_toTensor)#牌

test_loader=DataLoader(dataset=test_set,batch_size=64)#如何抽牌

writer=SummaryWriter("../logs/practice_logs/OfficialDataset_logs")
step=0
for item in test_loader:
    imgs,targets=item
    writer.add_images("test_set",imgs,step)#注意add_images的s
    step+=1
writer.close()