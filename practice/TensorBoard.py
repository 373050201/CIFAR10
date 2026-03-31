from practice.Classes import MyData
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms
import cv2



root_dir= "../insect_dataset/train"
label_dir="ants"
ants_data=MyData(root_dir,label_dir)
img,label=ants_data[0]

img_cvt=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)#BGR转换RGB，防止颜色不一致

trans_toTensor=transforms.ToTensor()#转换为tensor
img_tensor=trans_toTensor(img)
img_cvt_tensor=trans_toTensor(img_cvt)

#Compose用法：trans_toTensor=transforms.Compose([transforms.ToTensor(),...])复合，前一输出作为下一输入

writer=SummaryWriter("../logs/practice_logs/imgType_logs")
#以下分别为np，tensor型图片放入tensorboard的方法
writer.add_image("img_np",img,0,dataformats='HWC')#若是np型则用HWC
writer.add_image("img_np",img_cvt,1,dataformats='HWC')
writer.add_image("img_tensor",img_tensor,0)#tensor默认CHW
writer.add_image("img_tensor",img_cvt_tensor,1)
writer.close()