from torch.utils.data import Dataset
import os
import cv2



class MyData(Dataset):#继承自Dataset，重写以下三个函数

    def __init__(self, root_dir, label_dir):#构造函数
        self.root_dir=root_dir#标签所在根目录名称
        self.label_dir=label_dir#标签名称
        self.path=os.path.join(self.root_dir,self.label_dir)#文件夹路径
        self.img_names=os.listdir(self.path)#图片名称

    def __getitem__(self, idx):#用索引[]访问时调用
        image_name=self.img_names[idx]
        image_item_path=os.path.join(self.root_dir,self.label_dir,image_name)#图片路径
        img=cv2.imread(image_item_path)#cv2.imshow("Image",img),cv2.waitKey(0)
        #img=Image.open(image_item_path) #img.show()
        label=self.label_dir
        return img,label

    def __len__(self):#len(对象)时调用
        return len(self.img_names)