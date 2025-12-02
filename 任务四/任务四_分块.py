#VIT分块，以数据集2中airplane为例

from PIL import Image
import os
from matplotlib import pyplot as plt
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import torch.nn as nn


transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),  # 转化为1通道图象
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))#预处理，归一化，防梯度消失
])


class LabelDataset(Dataset):
    def __init__(self, path, label, transform=None):
        self.path = path
        self.label = label
        self.transform = transform
        self.image_files = [f for f in os.listdir(self.path)]
    # 提取长度，供DataLoader使用
    def __len__(self):
        return len(self.image_files)
    # DataLoader重复执行batch_size=64次，每次用索引idx返回1张图
    def __getitem__(self, idx):
        #合并图片路径
        img_path = os.path.join(self.path, self.image_files[idx])
        img = Image.open(img_path)
        #tensor转化
        img = self.transform(img)
        #将图片返回
        return img

airplane_dataset = LabelDataset(path='D:/python project/dataset_2/airplane',label=0, transform=transform)
#分块
class PatchEmbed(nn.Module):
    def __init__(self, img_size=32*32,patch_size=16,in_channel=1, embed_dim=768):
        super().__init__()#类继承的初始化方法
        self.patch_size = patch_size
        self.img_size = img_size
        self.in_channel = in_channel
        self.embed_dim = embed_dim
        #使用卷积层实现图像分割和投影
        self.proj = nn.Conv2d(in_channel, embed_dim, kernel_size=patch_size, stride=patch_size)
    def forward(self, x):
        x = self.proj(x)#torch.Size([1, 768, 2, 2])
        #展平，[1,768,4]
        x = x.flatten(2)
        #转置，[1，4，768]，[batch_size, sequence_length, feature_dim]
        x = x.transpose(1, 2)
        return x
#PatchEmbed 类（通常是 nn.Module 的子类）会实现 __call__ 方法。这使得实例img可以像函数一样被调用
img = PatchEmbed(img_size=32*32, patch_size=16, in_channel=1, embed_dim=768)
airplane_dataloader = DataLoader(airplane_dataset, batch_size=1, shuffle=True)

def pp():
    for i in airplane_dataloader:
        # img(i) 触发 PatchEmbed.forward(i)
        batch_img = img(i)
        # torch.Size([1, 4, 768])
        print(batch_img.shape)
        # 绘出直方图
        first_patch_features = batch_img[0, 0, :].detach().numpy()  # 取[1，4，768]中4的第一个
        plt.hist(first_patch_features, bins=50)
        plt.title("first patch features")
        plt.show()

        second_patch_features = batch_img[0, 1, :].detach().numpy()
        plt.hist(second_patch_features, bins=50)
        plt.title("second patch features")
        plt.show()

        third_patch_features = batch_img[0, 2, :].detach().numpy()
        plt.hist(third_patch_features, bins=50)
        plt.title("third patch features")
        plt.show()

        forth_patch_features = batch_img[0, 3, :].detach().numpy()
        plt.hist(first_patch_features, bins=50)
        plt.title("first patch features")
        plt.show()

        break
def display():
    for i in airplane_dataloader:
    # img(i) 触发 PatchEmbed.forward(i)
        batch_img = img(i)
    # torch.Size([1, 4, 768])
        print(batch_img.shape)
    # 绘出直方图
        first_patch_features = batch_img[0, 0, :].detach() # 取[1，4，768]中4的第一个
        print(first_patch_features.shape)
        plt.hist(first_patch_features, bins=50)
        plt.title("first patch features")
        plt.show()

        second_patch_features = batch_img[0, 1, :].detach().numpy()
        plt.hist(second_patch_features, bins=50)
        plt.title("second patch features")
        plt.show()

        third_patch_features = batch_img[0, 2, :].detach().numpy()
        plt.hist(third_patch_features, bins=50)
        plt.title("third patch features")
        plt.show()

        forth_patch_features = batch_img[0, 3, :].detach().numpy()
        plt.hist(first_patch_features, bins=50)
        plt.title("first patch features")
        plt.show()
        break
display()
print('运行完毕')