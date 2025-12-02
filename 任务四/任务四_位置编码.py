from PIL import Image
import os
import torch
from torch.utils.data import Dataset, DataLoader, ConcatDataset, random_split
from torchvision import transforms
import torch.nn as nn


transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),  # 转化为1通道图象
    transforms.ToTensor(),
    transforms.Normalize((0.137,), (0.3081,))#预处理，归一化，防梯度消失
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
    def __init__(self, img_size=32,patch_size=16,in_channel=1, embed_dim=768,):
        super().__init__()
        self.patch_size = patch_size
        self.img_size = img_size
        self.in_channel = in_channel
        self.embed_dim = embed_dim
        self.proj = nn.Conv2d(in_channel, embed_dim, kernel_size=patch_size, stride=patch_size)
        # 计算patch数量,即被分后，图片有多少块，本例为4块
        num_patches = (img_size // patch_size) ** 2
        #序列长度（4个patch + 1个cls_token）
        #位置标签
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))#[1,5,768]，元素均为0
        #
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))#[1,1,768]，元素均为0

    def forward(self, x):
        x = self.proj(x)
        # 展平，[1，768，4]
        x = x.flatten(2)
        # 转置，[1，4，768]，[batch_size, sequence_length(序列长度), feature_dim]
        x = x.transpose(1, 2)
        # 拼接标签
        cls_tokens = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)  # [B, num_patches + 1, embed_dim]
        x = x + self.pos_embed  # 广播机制自动对齐
        return x

img = PatchEmbed(img_size=32, patch_size=16, in_channel=1, embed_dim=768)
airplane_dataloader = DataLoader(airplane_dataset, batch_size=1, shuffle=True)
#列出拼接后维度，发现多一维标签
count = 1
for i in airplane_dataloader:
    batch_img = img(i)
    print(batch_img.shape)
    count +=1
    if count == 10:
        break
    else:
        pass

print('运行完毕')