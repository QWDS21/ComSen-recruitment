#本模型采用Pix2Pix U-Net架构
import os
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms,models
import torch.nn.functional as F
from matplotlib import pyplot as plt
# 定义图像转换
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])  # [-1, 1]
])
#图片与标签提取类，继承Dataset类
class LabelDataset(Dataset):
    def __init__(self,hazy_paths,clear_paths, transform=None):
        self.hazy_paths = hazy_paths
        self.clear_paths = clear_paths
        self.transform = transform
        self.hazy_files = [f for f in os.listdir(self.hazy_paths)]
        self.clear_files = [f for f in os.listdir(self.clear_paths)]
    # 提取长度，供DataLoader使用
    def __len__(self):
        return len(self.hazy_files)
    # DataLoader重复执行batch_size=64次，每次用索引idx返回1张图
    def __getitem__(self, idx):
        #合并图片路径
        hazy_path = os.path.join(self.hazy_paths, self.hazy_files[idx])
        hazy = Image.open(hazy_path)
        clear_path = os.path.join(self.clear_paths, self.clear_files[idx])
        clear = Image.open(clear_path)
        #tensor转化
        img_hazy = self.transform(hazy)
        clear_img = self.transform(clear)
        #将图片与标签返回
        return img_hazy,clear_img # 输入是有雾图，输出是清晰图
train_dataset = LabelDataset(
    hazy_paths='RRSHID/hazy',
    clear_paths='RRSHID/clear',
    transform=transform)
# 划分训练/测试
train_dataset, test_dataset = torch.utils.data.random_split(train_dataset, [2053,1000])
train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

# 4. 定义 U-Net
#向下采样
class UNetDown(nn.Module):
    def __init__(self, in_channels, out_channels, normalize=True, dropout=0.0):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True)
        ]
        #标准化,加速收敛，并缓解梯度消失
        if normalize:
            layers.append(nn.BatchNorm2d(out_channels))
        #随机失活，防止过拟合
        if dropout:
            layers.append(nn.Dropout2d(dropout))
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


class UNetUp(nn.Module):
    def __init__(self, in_channels, out_channels, dropout=0.0):
        super().__init__()
        layers = [
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1),#转置卷积
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        ]
        if dropout:
            layers.append(nn.Dropout2d(dropout))
        self.model = nn.Sequential(*layers)#  *通配符，指layers所有模块

    def forward(self, x, skip_input):
        x = self.model(x)#x
        x = torch.cat((x, skip_input), 1)  # 跳跃连接
        return x


class DehazeGenerator(nn.Module):
    def __init__(self, in_channels=3, out_channels=3):#RGB图像为3通道
        super().__init__()
        # 下采样，不断压缩图片尺寸
        self.down1 = UNetDown(in_channels, 64, normalize=False)  # [64,128,128]
        self.down2 = UNetDown(64, 128)  # [128,64,64]
        self.down3 = UNetDown(128, 256)  # [256,32,32]
        self.down4 = UNetDown(256, 512, dropout=0.5)  # [512,16,16]
        self.down5 = UNetDown(512, 512, dropout=0.5)  # [512,8,8]
        self.down6 = UNetDown(512, 512, dropout=0.5)  # [512,4,4]
        self.down7 = UNetDown(512, 512, dropout=0.5)  # [512,2,2]
        self.bottleneck = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=4, padding=1),  #[512,1,1]
            nn.LeakyReLU(inplace=True),
            nn.Dropout2d(0.5)
        )
        # 上采样，还原图片
        self.up1 = UNetUp(512, 512, dropout=0.5)# [512, 1, 1] → [512, 2, 2] (跳跃连接d7)
        self.up2 = UNetUp(1024, 512, dropout=0.5) # [512+512, 2, 2] → [512, 4, 4]  (跳跃连接d6)
        self.up3 = UNetUp(1024, 512, dropout=0.5)# [512+512, 4, 4] → [512, 8, 8]  (跳跃连接d5)
        self.up4 = UNetUp(1024, 512)# [512+512, 8, 8] → [512, 16, 16] (跳跃连接d4)
        self.up5 = UNetUp(1024, 256)# [512+512, 16, 16]→ [256, 32, 32] (跳跃连接d3)
        self.up6 = UNetUp(512, 128)# [256+256, 32, 32]→ [128, 64, 64] (跳跃连接d2)
        self.up7 = UNetUp(256, 64)# [128+128, 64, 64]→ [64, 128, 128](跳跃连接d1)

        self.final = nn.Sequential(
            nn.ConvTranspose2d(128, out_channels, kernel_size=4, stride=2, padding=1),#[64+64,256,256]
            nn.Tanh()
        )

    def forward(self, x):
        d1 = self.down1(x)
        d2 = self.down2(d1)
        d3 = self.down3(d2)
        d4 = self.down4(d3)
        d5 = self.down5(d4)
        d6 = self.down6(d5)
        d7 = self.down7(d6)
        bottleneck = self.bottleneck(d7)
        u1 = self.up1(bottleneck, d7)
        u2 = self.up2(u1, d6)
        u3 = self.up3(u2, d5)
        u4 = self.up4(u3, d4)
        u5 = self.up5(u4, d3)
        u6 = self.up6(u5, d2)
        u7 = self.up7(u6, d1)
        out = self.final(u7)# [128,128,128]→ [3, 256, 256] (恢复原始尺寸)
        return out

model = DehazeGenerator().to('cuda')
optimizer = optim.Adam(model.parameters(), lr=0.0002, betas=(0.5, 0.999))
criterion_L1 = nn.L1Loss()  #适合图片与图片更高精度比较

#记录列表
train_losses = []
test_accuracies = []

#准确率计算
def calculate_psnr(img1, img2):
    mse = F.mse_loss(img1, img2)
    if mse == 0:
        return float('inf')
    return 20 * torch.log10(1.0 / torch.sqrt(mse))


#训练循环
print("开始训练")
for epoch in range(75):
    model.train()
    running_loss = 0.0

    for i, (hazy, clear) in enumerate(train_loader):
        hazy = hazy.to('cuda')
        clear = clear.to('cuda')

        optimizer.zero_grad()
        output = model(hazy)
        loss = criterion_L1(output, clear)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    # 记录平均损失
    avg_loss = running_loss / len(train_loader)
    train_losses.append(avg_loss)

    # 验证阶段
    model.eval()
    val_psnr = 0.0
    with torch.no_grad():
        for hazy, clear in test_loader:
            hazy = hazy.to('cuda')
            clear = clear.to('cuda')

            output = model(hazy)
            val_psnr += calculate_psnr(output, clear).item()
        val_psnr /= len(test_loader)
    test_accuracies.append(val_psnr)

    print(f"Epoch：{epoch + 1}, Loss:{avg_loss:.4f}, PSNR:{val_psnr:.2f} dB")
print("OK")

#可视化模型去雾效果
def visualize_results(test_loader, num_samples=3):
    model.eval()
    with torch.no_grad():
        count = 1
        #仅选取3张图片
        for i, (hazy, clear) in enumerate(test_loader):
            if i >= num_samples:
                break
            #调用模型
            hazy = hazy.to('cuda')
            output = model(hazy)
            # 反归一化
            hazy = (hazy + 1) / 2
            output = (output + 1) / 2
            clear = (clear + 1) / 2

            # 转换为numpy
            hazy_np = hazy.squeeze(0).cpu().numpy().transpose(1, 2, 0)
            output_np = output.squeeze(0).cpu().numpy().transpose(1, 2, 0)
            clear_np = clear.squeeze(0).cpu().numpy().transpose(1, 2, 0)

            # 绘制对比图
            plt.figure(figsize=(15, 5))
            plt.subplot(1, 3, 1)
            plt.imshow(hazy_np)
            plt.title("Hazy input")
            plt.axis('off')
            plt.subplot(1, 3, 2)
            plt.imshow(output_np)
            plt.title("model output")
            plt.axis('off')
            plt.subplot(1, 3, 3)
            plt.imshow(clear_np)
            plt.title("clear image")
            plt.axis('off')
            plt.savefig(f'{count}.png', bbox_inches='tight')
            plt.show()

#绘图函数
def plot_results(train_losses, test_accuracies):
    #创建1行2列的子图，整体画布尺寸为12x4英寸
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    # 绘制损失曲线
    ax1.plot(train_losses, label='Training Loss')
    #自变量名
    ax1.set_xlabel('Epoch')
    #因变量名
    ax1.set_ylabel('Loss')
    #标题
    ax1.set_title('Training Loss')
    #显示图例
    ax1.legend()
    #启用网格线
    ax1.grid(True)

    # 绘制准确率曲线
    ax2.plot(test_accuracies, label='Test Accuracy', color='orange')
    # 自变量名
    ax2.set_xlabel('Epoch')
    # 因变量名
    ax2.set_ylabel('Accuracy (dB)')
    # 标题
    ax2.set_title('Test Accuracy')
    #显示图例
    ax2.legend()
    # 启用网格线
    ax2.grid(True)
    #避免重叠
    plt.tight_layout()
    #保存图片
    fig.savefig('qwsf.png',bbox_inches='tight')
    #展示图片
    plt.show()
plot_results(train_losses,test_accuracies)
torch.save(model.state_dict(), 'F:/ComSen/U-Net.pth')