import torch
from PIL import Image
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
from matplotlib import pyplot as plt
from torch.utils.data import Dataset, DataLoader, ConcatDataset, random_split
from torchvision import transforms
import torch.nn as nn
import torch.optim as optim
# 定义图像转换
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),  # 转化为1通道图象
    transforms.ToTensor(),
    transforms.Normalize((0.137,), (0.3081,))#预处理，归一化，防梯度消失
])
#各物体标签如下
#airplane                    0
#automobile                  1
#bird                        2
#cat                         3
#deer                        4
#dog                         5
#frog                        6
#horse                       7
#ship                        8
#truck                       9

#图片与标签提取类，继承Dataset类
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
        # 创建对应的标签张量
        label = torch.tensor(self.label, dtype=torch.long)
        #将图片与标签返回
        return img, label

# 创建数据集实例
airplane_dataset = LabelDataset(path='D:/project/dataset_2/airplane',label=0, transform=transform)
automobile_dataset = LabelDataset(path='D:/project/dataset_2/automobile',label=1, transform=transform)
bird_dataset = LabelDataset(path='D:/project/dataset_2/bird',label=2, transform=transform)
cat_dataset = LabelDataset(path='D:/project/dataset_2/cat',label=3,transform=transform)
deer_dateset = LabelDataset(path='D:/project/dataset_2/deer',label=4,transform=transform)
dog_dataset = LabelDataset(path='D:/project/dataset_2/dog',label=5,transform=transform)
frog_dataset = LabelDataset(path='D:/project/dataset_2/frog',label=6,transform=transform)
horse_dataset = LabelDataset(path='D:/project/dataset_2/horse',label=7,transform=transform)
ship_dataset = LabelDataset(path='D:/project/dataset_2/ship',label=8,transform=transform)
truck_dateset = LabelDataset(path='D:/project/dataset_2/truck',label=9,transform=transform)
combined_dataset = ConcatDataset([airplane_dataset,automobile_dataset,bird_dataset,cat_dataset,deer_dateset,dog_dataset,frog_dataset,ship_dataset,truck_dateset,horse_dataset])
#划分训练集与测试集
train_dataset, test_dataset = random_split(combined_dataset, [40000, 10000])
# 创建数据加载器
train_dataloader = DataLoader(train_dataset, batch_size=64, shuffle=True)#tensor=[64,1,32,32]
test_dataloader = DataLoader(test_dataset, batch_size=64, shuffle=True)


#残差块类，继承nn.Module类
class BasicBlock(nn.Module):
    expansion = 1  # 输出通道数倍率,不扩展通道数
    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super().__init__()
        # 第一层卷积：3x3卷积 + BN2d + ReLU()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        # 第二层卷积：3x3卷积 + BN2d
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        #下采样模块（用于匹配维度
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        # 保存原始输入作为残差连接
        identity = x
        #激活第一层卷积
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        #激活第二层卷积
        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity  # 残差连接
        out = self.relu(out)

        return out


# ResNet模型
class ResNet(nn.Module):
    def __init__(self, block, layers, num_classes=10):
        super(ResNet, self).__init__()
        self.in_channels = 64 # 初始通道数，因self.conv1输出为64，该值必须与conv1的输出通道一致，因为下一层（layer1）将以该值作为输入

        # 第一层预处理卷积（输入为 32*32）
        self.conv1 = nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1, bias=False)  # 修改输入通道为1
        self.bn1 = nn.BatchNorm2d(64)                                    #批归一化（out_channels=64）
        self.relu = nn.ReLU(inplace=True)                                #直接修改输入张量,减少内存占用
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=1, padding=1)  #池化

        # 四个残差层
        self.layer1 = self._make_layer(block, 64, layers[0], stride=1) #不降采样[64,64,32,32]
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)# 降采样[64,128,16,16]
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)# 降采样[64,256,8,8]
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)# 降采样[64,512,4,4]

        # 全局平均池化,Linear4通道数为512，展平为512维向量，每个通道保留一个特征值
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        # 全连接分类层,(num_classes)类输出概率
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        # 初始化权重
        # 遍历所有子模块
        for m in self.modules():
            # 卷积层初始化
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            # 归一化层初始化
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.zeros_(m.bias)

    def _make_layer(self, block, out_channels, blocks, stride=1):
        downsample = None
        if stride != 1 or self.in_channels != out_channels * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_channels, out_channels * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels * block.expansion),
            )

        layers = []
        layers.append(block(self.in_channels, out_channels, stride, downsample))
        self.in_channels = out_channels * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.in_channels, out_channels))

        return nn.Sequential(*layers)
    def forward(self, x):
        #处理卷积层激活
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        #四个残差层激活
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        #全局平均池化
        x = self.avgpool(x)
        #降维
        x = torch.flatten(x, 1)
        #全连接分类层激活
        x = self.fc(x)

        return x


# 构建 ResNet-34（共34层：1+2*(3+4+6+3)=33卷积层 + 1 conv1）
def resnet34(num_classes=10):
    return ResNet(BasicBlock, [3, 4, 6, 3], num_classes=num_classes)
model = resnet34(num_classes=10).cuda()

# 优化器选择Adam
optimizer = optim.Adam(model.parameters(),lr=0.001, weight_decay=1e-4)  # L2正则化

#交叉熵损失
criterion = nn.CrossEntropyLoss()

#记录列表
train_losses = []
test_accuracies = []

# 训练循环（加入验证阶段）
for epoch in range(50):#Data过50次
    model.train()
    running_loss = 0.0#损失初始为0
    for batch_idx, (data, target) in enumerate(train_dataloader):
        #移入GPU
        data = data.to('cuda')
        target = target.to('cuda')
        #梯度请零
        optimizer.zero_grad()
        #预测
        output = model(data)
        #计算预测值与目标的差距
        loss = criterion(output, target)
        #反向传播
        loss.backward()
        #更新参数
        optimizer.step()
        running_loss += loss.item()
    #记录平均损失
    avg_loss = running_loss / len(train_dataloader)
    # 绘图用
    train_losses.append(avg_loss)
    #测试模型
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():#不计算梯度
        for data, target in test_dataloader:
            #移入GPU
            data = data.to('cuda')
            target = target.to('cuda')
            #模型前向计算预测值,即预测
            output = model(data)
            _, predicted = torch.max(output.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()#item将loss(0维向量)变为float，使之可计算
    accuracy = 100 * correct / total
    test_accuracies.append(accuracy)#绘图用
    print(f'Epoch: {epoch}, Loss: {avg_loss:.4f}, Accuracy: {accuracy:.2f}%')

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
    ax2.set_ylabel('Accuracy (%)')
    # 标题
    ax2.set_title('Test Accuracy')
    #显示图例
    ax2.legend()
    # 启用网格线
    ax2.grid(True)
    #避免重叠
    plt.tight_layout()
    #保存图片
    fig.savefig('ResNet.png',bbox_inches='tight')
    #展示图片
    plt.show()
plot_results(train_losses, test_accuracies)

#保存模型
torch.save(model.state_dict(), 'F:/ComSen/ResNet.pth')

#加载模型代码!!!
#model = ResNet(num_classes=10).cuda()
#model.load_state_dict(torch.load('F:/ComSen/ResNet.pth'))
#model.eval()gngg