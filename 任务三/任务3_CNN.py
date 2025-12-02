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
        label = torch.tensor(self.label, dtype=torch.float)
        #将图片与标签返回
        return img, label

# 创建数据集实例
airplane_dataset = LabelDataset(path=r'D:\ComSen\comsen_recruitment_2025\dataset_2\airplane',label=0, transform=transform)
automobile_dataset = LabelDataset(path=r'D:\ComSen\comsen_recruitment_2025\dataset_2\automobile',label=1, transform=transform)
bird_dataset = LabelDataset(path=r'D:\ComSen\comsen_recruitment_2025\dataset_2\bird',label=2, transform=transform)
cat_dataset = LabelDataset(path=r'D:\ComSen\comsen_recruitment_2025\dataset_2\cat',label=3,transform=transform)
deer_dateset = LabelDataset(path=r'D:\ComSen\comsen_recruitment_2025\dataset_2\deer',label=4,transform=transform)
dog_dataset = LabelDataset(path=r'D:\ComSen\comsen_recruitment_2025\dataset_2\dog',label=5,transform=transform)
frog_dataset = LabelDataset(path=r'D:\ComSen\comsen_recruitment_2025\dataset_2\frog',label=6,transform=transform)
horse_dataset = LabelDataset(path=r'D:\ComSen\comsen_recruitment_2025\dataset_2\horse',label=7,transform=transform)
ship_dataset = LabelDataset(path=r'D:\ComSen\comsen_recruitment_2025\dataset_2\ship',label=8,transform=transform)
truck_dateset = LabelDataset(path=r'D:\ComSen\comsen_recruitment_2025\dataset_2\truck',label=9,transform=transform)
combined_dataset = ConcatDataset([airplane_dataset,automobile_dataset,bird_dataset,cat_dataset,deer_dateset,dog_dataset,frog_dataset,ship_dataset,truck_dateset,horse_dataset])
#划分训练集与测试集
train_dataset, test_dataset = random_split(combined_dataset, [40000, 10000])
# 创建数据加载器
train_dataloader = DataLoader(train_dataset, batch_size=64, shuffle=True)#tensor=[64,1,32,32]
test_dataloader = DataLoader(test_dataset, batch_size=64, shuffle=True)
class EnhancedCNN(nn.Module):#继承nn.Module
    def __init__(self):
        super().__init__()#调用父类构造函数
        #卷积块1
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),#输入1，输出32
            nn.BatchNorm2d(32), #2D批归一化
            nn.ReLU(),
            nn.MaxPool2d(2, 2)  #池化,尺寸减半，从32*32到16*16
        )
        #卷积块2
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),#输入32，输出64
            nn.BatchNorm2d(64),  #批归一化
            nn.ReLU(),
            nn.MaxPool2d(2, 2)  #池化,尺寸减半，从16*16到8*8
        )

        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),  ##输入64，输出128,增加更多特征
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)  #池化,8x8 → 4x4
        )

        #全连接层输入尺寸：128*4*4=2048
        #全连接层只接受2维输入,特征与批次
        self.fc_block = nn.Sequential(
            nn.Linear(128 * 4 * 4, 512),                              #输入层
            nn.BatchNorm1d(512),                                      #全连接层的批归一化，输入形状 (N, 256)
            nn.ReLU(),                                                #正向传播：输入≤0,输出0；输入>0,保留原值
            nn.Dropout(0.5),                                          #增加dropout比例

            nn.Linear(512, 256),                 #隐藏层
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(256, 10)                   #输出层
        )
    def forward(self, x):
        x = self.block1(x)                                            #通过卷积块1锁前向传播
        x = self.block2(x)                                            #通过卷积块2锁前向传播
        x = self.block3(x)                                            #通过卷积块3锁前向传播

        # 展平特征
        x = x.flatten(1)
        return self.fc_block(x)#将特征传入全连接层


model = EnhancedCNN().cuda()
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
        # 移入GPU
        data = data.to('cuda')
        target = target.to('cuda')
        #梯度请零
        optimizer.zero_grad()
        #预测
        output = model(data)
        #计算损失
        loss = criterion(output, target)
        #反向传播
        loss.backward()
        #更新参数
        optimizer.step()
        running_loss += loss.item()

    avg_loss = running_loss / len(train_dataloader)
    train_losses.append(avg_loss)
    # 测试阶段
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data, target in test_dataloader:
            # 移入GPU
            data = data.to('cuda')
            target = target.to('cuda')
            # 模型前向计算预测值,即预测
            output = model(data)
            _, predicted = torch.max(output.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()#item将loss(0维向量)变为float，使之可计算
    accuracy = 100 * correct / total
    test_accuracies.append(accuracy)

    print(f'Epoch: {epoch}, Loss: {avg_loss:.4f}, Accuracy: {accuracy:.2f}%')

def plot_results(train_losses, test_accuracies):
    # 创建1行2列的子图，整体画布尺寸为12x4英寸
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    # 绘制损失曲线
    ax1.plot(train_losses, label='Training Loss')
    # 自变量名
    ax1.set_xlabel('Epoch')
    # 因变量名
    ax1.set_ylabel('Loss')
    # 损失曲线标题
    ax1.set_title('Training Loss')
    # 显示图例
    ax1.legend()
    # 启用网格线
    ax1.grid(True)

    # 绘制准确率曲线
    ax2.plot(test_accuracies, label='Test Accuracy', color='orange')
    # 自变量名
    ax2.set_xlabel('Epoch')
    # 因变量名
    ax2.set_ylabel('Accuracy (%)')
    # 准确率曲线标题
    ax2.set_title('Test Accuracy')
    # 显示图例
    ax2.legend()
    # 启用网格线
    ax2.grid(True)
    # 避免重叠
    plt.tight_layout()
    # 保存图片
    fig.savefig('Enhanced_CNN.png',bbox_inches='tight')
    # 展示图片
    plt.show()
plot_results(train_losses, test_accuracies)
