from PIL import Image
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'#将数据导入GPU
import torch
import random
from matplotlib import pyplot as plt
from torch.utils.data import  TensorDataset
from torch.utils.data import DataLoader
from torchvision import transforms
import torch.nn as nn
import torch.optim as optim
#创建路径空列表
path_empty=[]
#创建标签空列表
label_train=[]
label_test = []
#创建含所有图片tensor空列表
train_list = []
test_list = []

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),#转化为单通道图象
    transforms.ToTensor(),
    transforms.Normalize((0.137,), (0.3081,))
])

#数据库路径
path=r'D:\ComSen\comsen_recruitment_2025\dataset_1'

#遍历数据库
YU=os.walk(path)
for t in YU:
    path_empty = t[2]
print(len(path_empty))
# 打乱列表
random.shuffle(path_empty)
#取前4000张图片为训练集
train_files = path_empty[:40000]
#取前4000——6000图片为测试集
test_files = path_empty[40000:60000]

for i,img_path1 in enumerate(train_files):
    img_path = 'D:/ComSen/comsen_recruitment_2025/dataset_1/' + img_path1
    img = Image.open(img_path)              #获得图片路径
    image_train = transform(img)
    train_list.append(image_train)          #训练图片tensor
    label=img_path1[0]                      #获得标签
    label_train.append(label)               #元素为str

for i,img_path2 in enumerate(test_files):
    img_path = 'D:/ComSen/comsen_recruitment_2025/dataset_1/' + img_path2
    img = Image.open(img_path)
    image_test = transform(img)
    test_list.append(image_test)            #测试图片tensor
    label = img_path2[0]                    #获得标签
    label_test.append(label)                #元素为str

label_train = [int(label) for label in label_train]#训练图片标签元素str转为int
label_test = [int(label) for label in label_test]#训练图片标签元素str转为int

# 转换为Tensor
label_train=torch.tensor(label_train,dtype=torch.int64)#创建训练标签大tensor
label_test=torch.tensor(label_test,dtype=torch.int64)#创建测试标签大tensor
images_train = torch.stack(train_list)
images_test = torch.stack(test_list)

# 创建数据集和DataLoader
dataset_train = TensorDataset(images_train, label_train)#合并
train_loader = DataLoader(dataset_train, batch_size=64, shuffle=True)#加载数据集，每个批次（batch）包含64个样本，每次训练开始时打乱数据顺序
dataset_test = TensorDataset(images_test, label_test)
test_loader = DataLoader(dataset_test, batch_size=64, shuffle=True)

#MLP定义class Net(nn.Module):#继承nn.Module类
class Net(nn.Module):
    def __init__(self):
        super(Net,self).__init__()
        self.network = nn.Sequential(#按顺序搭建
        nn.Flatten(),#2>>1[1, 28, 28]
        nn.Linear(28*28,128),
        nn.ReLU(),#用激活函数ReLU链接输入与隐藏层
        nn.Linear(128,64),
        nn.ReLU(),#用激活函数ReLU链接输入与隐藏层
        nn.Linear(64,10), #输出10个特征
        )
    def forward(self,x):#定义前向传播
        return self.network(x)
#模型创建
model = Net()
model = model.to('cuda')
#定义损失函数
criterion = nn.CrossEntropyLoss()
#定义优化器Adam
optimizer = optim.Adam(model.parameters(),lr=0.0009)
# 初始化记录列表
train_losses = []
test_accuracies = []
#开始训练
print('开始训练')
for epoch in range(100):
    model.train()
    running_loss = 0.0
    for batch_idx, (data, target) in enumerate(train_loader):#data为数据，target为标签
        #移入GPU
        data, target = data.to('cuda'), target.to('cuda')
        #梯度请零，不清零会导致梯度错误累加，使优化方向混乱
        optimizer.zero_grad()
        #模型前向计算预测值
        output = model(data)
        #计算预测值与目标的差距
        loss = criterion(output, target)
        #反向传播
        loss.backward()
        #更新参数
        optimizer.step()
        running_loss += loss.item()

    # 记录平均损失
    avg_loss = running_loss / len(train_loader)
    train_losses.append(avg_loss)#绘图用

    # 测试阶段
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():#不计算梯度
        for data, target in test_loader:
            data, target = data.to('cuda'), target.to('cuda')
            #模型前向计算预测值
            output = model(data)
            #output.data=[64,10],’_‘概率，predicted索引
            _, predicted = torch.max(output.data, 1)
            #print(output.data)
            #print(predicted)
            total += target.size(0)
            correct += (predicted == target).sum().item()#item将loss(0维向量)变为float，使之可计算
    accuracy = 100 * correct / total
    test_accuracies.append(accuracy)#绘图用

    print(f'Epoch: {epoch}, Loss: {avg_loss:.4f}, Accuracy: {accuracy:.4f}%')


def plot_results(train_losses, test_accuracies):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    # 绘制损失曲线
    ax1.plot(train_losses, label='Training Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training Loss')
    ax1.legend()
    ax1.grid(True)

    # 绘制准确率曲线
    ax2.plot(test_accuracies, label='Test Accuracy', color='orange')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Test Accuracy')
    ax2.legend()
    ax2.grid(True)
    plt.tight_layout()
    fig.savefig('MLP.png',bbox_inches='tight')
    plt.show()
plot_results(train_losses, test_accuracies)

