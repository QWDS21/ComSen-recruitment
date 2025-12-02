from PIL import Image
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
import torch
from matplotlib import pyplot as plt
from torch.utils.data import Dataset, DataLoader, ConcatDataset, random_split
from torchvision import transforms
import torch.nn as nn
from torch.nn.init import trunc_normal_
import numpy as np


#图像转化，变为1通道，减少训练参数
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),  # 转化为1通道图象
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))#预处理，归一化，防梯度消失
])


#图像与标签提取类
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
        labels = torch.tensor(self.label, dtype=torch.long)
        #将图片返回
        return img, labels


#实例化
airplane_dataset = LabelDataset(path='D:/python project/dataset_2/airplane',label=0, transform=transform)
automobile_dataset = LabelDataset(path='D:/python project/dataset_2/automobile',label=1, transform=transform)
bird_dataset = LabelDataset(path='D:/python project/dataset_2/bird',label=2, transform=transform)
cat_dataset = LabelDataset(path='D:/python project/dataset_2/cat',label=3,transform=transform)
deer_dataset = LabelDataset(path='D:/python project/dataset_2/deer',label=4,transform=transform)
dog_dataset = LabelDataset(path='D:/python project/dataset_2/dog',label=5,transform=transform)
frog_dataset = LabelDataset(path='D:/python project/dataset_2/frog',label=6,transform=transform)
horse_dataset = LabelDataset(path='D:/python project/dataset_2/horse',label=7,transform=transform)
ship_dataset = LabelDataset(path='D:/python project/dataset_2/ship',label=8,transform=transform)
truck_dataset = LabelDataset(path='D:/python project/dataset_2/truck',label=9,transform=transform)
combined_dataset = ConcatDataset([airplane_dataset,automobile_dataset,bird_dataset,cat_dataset,deer_dataset,dog_dataset,frog_dataset,ship_dataset,truck_dataset,horse_dataset])

#划分训练集与测试集
train_dataset, test_dataset = random_split(combined_dataset, [40000, 10000])

#分块加贴可学习的位置编码类
class PatchEmbed(nn.Module):
    def __init__(self, img_size=32,patch_size=16,in_chans=1, embed_dim=768,):
        super().__init__()
        self.patch_size = patch_size
        self.img_size = img_size
        self.in_chans = in_chans
        self.embed_dim = embed_dim

        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        #归一化方式
        self.norm = nn.LayerNorm(embed_dim)
        num_patches = (img_size // patch_size) ** 2     # 计算patch数量
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

    def forward(self, x):
        x = self.proj(x)
        # 展平，[1，768，4]
        x = x.flatten(2)
        # 转置，[1，4，768]，[batch_size, sequence_length, feature_dim]
        x = x.transpose(1, 2)
        #正则化
        x = self.norm(x)
        #拼接标签
        cls_tokens = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)  # [B, num_patches + 1, embed_dim]
        x = x + self.pos_embed  # 广播机制自动对齐
        return x


#训练与测试集加载，bath_size由1变为64
train_dataloader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_dataloader = DataLoader(test_dataset, batch_size=64, shuffle=True)


#多头注意力机制
class Attention(nn.Module):
    #dim为输入特征维度，heads为注意力头数量，qkv_bias为是否在QKV线性变换中添加偏置，qk_scale为缩放因子，att_drop_ratio为注意力权重dropout率，proj_drop_ratio为输出投影dropout率
    def __init__(self, dim=768, heads=8,qkv_bias = False,qk_scale=None,att_drop_ratio=0,proj_drop_ratio=0):
        super().__init__()
        self.heads = heads
        #计算每个头的特征维度（dim）
        head_dim = dim // heads
        #如果qk_scale!=None则使用，否则自动计算
        self.scale = qk_scale or head_dim ** -0.5#防止点积结果过大导致softmax梯度消失
        #同时生成查询(Query)、键(Key)、值(Value)三个矩阵
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        #注意力权重dropout率,默认为0
        self.attn_drop = nn.Dropout(att_drop_ratio)
        self.proj = nn.Linear(dim, dim)
        #输出投影dropout率，默认为0
        self.proj_drop = nn.Dropout(proj_drop_ratio)
    def forward(self, x):
            B, N, C = x.shape
            #3对应Q/K/V，heads是多头数，C//heads是每个头的维度，permute调整维度顺序--(3, B, heads, N, C//heads)
            qkv = self.qkv(x).reshape(B, N, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
            # 每个形状都是 (B, heads, N, C//heads)
            q, k, v = qkv[0], qkv[1], qkv[2]
            #矩阵乘法，转置后的K(B, heads, C//heads, N)，Q(B, heads, N, C//heads)
            attn = (q @ k.transpose(-2, -1)) * self.scale
            # 归一化
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            #V(B, heads, N, C//heads)
            x = (attn @ v).transpose(1, 2).reshape(B, N, C)
            x = self.proj(x)
            x = self.proj_drop(x)
            return x


#MLP定义
class MLP(nn.Module):
    def __init__(self,in_features=768,out_features=None,hidden_feature=None,act_layer=torch.nn.GELU,dropout=0):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_feature or in_features
        #输入或隐藏层1
        self.fc1 = nn.Linear(in_features, hidden_features)
        #激活函数GELU（高斯误差线性单元），在 Transformer 中广泛使用
        self.act = act_layer()
        #隐藏层2
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.dropout = nn.Dropout(dropout)

    def forward(self,x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x


#变换器编码块
class Block(nn.Module):
    def __init__(self, dim=768, heads=8, mlp_ratio=4.0, qkv_bias=False, qk_scale=None,
                 att_drop_ratio=0., proj_drop_ratio=0., drop_path_ratio=0.):
        super().__init__()
        #归一化，稳定训练过程，提升收敛速度。
        self.norm1 = nn.LayerNorm(dim)
        #调用注意力模块
        self.attn = Attention(dim, heads, qkv_bias, qk_scale, att_drop_ratio=0, proj_drop_ratio=0)
        #归一化
        self.norm2 = nn.LayerNorm(dim)

        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = MLP(in_features=dim, hidden_feature=mlp_hidden_dim, act_layer=nn.GELU, dropout=proj_drop_ratio)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


#VIT主架构
class VisionTransformer(nn.Module):
    def __init__(self,
                 img_size=32,  # 输入图像大小
                 patch_size=16,  # 每个patch的尺寸，即卷积核尺寸
                 in_chans=1,  # 输入通道数（灰度图为1）
                 num_classes=10,  # 分类类别数
                 embed_dim=768,  # 嵌入维度（特征维度）
                 depth=3,  # Transformer block层数
                 heads=8,  # 注意力头数
                 mlp_ratio=4.0,  # MLP隐藏层扩展比例
                 qkv_bias=True,  # 是否使用qkv偏置
                 drop_rate=0.,  # Dropout rate
                 attn_drop_rate=0.,  # 注意力权重dropout率
                 drop_path_rate=0.  #
                 ):
        super().__init__()
        # 图像分块与嵌入
        self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, embed_dim)

        # Dropout
        self.pos_drop = nn.Dropout(p=drop_rate)

        # 构建Transformer编码器
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # 分层递增DropPath概率
        self.blocks = nn.Sequential(*[
            Block(dim=embed_dim, heads=heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias,
                  att_drop_ratio=attn_drop_rate, proj_drop_ratio=drop_rate, drop_path_ratio=dpr[i])
            for i in range(depth)
        ])

        # 最终分类头
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

        # 权重初始化
        self.apply(self._init_weights)
    def _init_weights(self, m):
        #如果m是全连接层
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            #如果卷积层偏置不为0，归零
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        #如果m是归一化层
        elif isinstance(m, nn.LayerNorm):
            #偏置归零
            nn.init.constant_(m.bias, 0)
            #权重归1
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x):
        # 分块嵌入 + cls token + 位置编码
        x = self.patch_embed(x)
        x = self.pos_drop(x)

        # 经过所有Transformer blocks
        x = self.blocks(x)

        # 取[cls] token并归一化后分类
        x = self.norm(x[:, 0])
        x = self.head(x)
        return x


model = VisionTransformer().to('cuda')
#交叉熵损失
criterion = nn.CrossEntropyLoss()
# 优化器选择AdamW(适合VIT，可使用更低lr)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.0002, weight_decay=0.05)

#记录列表
train_losses = []
test_accuracies = []
predicted_list = []
truth_list = []


# 训练循环（加入验证阶段）
print('开始训练')
for epoch in range(25):
    running_loss = 0.0
    for data, labels in train_dataloader:
        # 移入GPU
        data, labels = data.to('cuda'), labels.to('cuda')
        # 梯度请零
        optimizer.zero_grad()
        # 预测
        outputs = model(data)
        # 计算预测值与目标的差距
        loss = criterion(outputs, labels)
        # 反向传播
        loss.backward()
        # 更新参数
        optimizer.step()
        running_loss += loss.item()
    # 记录平均损失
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
            correct += (predicted == target).sum().item()  # item将loss(0维向量)变为float，使之可计算
            predicted_list.append(predicted.cpu().numpy())
            truth_list.append(target.cpu().numpy())
    accuracy = 100 * correct / total
    test_accuracies.append(accuracy)
    print(f'Epoch: {epoch + 1}, Loss: {avg_loss:.4f}, Accuracy: {accuracy:.2f}%')


#绘损失率与准确率曲线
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
    fig.savefig('VIT.png', bbox_inches='tight')
    # 展示图片
    plt.show()


#绘混淆矩阵（问AI的）
def matrix(predicted_list, truth_list):
    preds = np.concatenate(predicted_list)
    truths = np.concatenate(truth_list)
    num_classes = 10
    confusion_matrix = np.zeros((num_classes, num_classes), dtype=int)#记录矩阵
    for t, p in zip(truths, preds):#以zip函数构建（预测，真实）的元祖
        confusion_matrix[t][p] += 1

    # Step 3: 绘制热力图
    plt.figure(figsize=(8, 6))
    plt.imshow(confusion_matrix, cmap='Blues')

    # 添加颜色条
    cbar = plt.colorbar()
    cbar.set_label('Predicted Count', rotation=270, labelpad=20)

    # 设置坐标轴
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')

    # 添加刻度标签
    classes = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']
    plt.xticks(np.arange(num_classes), classes, rotation=45)
    plt.yticks(np.arange(num_classes), classes)

    # 在每个格子里写上数值
    for i in range(num_classes):#列
        for j in range(num_classes):#行
            plt.text(j, i, str(confusion_matrix[i][j]),
                     ha="center", va="center",           #水平居中对齐，垂直居中对齐
                     color="black" if confusion_matrix[i][j] < np.max(confusion_matrix) / 2 else "white")

    # 自动调整布局
    plt.tight_layout()

    # 保存并显示
    plt.savefig('confusion_matrix_manual.png', dpi=150, bbox_inches='tight')
    plt.show()


#绘概率矩阵（由上改编的）
def probability_motrix(predicted_list, truth_list):
    preds = np.concatenate(predicted_list)
    truths = np.concatenate(truth_list)
    num_classes = 10
    confusion_matrix = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(truths, preds):
        confusion_matrix[t][p] += 1
    SUM = np.sum(confusion_matrix)
    confusion_matrix = confusion_matrix / SUM

    # Step 3: 绘制热力图
    plt.figure(figsize=(12, 9))
    plt.imshow(confusion_matrix, cmap='Blues')

    # 添加颜色条
    cbar = plt.colorbar()
    cbar.set_label('Predicted Count', rotation=270, labelpad=20)

    # 设置坐标轴
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')

    # 添加刻度标签
    classes = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']
    plt.xticks(np.arange(num_classes), classes, rotation=45)
    plt.yticks(np.arange(num_classes), classes)

    # 在每个格子里写上数值
    for i in range(num_classes):  # 列
        for j in range(num_classes):  # 行
            plt.text(j, i, str(confusion_matrix[i][j]),
                     ha="center", va="center",  # 水平居中对齐，垂直居中对齐
                     color="black" if confusion_matrix[i][j] < np.max(confusion_matrix) / 2 else "white")
    # 自动调整布局
    plt.tight_layout()

    # 保存并显示
    plt.savefig('probability_matrix_manual.png', dpi=150, bbox_inches='tight')
    plt.show()


#可视化调用
matrix(predicted_list, truth_list)
probability_motrix(predicted_list, truth_list)
plot_results(train_losses, test_accuracies)

#模型保存
cho = input('是否保存模型? (y/n): ')
if cho == 'y':
    torch.save(model.state_dict(), 'F:/ComSen/VIT.pth')
else:
    pass

print('结束')
