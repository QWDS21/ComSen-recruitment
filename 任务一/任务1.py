import torch
import os
from PIL import Image
import time
import matplotlib.pyplot as plt
import random
x = torch.ones(2,3,requires_grad=True)#创建2维矩阵
print('x:\n',x)
print('x.size:\n',x.size())
y = x+4                               #矩阵加法
print("y = x+4:\n", y)
z = x-2                               #矩阵减法
print("z = x-2:\n", z)
def matrix_operation(x,y,z):
    element_multiplication = y * z    #矩阵的逐数乘法
    print("矩阵的逐数乘法:\n", element_multiplication)

    transpose_x =x.T                 #矩阵的转置
    print("x矩阵的转置:\n", transpose_x)
    return 1
def matrix_sum(z):
    #矩阵的求和，生成标量
    SUM = torch.sum(z)
    print("SUM:\n", SUM)
    #矩阵的求和，行
    line_sum = torch.sum(z, dim=0)
    print("矩阵的求和，行:\n", line_sum)
    #矩阵的求和，列
    column_sum = torch.sum(z, dim=1)
    print("矩阵的求和，列:\n", column_sum)
    return 1
def matrix_mean(y):
    #矩阵的平均值
    Y_mean = torch.mean(y.float())
    print('矩阵的平均值:\n', Y_mean)
    return 1
def matrix_max(y):
    #矩阵元素的最大值
    Y_max = y.max()
    print("矩阵元素的最大值:\n", Y_max)
    return 1
print("即将输出矩阵运算\n")
time.sleep(5)
matrix_operation(x,y,z)
print('即将输出元素求和\n')
time.sleep(5)
matrix_sum(z)
print('即将输出均值\n')
time.sleep(5)
matrix_mean(y)
print('即将输出y中最大值\n')
time.sleep(5)
matrix_max(y)
time.sleep(5)

#自动求导(autograd)
def autograd_1(x):
    y=x+10
    z=y*y
    out=z.mean()
    out.backward()
    print('输出X(标量)的梯度1（偏导数）：\n',x.grad)
def autograd_2(x):
    node_1=x+3
    node_2=node_1*node_1*3
    node_2+=4
    node_2.backward(gradient=torch.ones_like(node_2))
    print('输出X(矩阵)的梯度2（偏导数）：\n',x.grad)
autograd_1(x)
time.sleep(5)
autograd_2(x)


#加载一个小批量的MNIST数据
print('即将显示图象')
list_empty=[]
path=r'D:\ComSen\comsen_recruitment_2025\dataset_1'
YU=os.walk(path)
for t in YU:
    list_empty = t[2]
list_path=random.sample(list_empty,10)
for i,img_path1 in enumerate(list_path):
    img_path = 'D:/ComSen/comsen_recruitment_2025/dataset_1/' + img_path1
    img = Image.open(img_path)
    plt.imshow(img)
    plt.show()
    time.sleep(1)
print('结束')

