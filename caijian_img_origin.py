import cv2
import numpy as np
import os

import os
import random
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
import torch.optim as optim
from PIL import Image
import pandas as pd
from sklearn.model_selection import train_test_split
import torchvision.models as models
import torch.nn.functional as F
import shutil

# 设置种子以确保可复现
torch.manual_seed(24)
torch.cuda.manual_seed_all(24)  # 如果使用多个 GPU

# 检查是否有可用的 GPU
if torch.cuda.is_available():
    device = torch.device("cuda")
    print("Using GPU:", torch.cuda.get_device_name(0))
else:
    device = torch.device("cpu")
    print("Using CPU")

# mean = [0.4217, 0.3918, 0.3586]
# std = [0.2562, 0.2450, 0.2364]
mean = [0.485, 0.456, 0.406]  # RGB
std = [0.229, 0.224, 0.225]  # 来正则化


def load_and_preprocess_image(image_path, target_size=(256, 256), crop_size=(224, 224)):
    # print(image_path)
    image = Image.open(image_path).convert('RGB')
    image = image.resize(target_size, Image.LANCZOS)
    transform_c = transforms.RandomCrop(crop_size)
    image = transform_c(image)
    image = transforms.ToTensor()(image)
    transform_n = transforms.Normalize(mean, std)
    image = transform_n(image)
    return image


class Mymodel_resnet_back(nn.Module):
    def __init__(self, num_classes):
        super(Mymodel_resnet_back, self).__init__()
        self.net1 = models.resnet50(pretrained=False)
        self.fc1 = nn.Linear(1000, 512)
        self.batch1 = nn.BatchNorm1d(512)
        self.dropout1 = nn.Dropout()
        self.fc2 = nn.Linear(512, num_classes)

    def forward(self, image):
        image_out = self.net1(image)
        output = self.fc1(image_out)
        output = F.relu(self.batch1(output))
        output = self.dropout1(output)
        output = self.fc2(output)
        return output


def test_model(net, image_path):
    image = load_and_preprocess_image(image_path).unsqueeze(0).to(device)
    net.eval()
    with torch.no_grad():
        output = net(image)
    # 获取预测的类别
    _, predicted_class = torch.max(output, 1)
    return predicted_class.item()


# if __name__ == '__main__':
#     folder_path_origin = r'D:\code\method2\extract_circular\test_after'
#     save_folder_origin = r"D:\code\method2\extract_circular\test_after_res"
#     for folder_name in os.listdir(folder_path_origin):
#         folder_path = os.path.join(folder_path_origin, folder_name)
#         # folder_path = "D:/File/new_yaocai/light_adjust_test/yaotong/new_origin/"
#         for filename in os.listdir(folder_path):
#             if filename.endswith(('.png', '.jpg', '.jpeg', '.gif', '.bmp')):
#                 img_path = os.path.join(folder_path, filename)
#                 print(img_path)
#                 img_name = filename.split('.')[0]
#                 # 读取图像
#                 print(img_path)
#                 img = cv2.imread(img_path)
#                 h, w = img.shape[:2]
#                 if h < 100 or w < 100:
#                     continue
#                 # 初始化SLIC超像素
#                 slic = cv2.ximgproc.createSuperpixelSLIC(img, region_size=100, ruler=20.0)
#                 slic.iterate(100)
#                 save_folder = os.path.join(save_folder_origin, folder_name)
#                 # save_folder = "D:/File/new_yaocai/light_adjust_test/yaotong/new_origin_res/" + img_name
#                 print(save_folder)
#                 if not os.path.exists(save_folder):
#                     os.makedirs(save_folder)
#                 save_folder_new_del = os.path.join(save_folder, 'del')
#                 os.makedirs(save_folder_new_del, exist_ok=True)
#                 # 获取超像素标签和数量
#                 label_slic = slic.getLabels()
#                 number_slic = slic.getNumberOfSuperpixels()
#                 print('label:', label_slic)
#                 print('number:', number_slic)
#                 # 遍历每个超像素块
#                 for i in range(number_slic):
#                     # 创建一个掩码，将当前超像素的区域设为1，其他区域为0
#                     mask = np.zeros(label_slic.shape, dtype=np.uint8)
#                     mask[label_slic == i] = 255  # 对应超像素区域设置为白色
#                     # 使用掩码提取该超像素区域
#                     # superpixel = cv2.bitwise_and(img, img, mask=mask)
#                     # cv2.imwrite(save_folder + "origi/superpixel_" + str(i) + ".jpg", superpixel)  # 保存为文件
#                     # 获取当前超像素的外接矩形
#                     x, y, w, h = cv2.boundingRect(mask)  # x, y 是矩形左上角坐标，w, h 是宽高
#                     # 根据外接矩形从图像中裁剪出矩形区域
#                     cropped_img = img[y:y + h, x:x + w]
#                     # 显示或保存每个超像素的矩形区域
#                     save_img_path = save_folder + "/" + img_name + "_superpixel_" + str(i) + ".jpg"
#                     cv2.imwrite(save_img_path, cropped_img)  # 保存为文件
#                     is_delete = test_model(save_img_path)
#                     if is_delete == 0:
#                         del_name = os.path.join(save_folder_new_del, img_name + "_superpixel_" + str(i) + ".jpg")
#                         shutil.move(save_img_path, del_name)
