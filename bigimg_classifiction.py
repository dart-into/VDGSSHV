import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
import torch.optim as optim
from PIL import Image
import pandas as pd
from sklearn.model_selection import train_test_split
import torchvision.models as models
from swin import SwinTransformer
import torch.nn.functional as F
import csv
import os

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

torch.manual_seed(24)
torch.cuda.manual_seed_all(24)  # 如果使用多个 GPU


# 自定义数据集
class CustomDataset(Dataset):
    def __init__(self, data, transform=None):
        self.data = data
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        image_path = row[0]
        label = row[-1]
        image = load_and_preprocess_image(image_path)
        return image, label, image_path


mean = [0.485, 0.456, 0.406]  # RGB
std = [0.229, 0.224, 0.225]  # 来正则化


def load_and_preprocess_image(image_path, target_size=(224, 224), crop_size=(224, 224)):
    # print(image_path)
    image = Image.open(image_path).convert('RGB')
    image = image.resize(target_size, Image.LANCZOS)
    # transform_c = transforms.RandomCrop(crop_size)
    # image = transform_c(image)
    image = transforms.ToTensor()(image)
    transform_n = transforms.Normalize(mean, std)
    image = transform_n(image)
    return image


class Mymodel_resnet(nn.Module):
    def __init__(self, num_classes):
        super(Mymodel_resnet, self).__init__()
        # self.net1 = models.resnet50(pretrained=False)
        # self.net1 = models.densenet169(pretrained=False)
        self.net1 = models.efficientnet_b1(pretrained=False)  # efficientnet_b1_model_all_new10kind2_1.pt
        # self.net1 = models.googlenet(pretrained=False, aux_logits=False)
        # self.net1 = models.vgg16(pretrained=False)
        # self.net1 = SwinTransformer(patch_size=4, window_size=7, embed_dim=96, depths=[2, 2, 18, 2], num_heads=[3, 6, 12, 24])  # swin_model_all_new10kind_9.pt
        # checkpoint = torch.load('./models/swin_small_patch4_window7_224_22kto1k.pth')
        # self.net1.load_state_dict(checkpoint['model'])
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


def big_img_classification(model, image_path):
    yao_kind_name = {0: "陈皮", 1: "当归", 2: "丹参", 3: "麸白芍", 4: "麸炒白术", 5: "茯苓", 6: "黄芪", 7: "生地黄", 8: "温山药",
                     9: "薏苡仁"}
    model.eval()
    # 逐图像预测
    with torch.no_grad():
        img = load_and_preprocess_image(image_path)
        img = img.unsqueeze(0).to(device)  # [1,3,224,224]
        img_name = os.path.basename(image_path)
        output = model(img)
        prob = F.softmax(output, dim=1).cpu().numpy().flatten()  # 概率
        pred_id = int(prob.argmax())
        pred_name = yao_kind_name[pred_id]
        # 写入一行
        row = [img_name, pred_name] + prob.tolist()
        print(f"  {img_name} --> Pred: {pred_name} --> Prob: {prob}")
    return row


def big_img_classification_mul(model, image_paths, batch_size=64):
    model.eval()
    rows = []
    yao_kind_name = {0: "陈皮", 1: "当归", 2: "丹参", 3: "麸白芍", 4: "麸炒白术", 5: "茯苓", 6: "黄芪", 7: "生地黄", 8: "温山药",
                     9: "薏苡仁"}
    with torch.no_grad():
        for i in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[i:i + batch_size]

            imgs, names = [], []
            for p in batch_paths:
                imgs.append(load_and_preprocess_image(p))
                names.append(os.path.basename(p))

            imgs = torch.stack(imgs).to(device)

            with torch.cuda.amp.autocast():
                outputs = model(imgs)

            probs = F.softmax(outputs, dim=1).cpu().numpy()

            for j, name in enumerate(names):
                rows.append([name, yao_kind_name[int(probs[j].argmax())], *probs[j]])
                print(f"{name} --> Pred: {yao_kind_name[int(probs[j].argmax())]}--> Prob: {probs[j]}")

    return rows


if __name__ == '__main__':

    root_folder = 'D:/code/method2/extract_circular/test_after_res'
    # 加载模型
    model = Mymodel_resnet(num_classes=6).to(device)
    model_path = './models/densenet_model_all_new10kind_4.pt'
    model.load_state_dict(torch.load(model_path, map_location=device))
    # 遍历 root_folder 下的所有子文件夹
    for subfolder in os.listdir(root_folder):
        subfolder_path = os.path.join(root_folder, subfolder)

        # 跳过非文件夹
        if not os.path.isdir(subfolder_path):
            continue

        print(f"Processing folder: {subfolder_path}")

        # 收集图像文件
        image_files = [
            f for f in os.listdir(subfolder_path)
            if f.lower().endswith(('jpg', 'jpeg', 'png', 'bmp'))
        ]

        # 每个子文件夹一个 CSV
        csv_save_path = os.path.join(
            subfolder_path,
            f"{subfolder}_pred_results.csv"
        )

        # 打开 CSV
        with open(csv_save_path, 'w', newline='', encoding='gbk') as file:
            writer = csv.writer(file)

            # CSV 头
            header = ['Image Name', 'Pred Label'] + [f"Prob_Class_{i}" for i in range(6)]
            writer.writerow(header)

            # 逐图像预测
            with torch.no_grad():
                for img_name in image_files:
                    img_path = os.path.join(subfolder_path, img_name)
                    row = big_img_classification(model, img_path)
                    writer.writerow(row)

        print(f"Saved CSV: {csv_save_path}\n")

    print("All done.")
