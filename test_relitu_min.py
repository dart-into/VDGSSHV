import os

import torch
import torchvision.models as models
from torchvision import transforms
from PIL import Image
import cv2
import numpy as np
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image
import torch.nn.functional as F
import matplotlib.pyplot as plt


def _best_window_original(region, window_size=70):
    """
    原始 70×70 滑窗扫描（保留原实现）。
    fast_scan=False 时使用；fast_scan=True 时也作为极端情况的回退。
    """
    rh, rw = region.shape[:2]
    best_sum = float('inf')
    best_x = 0
    best_y = 0
    # 如果区域比窗口小，直接用该区域中心
    if rh < window_size or rw < window_size:
        cy = rh // 2
        cx = rw // 2
        best_x, best_y = cx, cy
    else:
        # 滑动窗口扫描
        for y in range(0, rh - window_size + 1):
            for x in range(0, rw - window_size + 1):
                window = region[y:y + window_size, x:x + window_size]
                window_sum = np.sum(window)

                if window_sum < best_sum:
                    best_sum = window_sum
                    best_x = x + window_size // 2  # 窗口中心
                    best_y = y + window_size // 2
    return best_x, best_y


def _best_window_boxfilter(region, window_size=70, max_candidates=50000):
    """
    cv2.boxFilter 版快速滑窗：
    boxFilter 求局部窗口和 -> 取候选 -> 用原 np.sum 精确重算候选。
    返回 (best_x, best_y)；候选过多时返回 None，由调用方回退原扫描。
    """
    rh, rw = region.shape[:2]
    if rh < window_size or rw < window_size:
        return rw // 2, rh // 2

    # boxFilter 输出 S[cy, cx] = 以 (cy, cx) 为中心的 window_size×window_size 窗口和
    region_c = np.ascontiguousarray(region, dtype=np.float32)
    sums = cv2.boxFilter(
        region_c,
        ddepth=cv2.CV_64F,
        ksize=(window_size, window_size),
        normalize=False,
        borderType=cv2.BORDER_CONSTANT
    )
    hal = window_size // 2
    # 只保留完整落在区域内的窗口中心：cy ∈ [hal, rh-hal], cx ∈ [hal, rw-hal]
    valid = sums[hal:rh - hal + 1, hal:rw - hal + 1]
    min_approx = float(valid.min())
    tol = max(1e-6, 1e-4 * max(1.0, abs(min_approx)))
    iy, ix = np.where(valid <= min_approx + tol)
    if len(iy) > max_candidates:
        return None

    best_sum = float('inf')
    best_x = 0
    best_y = 0
    # 行优先顺序与原扫描一致；窗口中心 (cy, cx) 对应 top-left (cy-hal, cx-hal)
    for iy_i, ix_i in zip(iy.tolist(), ix.tolist()):
        cy = iy_i + hal
        cx = ix_i + hal
        y0 = cy - hal
        x0 = cx - hal
        window_sum = np.sum(region[y0:y0 + window_size, x0:x0 + window_size])
        if window_sum < best_sum:
            best_sum = window_sum
            best_x = cx
            best_y = cy
    return best_x, best_y


def circular_relitu(img_path, save_dir, fast_scan=False, scan_mode=None):
    """
    scan_mode 支持两种滑窗方法：
      "original"  : 原始 70×70 双层扫描（fast_scan=False 时的默认）
      "boxfilter" : cv2.boxFilter 求局部和 + 原 np.sum 精确重算（fast_scan=True 时的默认）
    scan_mode=None 时按 fast_scan 兼容旧调用。
    """
    if scan_mode is None:
        scan_mode = "boxfilter" if fast_scan else "original"
    if scan_mode not in ("original", "boxfilter"):
        raise ValueError("scan_mode 必须是 'original' | 'boxfilter'")

    # 1. 读取原图，并裁剪掉最下面的部分
    orig_img = cv2.imread(img_path)  # BGR
    img_name = os.path.basename(img_path)
    img_name = img_name.split('.')[0]
    h, w = orig_img.shape[:2]
    x1, y1 = 0, 0  # 左上角坐标
    x2, y2 = w, h  # 右下角坐标
    orig_img = orig_img[y1:y2, x1:x2]
    orig_h, orig_w = orig_img.shape[:2]

    # 转为 PIL 供 preprocess 用
    pil_img = Image.fromarray(cv2.cvtColor(orig_img, cv2.COLOR_BGR2RGB))
    # 2. 预处理（CNN 输入要求）
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    input_tensor = preprocess(pil_img).unsqueeze(0)

    # 3. DenseNet169 模型
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.densenet169(pretrained=True).to(device)
    model.eval()
    target_layer = model.features.denseblock1

    # 4. 推理
    input_tensor = input_tensor.to(device)
    output = model(input_tensor)
    predicted_class = torch.argmax(output[0]).item()

    # 5. 计算 Grad-CAM (224x224)
    cam = GradCAM(model=model, target_layers=[target_layer])
    targets = [ClassifierOutputTarget(predicted_class)]

    grayscale_cam = cam(
        input_tensor=input_tensor,
        targets=targets,
        eigen_smooth=True,
    )[0]  # [224,224]

    # 6. PyTorch 上采样回原图大小
    cam_tensor = torch.tensor(grayscale_cam).unsqueeze(0).unsqueeze(0)
    cam_resized = F.interpolate(
        cam_tensor,
        size=(orig_h, orig_w),
        mode='bilinear',
        align_corners=False
    )[0, 0].numpy()

    # 7. 生成热力叠加图
    orig_rgb = cv2.cvtColor(orig_img, cv2.COLOR_BGR2RGB) / 255.0
    cam_image = show_cam_on_image(orig_rgb, cam_resized, use_rgb=True)
    cam_path_save = os.path.join(save_dir, 'relitu_origin.png')
    Image.fromarray(cam_image).save(cam_path_save)
    cam_draw = cam_image.copy()
    # 在 heatmap 上绘制分区虚线
    mid_h = orig_h // 2
    mid_w = orig_w // 2

    # 虚线参数
    line_color = (255, 255, 255)  # 白色
    line_thickness = 2
    dash_len = 20  # 每段虚线长度

    # 画水平虚线（y = mid_h）
    x = 0
    while x < orig_w:
        cv2.line(
            cam_draw,
            (x, mid_h), (min(x + dash_len, orig_w), mid_h),
            line_color, line_thickness
        )
        x += dash_len * 2  # 空一段形成虚线效果
    # 画垂直虚线（x = mid_w）
    y = 0
    while y < orig_h:
        cv2.line(
            cam_draw,
            (mid_w, y), (mid_w, min(y + dash_len, orig_h)),
            line_color, line_thickness
        )
        y += dash_len * 2

    # 8. 按照水平+垂直划分为 4 个区域
    mid_h = orig_h // 2
    mid_w = orig_w // 2
    regions = {
        "TL": cam_resized[:mid_h, :mid_w],  # 左上
        "TR": cam_resized[:mid_h, mid_w:],  # 右上
        "BL": cam_resized[mid_h:, :mid_w],  # 左下
        "BR": cam_resized[mid_h:, mid_w:],  # 右下
    }

    window_size = 70  # 扫描窗口大小
    min_points = []

    # 9. 扫描每个区域：找热力总值最大的 70×70 窗口
    for key, region in regions.items():
        if scan_mode == "original":
            best_x, best_y = _best_window_original(region, window_size)
        else:  # "boxfilter"
            fast_result = _best_window_boxfilter(region, window_size)
            if fast_result is None:
                # 极端平坦区域候选过多：回退原始扫描，保证结果正确
                best_x, best_y = _best_window_original(region, window_size)
            else:
                best_x, best_y = fast_result

        # ---- 坐标映射回整张图 ----
        if key in ["BL", "BR"]:
            best_y += mid_h
        if key in ["TR", "BR"]:
            best_x += mid_w
        min_points.append((best_x, best_y))
        # 在图上画出窗口中心点（橙色）
        cv2.circle(cam_draw, (best_x, best_y), 10, (255, 0, 0), -1)

    # 10. 计算 4 个区域窗口中心点 的平均中心
    pts = np.array(min_points)
    cx, cy = np.mean(pts[:, 0]), np.mean(pts[:, 1])
    cx, cy = int(cx), int(cy)

    # 画中心点（绿色）
    cv2.circle(cam_draw, (cx, cy), 12, (0, 255, 0), -1)

    # 11. 保存结果图
    save_path = os.path.join(save_dir, img_name + '_relitu.png')
    Image.fromarray(cam_draw).save(save_path)
    print("4个区域最高点:", min_points)
    print("中心点坐标:", (cx, cy))
    print("Saved:", save_path)
    plt.close()

    # 12. 以中心点为圆心截取原图上的最大圆
    # 原图宽高：orig_w, orig_h
    # 中心点：cx, cy

    # 半径 = 中心点到四边的最短距离
    radius = min(cx, orig_w - cx, cy, orig_h - cy)
    radius = int(radius)

    # 创建一个遮罩 mask
    mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
    cv2.circle(mask, (cx, cy), radius, 255, -1)  # 白色圆形区域

    # 将原图转成 RGB
    orig_rgb_img = cv2.cvtColor(orig_img, cv2.COLOR_BGR2RGB)

    # 使用 mask 截取最大圆区域
    circular_crop = cv2.bitwise_and(orig_rgb_img, orig_rgb_img, mask=mask)

    # 只截取圆形最小外接矩形区域（减少文件大小）
    x1, y1 = cx - radius, cy - radius
    x2, y2 = cx + radius, cy + radius
    circular_crop = circular_crop[y1:y2, x1:x2]

    # 保存圆形裁剪结果
    circle_save_path = os.path.join(save_dir, img_name + '_circle.png')
    Image.fromarray(circular_crop).save(circle_save_path)
    print("最大圆半径:", radius)
    print("圆形裁剪图已保存:", circle_save_path)
    return cx, cy, radius


if __name__ == '__main__':
    test_img_folder = "./sift_test_new_old/chenpi/chenpi_383185"
    for filename in os.listdir(test_img_folder):
        image_path = os.path.join(test_img_folder, filename)
        file_base_name = filename.split('.')[0]
        save_folder = os.path.join(test_img_folder, file_base_name)
        os.makedirs(save_folder, exist_ok=True)
        if filename.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp')):
            circular_relitu(image_path, save_folder)

