import argparse
import csv
import math
import os
import shutil
import sys
import time
import traceback
from collections import Counter
from datetime import datetime
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch

import matplotlib
matplotlib.use("Agg")

from skimage.filters import sobel
from skimage.metrics import mean_squared_error, peak_signal_noise_ratio
from sklearn.decomposition import PCA

import test_relitu_min as _relitu_module
from test_relitu_min import circular_relitu
from caijian_img_origin import test_model, Mymodel_resnet_back
from bigimg_classifiction import big_img_classification, Mymodel_resnet, big_img_classification_mul


# =====================================================================
# 配置
# =====================================================================
OUTPUT_ROOT = "time_deal"
DEFAULT_CSVS = ["image_test.csv"]
CLASSIFIER_WEIGHTS = "./models/efficientnet/efficientnet_b1_model_all_new10kind2_1.pt"
BACKGROUND_WEIGHTS = "./models/resnet50_best_10.pt"

KEYS = {"huangqi": "黄芪", "fuling": "茯苓", "fuchaobaizhu": "麸炒白术", "yiyiren": "薏苡仁",
        "danggui": "当归", "fubaishao": "麸白芍", "wenshanyao": "温山药", "danshen": "丹参", "shengdihuang": "生地黄",
        "chenpi": "陈皮"}

KEYS_NAME = ["陈皮", "当归", "丹参", "麸白芍", "麸炒白术", "茯苓", "黄芪", "生地黄", "温山药", "薏苡仁"]


# =====================================================================
# 运行环境适配 / 预热 / DenseNet169 缓存
# =====================================================================

_PIL_FONT_CANDIDATES = [
    "C:/Windows/Fonts/msyh.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]


def _load_pil_font(size=40):
    """按平台顺序查找可用字体；Windows 行为与原来一致，Linux 自动使用 CJK 字体。"""
    from PIL import ImageFont
    for font_path in _PIL_FONT_CANDIDATES:
        if os.path.isfile(font_path):
            try:
                return ImageFont.truetype(font_path, size)
            except OSError:
                continue
    return ImageFont.load_default()


def _normalize_path_str(path):
    """Linux 下把 CSV 中的 Windows 反斜杠路径转为 /；Windows 下保持原样。"""
    if not isinstance(path, str):
        return path
    if os.sep == "/":
        return path.strip().replace("\\", "/")
    return path


def _normalize_row(row):
    """返回路径规范化后的行副本（处理 img1_path / img2_path）。"""
    normalized = dict(row)
    for key in ("img1_path", "img2_path"):
        if key in normalized:
            normalized[key] = _normalize_path_str(normalized[key])
    return normalized


_ORIG_DENSENET169 = _relitu_module.models.densenet169
_DENSENET169_CACHE = {}
_MODEL_CACHE_INSTALLED = False


def _cached_densenet169(*args, **kwargs):
    key = (args, tuple(sorted(kwargs.items())))
    if key not in _DENSENET169_CACHE:
        print("[CACHE] 首次加载 DenseNet169 权重（之后复用）...", flush=True)
        _DENSENET169_CACHE[key] = _ORIG_DENSENET169(*args, **kwargs)
    return _DENSENET169_CACHE[key]


def install_model_cache(enabled=True):
    """开启/关闭 DenseNet169 缓存（仅影响模型加载方式，不改变推理结果）。"""
    global _MODEL_CACHE_INSTALLED
    if enabled and not _MODEL_CACHE_INSTALLED:
        _relitu_module.models.densenet169 = _cached_densenet169
        _MODEL_CACHE_INSTALLED = True
        print("[CACHE] DenseNet169 模型缓存已启用")
    elif not enabled and _MODEL_CACHE_INSTALLED:
        _relitu_module.models.densenet169 = _ORIG_DENSENET169
        _MODEL_CACHE_INSTALLED = False
        print("[CACHE] DenseNet169 模型缓存已关闭")


# =====================================================================
# 模块1：配准
# =====================================================================

# -------------------------
# 基础指标计算函数
# -------------------------

def compute_overlap(img1, img2):
    """计算 IoU / Overlap"""
    mask1 = img1 > 0
    mask2 = img2 > 0
    inter = np.logical_and(mask1, mask2).sum()
    union = np.logical_or(mask1, mask2).sum()
    return inter / union if union != 0 else 0


def compute_grad_error(img1, img2):
    """计算梯度误差"""
    grad1 = np.sqrt(cv2.Sobel(img1, cv2.CV_32F, 1, 0, 3) ** 2 +
                    cv2.Sobel(img1, cv2.CV_32F, 0, 1, 3) ** 2)
    grad2 = np.sqrt(cv2.Sobel(img2, cv2.CV_32F, 1, 0, 3) ** 2 +
                    cv2.Sobel(img2, cv2.CV_32F, 0, 1, 3) ** 2)
    return np.mean(np.abs(grad1 - grad2))


def compute_mi(img1, img2, bins=64):
    """互信息"""
    hist_2d, _, _ = np.histogram2d(img1.ravel(), img2.ravel(), bins=bins)
    # Normalize histogram
    pxy = hist_2d / np.sum(hist_2d)
    px = np.sum(pxy, axis=1)
    py = np.sum(pxy, axis=0)
    px_py = px[:, None] * py[None, :]
    non_zero = pxy > 0
    mi = np.sum(pxy[non_zero] * np.log(pxy[non_zero] / px_py[non_zero]))
    return mi


def compute_edge_iou(img1, img2):
    """边缘 IoU"""
    edge1 = sobel(img1)
    edge2 = sobel(img2)
    mask1 = edge1 > 0.05
    mask2 = edge2 > 0.05
    inter = np.logical_and(mask1, mask2).sum()
    union = np.logical_or(mask1, mask2).sum()
    return inter / union if union != 0 else 0


def compute_rmse(img1, img2):
    """RMSE"""
    mse = mean_squared_error(img1, img2)
    return np.sqrt(mse)


def compute_psnr(img1, img2):
    """PSNR"""
    return peak_signal_noise_ratio(img1, img2, data_range=255)


# -------------------------
# 配准评价函数
# -------------------------

def evaluate_registration(img1, img2, reproj_error=None, bbox: tuple = None):
    """
    评价配准效果

    参数：
    - img1: 参考图
    - img2: 配准图
    - reproj_error: 重投影误差，可选
    - bbox: 裁剪区域 [x_min, x_max, y_min, y_max] 可选
    """
    # ROI裁剪
    if bbox is not None:
        x_min, x_max, y_min, y_max = bbox
        img1 = img1[y_min:y_max, x_min:x_max]
        img2 = img2[y_min:y_max, x_min:x_max]

    # 灰度化
    if len(img1.shape) == 3:
        gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    else:
        gray1 = img1.copy()
    if len(img2.shape) == 3:
        gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    else:
        gray2 = img2.copy()

    # 尺寸对齐
    h, w = min(gray1.shape[0], gray2.shape[0]), min(gray1.shape[1], gray2.shape[1])
    gray1 = gray1[:h, :w]
    gray2 = gray2[:h, :w]

    # ----------------指标计算----------------
    overlap = compute_overlap(gray1, gray2)
    grad_error = compute_grad_error(gray1, gray2)
    mi = compute_mi(gray1, gray2)
    edge_iou = compute_edge_iou(gray1, gray2)
    rmse = compute_rmse(gray1, gray2)
    psnr = compute_psnr(gray1, gray2)

    return {
        "Overlap": float(overlap),
        "GradError": float(grad_error),
        "MI": float(mi),
        "EdgeIoU": float(edge_iou),
        "RMSE": float(rmse),
        "PSNR": float(psnr),
        "ReprojError": reproj_error if reproj_error is not None else 999
    }


class ImageRegistration:
    """
    基于Dense SIFT + Region描述符 + PCA的图像配准模块

    配准方向: img2 → img1 (将img2变换对齐到img1)
    """

    def __init__(
            self,
            sift_step: int = 1,
            region_size: int = 3,
            pca_variance_ratio: float = 0.95,
            ratio_test: float = 0.75,
            ransac_reproj_threshold: float = 3.0,
            ransac_max_iters: int = 2000,
            ransac_confidence: float = 0.99,
            min_matches: int = 10
    ):
        """
        初始化配准器

        Args:
            sift_step: Dense SIFT采样步长(像素)，越小特征点越密集
            region_size: 区域大小(NxN个SIFT点),用于聚合局部特征
            pca_variance_ratio: PCA信息保留比例 (0-1),如0.95表示保留95%的方差信息
            ratio_test: Lowe's ratio test阈值,越小匹配越严格
            ransac_reproj_threshold: RANSAC重投影误差阈值(像素)
            ransac_max_iters: RANSAC最大迭代次数
            ransac_confidence: RANSAC置信度
            min_matches: 最小匹配点数阈值,少于此值则配准失败
        """
        self.sift_step = sift_step
        self.region_size = region_size
        self.pca_variance_ratio = pca_variance_ratio
        self.ratio_test = ratio_test
        self.ransac_reproj_threshold = ransac_reproj_threshold
        self.ransac_max_iters = ransac_max_iters
        self.ransac_confidence = ransac_confidence
        self.min_matches = min_matches
        self.pca = None

    def _root_sift(self, des: np.ndarray) -> np.ndarray:
        """RootSIFT归一化"""
        des /= (des.sum(axis=1, keepdims=True) + 1e-7)
        return np.sqrt(des)

    def _extract_dense_sift(self, img: np.ndarray) -> Tuple[list, np.ndarray]:
        """提取Dense SIFT特征"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        sift = cv2.SIFT_create()
        kp = [cv2.KeyPoint(x, y, self.sift_step)
              for y in range(0, gray.shape[0], self.sift_step)
              for x in range(0, gray.shape[1], self.sift_step)]
        kp, des = sift.compute(gray, kp)
        des = self._root_sift(des)
        return kp, des

    def _collect_region_blocks(
            self,
            des: np.ndarray,
            h: int,
            w: int
    ) -> np.ndarray:
        """收集区域块特征用于PCA训练"""
        grid_h, grid_w = h // self.sift_step, w // self.sift_step
        des_map = des.reshape(grid_h, grid_w, -1)
        blocks = []
        for y in range(0, grid_h - self.region_size + 1, self.region_size):
            for x in range(0, grid_w - self.region_size + 1, self.region_size):
                block = des_map[y:y + self.region_size, x:x + self.region_size]
                vec = block.reshape(-1)
                blocks.append(vec)
        return np.array(blocks)

    def _region_descriptor(
            self,
            des: np.ndarray,
            h: int,
            w: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """生成区域描述符 拼接后PCA降维"""
        grid_h, grid_w = h // self.sift_step, w // self.sift_step
        des_map = des.reshape(grid_h, grid_w, -1)
        blocks, positions = [], []
        for y in range(0, grid_h - self.region_size + 1, self.region_size):
            for x in range(0, grid_w - self.region_size + 1, self.region_size):
                block = des_map[y:y + self.region_size, x:x + self.region_size]
                vec = block.reshape(-1)
                blocks.append(vec)
                # 区域中心坐标
                positions.append((
                    x * self.sift_step + self.region_size * self.sift_step // 2,
                    y * self.sift_step + self.region_size * self.sift_step // 2
                ))
        blocks_pca = self.pca.transform(np.array(blocks))
        return np.array(positions), blocks_pca

    def _flann_match(
            self,
            desc1: np.ndarray,
            desc2: np.ndarray
    ) -> Tuple[list, int]:
        """FLANN匹配 + Ratio Test"""
        desc1 = np.ascontiguousarray(desc1, dtype=np.float32)
        desc2 = np.ascontiguousarray(desc2, dtype=np.float32)
        desc1 = np.nan_to_num(desc1)
        desc2 = np.nan_to_num(desc2)

        index_params = dict(algorithm=1, trees=5)
        search_params = dict(checks=50)
        flann = cv2.FlannBasedMatcher(index_params, search_params)
        matches_knn = flann.knnMatch(desc1, desc2, k=2)

        good = []
        for pair in matches_knn:
            if len(pair) < 2:
                continue
            m, n = pair
            if m.distance < self.ratio_test * n.distance:
                good.append(m)

        return good, len(matches_knn)

    def train_pca(
            self,
            img1: np.ndarray,
            img2: np.ndarray,
            max_samples: int = 5000
    ) -> None:
        """
        训练PCA模型

        Args:
            img1: 图像1 (BGR格式)，配准目标
            img2: 图像2 (BGR格式)，将被变换
            max_samples: PCA训练最大样本数，避免内存溢出
        """
        h1, w1 = img1.shape[:2]
        h2, w2 = img2.shape[:2]

        # 提取Dense SIFT
        _, des1 = self._extract_dense_sift(img1)
        _, des2 = self._extract_dense_sift(img2)

        # 收集区域块
        blocks1 = self._collect_region_blocks(des1, h1, w1)
        blocks2 = self._collect_region_blocks(des2, h2, w2)

        # 维度对齐
        if blocks1.shape[1] != blocks2.shape[1]:
            common_dim = min(blocks1.shape[1], blocks2.shape[1])
            blocks1 = blocks1[:, :common_dim]
            blocks2 = blocks2[:, :common_dim]

        all_blocks = np.vstack([blocks1, blocks2])

        # 随机采样
        if len(all_blocks) > max_samples:
            idx = np.random.choice(len(all_blocks), max_samples, replace=False)
            sample_blocks = all_blocks[idx]
        else:
            sample_blocks = all_blocks

        # 训练PCA（根据方差保留比例自动确定维度）
        self.pca = PCA(n_components=self.pca_variance_ratio, whiten=True, random_state=42)
        self.pca.fit(sample_blocks)

    def register(
            self,
            img1: np.ndarray,  # 参考图像（配准目标）
            img2: np.ndarray,  # 待配准图像，将变换到 img1
            return_aligned: bool = True,
            return_overlay: bool = False,
            overlay_alpha: float = 0.5
    ) -> Dict:
        """
        配准主函数 将img2变换对齐到img1

        Args:
            img1: 目标图像 (BGR格式)，配准目标
            img2: 源图像 (BGR格式)，将被变换到 img1
            return_aligned: 是否返回配准后的图像
            return_overlay: 是否返回叠加图
            overlay_alpha: 叠加图透明度 (0-1)

        Returns:
            result: 字典，包含以下字段：
                - success (bool): 配准是否成功
                - transform_matrix (np.ndarray): 2x3仿射变换矩阵，若失败则为None
                - aligned_img (np.ndarray): 配准后的图像 (仅当return_aligned=True且成功时)
                - overlay_img (np.ndarray): 叠加图 (仅当return_overlay=True且成功时)
                - num_matches (int): 匹配点总数
                - num_inliers (int): 内点数量
                - inlier_ratio (float): 内点比例
                - mean_reproj_error (float): 平均重投影误差（像素）
                - scale (float): 缩放因子
                - rotation_deg (float): 旋转角度（度）
                - translation (tuple): 平移量 (tx, ty)（像素）
                - failure_reason (str): 失败原因（仅当success=False时）
        """
        if self.pca is None:
            raise RuntimeError("请先调用 train_pca() 训练PCA模型")

        # img1 为目标，img2 为待配准
        h1, w1 = img1.shape[:2]
        h2, w2 = img2.shape[:2]

        # 提取特征
        _, des1 = self._extract_dense_sift(img1)
        _, des2 = self._extract_dense_sift(img2)

        # 生成区域描述符
        pts1, desc_region1 = self._region_descriptor(des1, h1, w1)  # img1
        pts2, desc_region2 = self._region_descriptor(des2, h2, w2)  # img2

        # 匹配：为了得到 img2 -> img1 的变换，
        # 我们希望 FLANN 的 query 来自 img2，train 来自 img1
        good, total_matches = self._flann_match(desc_region2, desc_region1)
        match_ratio = len(good) / min(len(desc_region1), len(desc_region2))
        num_feat1 = len(desc_region1)
        num_feat2 = len(desc_region2)
        result = {
            "success": False,
            "transform_matrix": None,
            "num_matches": len(good),
            "num_inliers": 0,
            "inlier_ratio": 0.0,
            "mean_reproj_error": 0.0,
            "scale": 0.0,
            "rotation_deg": 0.0,
            "translation": (0.0, 0.0),
            "failure_reason": None,
            "match_ratio": match_ratio,
            "inlier_feature_ratio": 0.0,
            "num_features_img1": num_feat1,
            "num_features_img2": num_feat2,
            "match_features": len(good)
        }

        # 检查匹配点数是否足够
        # if len(good) < self.min_matches:
        #     result["failure_reason"] = f"匹配点数不足：{len(good)} < {self.min_matches}"
        #     return result

        # RANSAC估计仿射变换（将img2变换到img1）
        if len(good) >= 4:
            # src_pts: img2 (moving)
            # dst_pts: img1 (fixed)
            src_pts = np.float32([pts2[m.queryIdx] for m in good])  # img2 的点
            dst_pts = np.float32([pts1[m.trainIdx] for m in good])  # img1 的点

            M, inlier_mask = cv2.estimateAffinePartial2D(
                src_pts.reshape(-1, 1, 2),
                dst_pts.reshape(-1, 1, 2),
                method=cv2.RANSAC,
                ransacReprojThreshold=self.ransac_reproj_threshold,
                maxIters=self.ransac_max_iters,
                confidence=self.ransac_confidence
            )

            if M is not None:
                # 计算内点统计
                inlier_count = int(np.sum(inlier_mask))
                inlier_ratio = inlier_count / len(good)
                inlier_feature_ratio = inlier_count / min(num_feat1, num_feat2)
                result["inlier_feature_ratio"] = inlier_feature_ratio
                result["inlier_ratio"] = inlier_ratio
                if inlier_count < self.min_matches:
                    result["failure_reason"] = f"匹配点数不足：{inlier_count} < {self.min_matches}"
                    print("失败")
                    return result
                # 计算变换参数
                scale = np.sqrt(M[0, 0] ** 2 + M[0, 1] ** 2)
                rotation_deg = np.arctan2(M[1, 0], M[0, 0]) * 180 / np.pi
                translation = (float(M[0, 2]), float(M[1, 2]))

                # 计算重投影误差
                ones = np.ones((src_pts.shape[0], 1), dtype=np.float32)
                pred_pts = np.hstack([src_pts, ones]) @ M.T
                residuals = np.linalg.norm(pred_pts - dst_pts, axis=1)
                inlier_residuals = residuals[inlier_mask.ravel() == 1]
                mean_reproj_error = float(np.mean(inlier_residuals)) if len(inlier_residuals) > 0 else 0.0

                result.update({
                    "success": True,
                    "transform_matrix": M,
                    "num_inliers": inlier_count,
                    "inlier_ratio": inlier_ratio,
                    "mean_reproj_error": mean_reproj_error,
                    "scale": scale,
                    "rotation_deg": rotation_deg,
                    "translation": translation
                })

                # 可选：生成配准图像（将img2变换到img1）
                if return_aligned:
                    aligned = cv2.warpAffine(img2, M, (w1, h1))
                    result["aligned_img"] = aligned
                    h2, w2 = img2.shape[:2]
                    # 原图四角点
                    pts = np.float32([[0, 0], [w2, 0], [w2, h2], [0, h2]])
                    # 扩展为齐次坐标
                    ones = np.ones((4, 1))
                    pts_homo = np.hstack([pts, ones])  # (x,y,1)
                    # 计算变换后的坐标
                    rotated_pts = (M @ pts_homo.T).T  # shape: (4,2)
                    rotated_pts = rotated_pts.astype(np.int32)
                    xs = rotated_pts[:, 0]
                    ys = rotated_pts[:, 1]
                    # 排序
                    xs_sorted = np.sort(xs)
                    ys_sorted = np.sort(ys)
                    # 取中间两个值（索引 1 和 2）
                    x1, x2 = xs_sorted[1], xs_sorted[2]
                    y1, y2 = ys_sorted[1], ys_sorted[2]
                    # 用中间值生成新的四个点
                    new_pts = np.array([
                        [x1, y1],
                        [x2, y1],
                        [x2, y2],
                        [x1, y2]
                    ], dtype=np.int32)
                    # 将 < 0 的值设为 0
                    new_pts[new_pts < 0] = 0
                    print("新的四个点：")
                    h, w = aligned.shape[:2]
                    x_min = max(new_pts[:, 0].min(), 0)
                    y_min = max(new_pts[:, 1].min(), 0)
                    x_max = min(new_pts[:, 0].max(), w)
                    y_max = min(new_pts[:, 1].max(), h)
                    bbox = [x_min, x_max, y_min, y_max]
                    result["crop_bbox"] = bbox

                    cropped = aligned[y_min:y_max, x_min:x_max]
                    result["cropped_img"] = cropped

                    # 可选：生成叠加图
                    if return_overlay:
                        overlay = cv2.addWeighted(img1, overlay_alpha, aligned, 1 - overlay_alpha, 0)
                        result["overlay_img"] = overlay
            else:
                result["failure_reason"] = "RANSAC估计变换矩阵失败"
        else:
            result["failure_reason"] = f"匹配点数不足4个进行RANSAC：{len(good)}"

        return result


def extract_circle_roi(img, center, radius, pad=5):
    """
    从图像中裁剪圆形 ROI，并将圆外区域置零

    Returns:
        roi_img: 裁剪后的 ROI
        offset: (x_offset, y_offset) ROI 在原图中的左上角
    """
    cx, cy = center
    r = int(radius + pad)

    h, w = img.shape[:2]
    x1 = max(int(cx - r), 0)
    y1 = max(int(cy - r), 0)
    x2 = min(int(cx + r), w)
    y2 = min(int(cy + r), h)

    roi = img[y1:y2, x1:x2].copy()

    # 构造圆形 mask
    mask = np.zeros(roi.shape[:2], dtype=np.uint8)
    cv2.circle(
        mask,
        (int(cx - x1), int(cy - y1)),
        int(radius),
        255,
        -1
    )

    roi[mask == 0] = 0
    return roi, (x1, y1)


def affine_2x3_to_3x3(M):
    """OpenCV 2x3 仿射矩阵 → 3x3 齐次矩阵"""
    M3 = np.eye(3, dtype=np.float32)
    M3[:2, :] = M
    return M3


def affine_3x3_to_2x3(M):
    """3x3 齐次矩阵 → OpenCV 2x3 仿射矩阵"""
    return M[:2, :]


def recover_global_affine(M_roi, offset1, offset2, scale):
    """
    将 ROI 坐标系下的仿射矩阵还原为整图坐标系

    roi2 --(scale)--> roi2_scaled --(M_roi)--> roi1
    roi1 --(offset1)--> img1
    img2 --(offset2)--> roi2
    """

    # --- 1. 全部转成 3x3 齐次矩阵 ---

    M_roi_3 = affine_2x3_to_3x3(M_roi)

    S = np.array([
        [scale, 0, 0],
        [0, scale, 0],
        [0, 0, 1]
    ], dtype=np.float32)

    T1 = np.array([
        [1, 0, offset1[0]],
        [0, 1, offset1[1]],
        [0, 0, 1]
    ], dtype=np.float32)

    T2 = np.array([
        [1, 0, -offset2[0]],
        [0, 1, -offset2[1]],
        [0, 0, 1]
    ], dtype=np.float32)

    # --- 2. 正确的矩阵连乘 ---
    M_global_3 = T1 @ M_roi_3 @ S @ T2

    # --- 3. 转回 OpenCV 的 2x3 ---
    M_global = affine_3x3_to_2x3(M_global_3)

    return M_global


def register_images_with_circle(
        img1: np.ndarray,
        img2: np.ndarray,
        circle1: tuple,  # (cx1, cy1, r1)
        circle2: tuple,  # (cx2, cy2, r2)
        **kwargs
) -> Dict:
    """
    基于圆形 ROI 的图像配准（img2 → img1）
    """

    cx1, cy1, r1 = circle1
    cx2, cy2, r2 = circle2

    # 1. 裁剪圆形 ROI
    roi1, off1 = extract_circle_roi(img1, (cx1, cy1), r1)
    roi2, off2 = extract_circle_roi(img2, (cx2, cy2), r2)

    # 2. 半径归一化（解决圆大小不同）
    scale = r1 / r2
    roi2_scaled = cv2.resize(
        roi2,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_LINEAR
    )

    # 3. 创建配准器（复用你的参数）
    registrator = ImageRegistration(
        sift_step=kwargs.get("sift_step", 1),
        region_size=kwargs.get("region_size", 3),
        pca_variance_ratio=kwargs.get("pca_variance_ratio", 0.95),
        ratio_test=kwargs.get("ratio_test", 0.75),
        ransac_reproj_threshold=kwargs.get("ransac_reproj_threshold", 3.0),
        ransac_max_iters=kwargs.get("ransac_max_iters", 2000),
        ransac_confidence=kwargs.get("ransac_confidence", 0.99),
        min_matches=kwargs.get("min_matches", 44)
    )

    # 4. PCA 训练 + 配准（仅在 ROI 上）
    registrator.train_pca(roi1, roi2_scaled,
                          max_samples=kwargs.get("pca_max_samples", 5000))

    result = registrator.register(
        img1=roi1,
        img2=roi2_scaled,
        return_aligned=False
    )

    if not result["success"]:
        return result

    # 5. ROI 仿射 → 全图仿射
    M_global = recover_global_affine(
        result["transform_matrix"],
        off1,
        off2,
        scale
    )

    result["transform_matrix"] = M_global

    # 6. 生成整图配准结果
    aligned = cv2.warpAffine(
        img2,
        M_global,
        (img1.shape[1], img1.shape[0])
    )
    result["aligned_img"] = aligned
    (cx2_new, cy2_new), r2_new = transform_circle((cx2, cy2), r2, M_global)
    bbox = circle_to_bbox((cx2_new, cy2_new), r2_new, aligned)
    result["crop_bbox"] = bbox
    [x_min, x_max, y_min, y_max] = bbox
    cropped = aligned[y_min:y_max, x_min:x_max]
    result["cropped_img"] = cropped
    cropped2 = img1[y_min:y_max, x_min:x_max]
    result["cropped_img2"] = cropped2

    if registrator.pca is not None:
        result['pca_components'] = registrator.pca.n_components_

    return result


def transform_circle(center, radius, M):
    """
    用仿射矩阵 M 映射圆心和半径（img2 → img1）
    """
    cx, cy = center
    pt = np.array([cx, cy, 1.0], dtype=np.float32)

    cx_new, cy_new = M @ pt

    scale = np.sqrt(M[0, 0] ** 2 + M[0, 1] ** 2)
    r_new = radius * scale

    return (float(cx_new), float(cy_new)), float(r_new)


def circle_to_bbox(center, radius, img_shape=None):
    """
    根据圆心和半径获取外接矩形坐标
    """
    cx, cy = center
    x_min = int(cx - radius)
    y_min = int(cy - radius)
    x_max = int(cx + radius)
    y_max = int(cy + radius)

    # 限制在图像范围内
    if img_shape is not None:
        h, w = img_shape.shape[:2]
        x_min = max(0, x_min)
        y_min = max(0, y_min)
        x_max = min(w, x_max)
        y_max = min(h, y_max)

    return [x_min, x_max, y_min, y_max]


def visualize_registration_before_after_with_two_circles(
        img1,
        img2,
        img2_aligned,
        center1,
        radius1,
        center2,
        radius2,
        M_global,
        alpha=0.5,
        window_name="registration before vs after (two circles)"
):
    """
    配准前 / 配准后 对比可视化（透明叠加 + 两个圆）

    颜色约定
    --------
    绿色：img1 圆（真实）
    红色：img2 原始圆（Before）
    蓝色：img2 映射圆（After）
    """

    def to_bgr(img):
        if img.ndim == 2:
            return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        return img.copy()

    img1 = to_bgr(img1)
    img2 = to_bgr(img2)
    img2_aligned = to_bgr(img2_aligned)

    if img1.shape != img2.shape or img1.shape != img2_aligned.shape:
        return None

    h, w = img1.shape[:2]

    # ================= BEFORE =================
    before = cv2.addWeighted(
        img1.astype(np.float32),
        alpha,
        img2.astype(np.float32),
        1 - alpha,
        0
    ).astype(np.uint8)

    cx1, cy1 = map(int, center1)
    r1 = int(radius1)
    cx2, cy2 = map(int, center2)
    r2 = int(radius2)

    # img1 圆（绿）
    cv2.circle(before, (cx1, cy1), r1, (0, 255, 0), 2)

    # img2 圆（红）
    cv2.circle(before, (cx2, cy2), r2, (0, 0, 255), 2)

    # cv2.putText(
    #     before, "BEFORE",
    #     (30, 50),
    #     cv2.FONT_HERSHEY_SIMPLEX,
    #     1.4, (0, 0, 255), 3
    # )

    # ================= AFTER =================
    after = cv2.addWeighted(
        img1.astype(np.float32),
        alpha,
        img2_aligned.astype(np.float32),
        1 - alpha,
        0
    ).astype(np.uint8)

    # img1 圆（绿）
    cv2.circle(after, (cx1, cy1), r1, (0, 255, 0), 2)

    # img2 圆 → 仿射映射（蓝）
    (cx2_new, cy2_new), r2_new = transform_circle(
        center2, radius2, M_global
    )

    cx2_new, cy2_new = int(cx2_new), int(cy2_new)
    r2_new = int(r2_new)

    cv2.circle(after, (cx2_new, cy2_new), r2_new, (255, 0, 0), 2)

    # cv2.putText(
    #     after, "AFTER",
    #     (30, 50),
    #     cv2.FONT_HERSHEY_SIMPLEX,
    #     1.4, (0, 255, 0), 3
    # )

    # ================= 拼接显示 =================
    comparison = np.hstack([before, after])

    # cv2.imshow(window_name, comparison)
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()

    return comparison


# =====================================================================
# 模块2：SSIM 差异检测
# =====================================================================

# ---------- 辅助函数 ----------
def _auto_threshold_from_percentile(diff_u8: np.ndarray, top_percent: float) -> int:
    """
    根据像素分布百分位自动确定阈值
    """
    top_percent = np.clip(top_percent, 0.01, 99.99)
    thr = np.percentile(diff_u8, 100.0 - top_percent)
    return int(np.clip(round(thr), 0, 255))


def _next_available_filename(base_path: str) -> str:
    """
    自动为输出文件生成不重复文件名
    """
    base, ext = os.path.splitext(base_path)
    i = 1
    while True:
        candidate = f"{base}_{i}{ext}"
        if not os.path.exists(candidate):
            return candidate
        i += 1


# ---------- SSIM,支持权重调整----------
def ssim(img1, img2, win_size=31, sigma=0.2, data_range=255, weights=(1.0, 1.0, 1.0)):
    """
    计算 SSIM 支持三个分量的权重调整

    Parameters:
    -----------
    img1, img2 : ndarray
        输入图像（灰度图）
    win_size : int
        窗口大小
    sigma : float
        高斯窗口的 sigma
    data_range : int
        数据范围 通常为255
    weights : tuple of (alpha, beta, gamma)
        三个分量的权重：
        - alpha: 亮度 (Luminance) 权重
        - beta: 对比度 (Contrast) 权重
        - gamma: 结构 (Structure) 权重
        在ssim公式中,权重对应的是每个分量的指数
    Returns:
    --------
    mean_ssim : float
        全图平均 SSIM
    ssim_map : ndarray
        SSIM 局部图
    """

    alpha, beta, gamma = weights

    img1 = img1.astype(np.float32)
    img2 = img2.astype(np.float32)

    # --- 生成权重窗口(对应 SSIM 的窗口 W)---
    k = cv2.getGaussianKernel(win_size, sigma)
    window = k @ k.T
    window /= np.sum(window)

    #  1. 局部均值：亮度成分 L(x, y)
    # μ_x、μ_y 表示图像在窗口内的平均亮度
    mu1 = cv2.filter2D(img1, -1, window)
    mu2 = cv2.filter2D(img2, -1, window)
    # 计算均值的平方和乘积
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2

    #  2. 局部方差：对比度成分 C(x, y)
    # σ_x^2、σ_y^2 表示窗口内亮度波动（局部对比度）
    # σ_xy 表示两个图像之间的协方差（结构相似度的基础）
    sigma1_sq = cv2.filter2D(img1 * img1, -1, window) - mu1_sq
    sigma2_sq = cv2.filter2D(img2 * img2, -1, window) - mu2_sq
    sigma12 = cv2.filter2D(img1 * img2, -1, window) - mu1_mu2

    # 确保方差非负
    sigma1_sq = np.maximum(0, sigma1_sq)
    sigma2_sq = np.maximum(0, sigma2_sq)
    sigma1 = np.sqrt(sigma1_sq)
    sigma2 = np.sqrt(sigma2_sq)

    # --- 3. 稳定常数：避免除零 ---
    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2
    C3 = C2 / 2

    # --- 4. 计算三个分量 ---
    # 亮度 (Luminance)
    luminance = (2 * mu1_mu2 + C1) / (mu1_sq + mu2_sq + C1)

    # 对比度 (Contrast)
    contrast = (2 * sigma1 * sigma2 + C2) / (sigma1_sq + sigma2_sq + C2)

    # 结构 (Structure)
    structure = (sigma12 + C3) / (sigma1 * sigma2 + C3)

    # --- 5. 应用权重（幂次加权）---
    # SSIM = L^alpha * C^beta * S^gamma
    luminance_weighted = np.power(luminance, alpha)
    contrast_weighted = np.power(contrast, beta)
    structure_weighted = np.power(structure, gamma)

    ssim_map = luminance_weighted * contrast_weighted * structure_weighted

    # --- 6. 全图 SSIM 取平均 ---
    mean_ssim = np.mean(ssim_map)

    return mean_ssim, ssim_map


def sort_boxes_by_area(boxes, reverse=True):
    # reverse=True：面积从大到小
    return sorted(boxes, key=lambda b: b[4], reverse=reverse)


def merge_close_boxes(boxes, image_width, image_height, merge_threshold=50):
    """
    boxes: [(x,y,w,h,area), ...]
    image_width, image_height: 图像尺寸
    merge_threshold: 中心点距离 <= 阈值则合并
    条件：如果框面积 >= 图像面积的 1/4，则不参与合并，直接作为独立框输出
    """
    if not boxes:
        return []

    image_area = image_width * image_height
    area_limit = image_area / 4

    # 将 box 转换为可编辑格式
    boxes = [list(b) for b in boxes]

    merged = [False] * len(boxes)
    result = []

    for i in range(len(boxes)):
        if merged[i]:
            continue

        x1, y1, w1, h1, a1 = boxes[i]

        # =====★ 新增：大框不参与合并 =====
        if a1 >= area_limit:
            result.append((x1, y1, w1, h1, a1))
            merged[i] = True
            continue

        cx1 = x1 + w1 / 2
        cy1 = y1 + h1 / 2

        group = [boxes[i]]
        merged[i] = True

        for j in range(i + 1, len(boxes)):
            if merged[j]:
                continue

            x2, y2, w2, h2, a2 = boxes[j]

            # ---- ★ 如果框 j 面积太大，也不参与合并 ----
            if a2 >= area_limit:
                continue

            cx2 = x2 + w2 / 2
            cy2 = cy2 = y2 + h2 / 2

            dist = math.sqrt((cx1 - cx2) ** 2 + (cy1 - cy2) ** 2)

            if dist <= merge_threshold:
                group.append(boxes[j])
                merged[j] = True

        # ---- 将 group 合并成一个更大的 box ----
        min_x = min(b[0] for b in group)
        min_y = min(b[1] for b in group)
        max_x = max(b[0] + b[2] for b in group)
        max_y = max(b[1] + b[3] for b in group)

        merged_w = max_x - min_x
        merged_h = max_y - min_y
        merged_area = merged_w * merged_h

        result.append((min_x, min_y, merged_w, merged_h, merged_area))

    return result


def center_inside_box(boxA, boxB):
    """
    判断 boxA 的中心点是否在 boxB 内部
    box: (x, y, w, h, area)
    """
    xA, yA, wA, hA, _ = boxA
    xB, yB, wB, hB, _ = boxB

    cxA = xA + wA / 2
    cyA = yA + hA / 2

    return (xB <= cxA <= xB + wB) and (yB <= cyA <= yB + hB)


def remove_boxes_inside_others(boxes):
    """
    删除：中心点落在其他 box 内的框
    返回：保留后的 boxes
    """
    keep = [True] * len(boxes)

    for i in range(len(boxes)):
        if not keep[i]:
            continue
        for j in range(len(boxes)):
            if i == j or not keep[j]:
                continue

            # 如果 box i 的中心点落在 box j 内 → 删除 i
            if center_inside_box(boxes[i], boxes[j]):
                keep[i] = False
                break

    return [b for idx, b in enumerate(boxes) if keep[idx]]


# ---------- 主函数----------
def ssim_diff(img_before, img_after,
              x_min=None, x_max=None, y_min=None, y_max=None,
              blur=True,
              threshold_mode="percentile",
              thresh_val=40,
              top_percent=5.0,
              morph_kernel=(5, 5),
              close_iters=1,
              open_iters=1,
              area_min=300,
              area_max=None,
              win_size=31,
              sigma=1.5,
              data_range=255,
              ssim_weights=(2.0, 1.0, 0.0),
              out_path="ssim_summary_final.jpg",
              target_height=800,
              padding=25,
              bg_color=(255, 255, 255),
              return_heatmap=False):
    """
    基于 SSIM 的图像差异检测

    Parameters:
    -----------
    img_before : str or ndarray
        原始图像, 可以是图像路径或 numpy 数组
    img_after : str or ndarray
        对比图像, 可以是图像路径或 numpy 数组
    blur : bool, default=True
        是否对灰度图进行高斯模糊预处理
    threshold_mode : str, default="percentile"
        阈值化模式, 可选 "value" | "percentile" | "otsu"
        - "value": 使用固定阈值 thresh_val, 适用于已知差异范围的场景,
                   直接将差异值大于 thresh_val 的像素标记为变化区域
        - "percentile": 根据差异分布的百分位数自动确定阈值, 适用于不同图像对比,
                        保留差异最大的 top_percent% 像素作为变化区域,
                        能自适应不同图像的差异分布特征
        - "otsu": 使用 Otsu 算法自动计算最优阈值, 通过最大化类间方差来分离前景和背景,
                  适用于差异分布呈双峰特征的场景, 无需手动设置参数
        我目前的实验主要用的就是percentile模式,因为它比较稳健且易于控制检测比例,otsu模式不太适用于复杂药桶环境;value可能更精确,还需要进一步实验

    thresh_val : int, default=40
        固定阈值(threshold_mode="value" 时使用), 范围 [0, 255]
    top_percent : float, default=5.0
        百分位数阈值(threshold_mode="percentile" 时使用), 表示保留最高差异的百分比,
        例如 5.0 表示将差异最大的 5% 像素标记为变化区域
    morph_kernel : tuple, default=(5,5)
        形态学操作的核大小
    close_iters : int, default=1
        闭运算迭代次数(用于填补小孔洞)
    open_iters : int, default=1
        开运算迭代次数(用于去除小噪点)
    area_min : int, default=300
        检测区域的最小面积阈值(像素), 小于此值的区域将被过滤
    area_max : int or None, default=None
        检测区域的最大面积阈值(像素), 大于此值的区域将被过滤; None 表示不限制
    win_size : int, default=31
        SSIM 计算的窗口大小
    sigma : float, default=0.2
        SSIM 高斯窗口的标准差
    data_range : int, default=255
        图像数据范围, 通常为 255(8位图像)
    ssim_weights : tuple of (alpha, beta, gamma), default=(1.0, 1.0, 1.0)
        SSIM 三个分量的权重:
        - alpha: 亮度 (Luminance) 权重
        - beta: 对比度 (Contrast) 权重
        - gamma: 结构 (Structure) 权重
        默认 (1.0, 1.0, 1.0) 为标准 SSIM
    out_path : str or None, default="ssim_summary_final.jpg"
        输出可视化图像的保存路径; 如果为 None, 则不保存可视化结果
    target_height : int, default=800
        可视化输出图像的目标高度(像素)
    padding : int, default=25
        可视化输出中各子图之间的间距(像素)
    bg_color : tuple, default=(255,255,255)
        可视化输出的背景颜色 (B, G, R)
    return_heatmap : bool, default=False
        是否返回差异热力图; 如果为 True, 返回四元组; 否则返回三元组

    Returns:
    --------
    annotated : ndarray
        标注了检测结果的图像
    boxes : list of tuples
        检测到的变化区域列表, 每个元素为 (x, y, w, h, area)
    final_path : str or None
        保存的可视化图像路径; 如果 out_path=None 则返回 None
    diff_heat : ndarray (仅当 return_heatmap=True 时返回)
        差异热力图
    """

    if isinstance(img_before, str):
        img_before = cv2.imread(img_before)
    if isinstance(img_after, str):
        img_after = cv2.imread(img_after)
    if img_before is None or img_after is None:
        raise ValueError("图片读取失败，请检查路径。")
    im_h, im_w = img_after.shape[:2]
    img_after = img_after[0:im_h, 0:im_w]
    im_h_b, im_w_b = img_before.shape[:2]
    img_before = img_before[0:im_h_b, 0:im_w_b]
    # 保持尺寸一致
    if img_before.shape[:2] != img_after.shape[:2]:
        img_after = cv2.resize(img_after, (img_before.shape[1], img_before.shape[0]))
    H, W = img_before.shape[:2]
    if x_min is None: x_min = 0
    if y_min is None: y_min = 0
    if x_max is None: x_max = im_w
    if y_max is None: y_max = im_h
    # 限制范围防止越界
    x_min = max(0, min(W - 1, x_min))
    x_max = max(1, min(W, x_max))
    y_min = max(0, min(H - 1, y_min))
    y_max = max(1, min(H, y_max))
    # 截取 ROI
    roi_before = img_before[y_min:y_max, x_min:x_max]
    roi_after = img_after[y_min:y_max, x_min:x_max]
    # ---  灰度化 + 模糊 ---
    gray1 = cv2.cvtColor(roi_before, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(roi_after, cv2.COLOR_BGR2GRAY)
    # --- 灰度叠加 ---
    overlay_gray = cv2.addWeighted(gray1, 0.5, gray2, 0.5, 0)
    if blur:
        gray1 = cv2.GaussianBlur(gray1, (5, 5), 0)
        gray2 = cv2.GaussianBlur(gray2, (5, 5), 0)

    # ---  SSIM 差异图 ---
    score, ssim_map = ssim(gray1, gray2,
                           win_size=win_size,
                           sigma=sigma,
                           data_range=data_range,
                           weights=ssim_weights)

    diff = 1 - np.clip(ssim_map, 0, 1)
    diff_u8 = (diff * 255).astype("uint8")
    diff_heat = cv2.applyColorMap(diff_u8, cv2.COLORMAP_JET)

    # --- 阈值化 ---
    if threshold_mode == "value":
        thr_val = int(np.clip(thresh_val, 0, 255))
        _, th = cv2.threshold(diff_u8, thr_val, 255, cv2.THRESH_BINARY)
        thr_used = thr_val
    elif threshold_mode == "percentile":
        thr_val = _auto_threshold_from_percentile(diff_u8, top_percent)
        _, th = cv2.threshold(diff_u8, thr_val, 255, cv2.THRESH_BINARY)
        thr_used = thr_val
    elif threshold_mode == "otsu":
        thr_used, th = cv2.threshold(diff_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        raise ValueError("threshold_mode 必须是 'value' | 'percentile' | 'otsu'")

    # ---  形态学处理 ---
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, morph_kernel)
    if close_iters > 0:
        th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel, iterations=close_iters)
    if open_iters > 0:
        th = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel, iterations=open_iters)

    # --- 找轮廓 + 标注 ---
    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    annotated = img_after.copy()
    boxes = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < area_min:
            continue
        if area_max is not None and area > area_max:
            continue
        x, y, w, h = cv2.boundingRect(c)
        # ROI → 原图坐标转换
        X = x + x_min
        Y = y + y_min

        boxes.append((X, Y, w, h, area))

        cv2.rectangle(annotated, (X, Y), (X + w, Y + h), (0, 0, 255), 2)
        cv2.putText(annotated, f"{int(area)}", (X, Y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    alpha, beta, gamma = ssim_weights
    print(f"SSIM={score:.4f}, 权重=(L:{alpha},C:{beta},S:{gamma}), "
          f"模式={threshold_mode}, 阈值={thr_used}, 检测到 {len(boxes)} 个变化区域")

    # --- 如果 out_path 为 None，跳过可视化保存 ---
    final_path = None
    if out_path is not None:
        # --- 拼接可视化 ---
        def to_bgr(img):
            return img if len(img.shape) == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

        tiles = [
            to_bgr(gray1), to_bgr(gray2),
            diff_heat, to_bgr(th),
            annotated
        ]
        labels = [
            "Before (Gray)", "After (Gray)",
            f"SSIM Diff Heatmap (Top {top_percent:.1f}%)", "Binary Mask",
            "Detected Result"
        ]

        h, w = img_before.shape[:2]
        target_w = int(w * target_height / h)
        resized = [cv2.resize(t, (target_w, target_height)) for t in tiles]

        rows, cols = 2, 3
        img_h, img_w = target_height, target_w
        canvas_h = rows * img_h + (rows + 1) * padding
        canvas_w = cols * img_w + (cols + 1) * padding
        canvas = np.full((canvas_h, canvas_w, 3), bg_color, dtype=np.uint8)

        positions = [
            (0, 0), (0, 1), (0, 2),
            (1, 0), (1, 1)
        ]
        for i, (r, c) in enumerate(positions):
            y = padding + r * (img_h + padding)
            x = padding + c * (img_w + padding)
            canvas[y:y + img_h, x:x + img_w] = resized[i]
            cv2.putText(canvas, labels[i], (x + 20, y + 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(canvas, labels[i], (x + 20, y + 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2, cv2.LINE_AA)

        info = (f"SSIM={score:.4f} | Weights=(L:{alpha},C:{beta},S:{gamma}) | Mode={threshold_mode} | Thr={thr_used} | "
                f"Top%={top_percent} | Win={win_size} | Sigma={sigma} | Areas={len(boxes)}")
        cv2.putText(canvas, info, (padding, canvas_h - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, info, (padding, canvas_h - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (60, 100, 255), 2, cv2.LINE_AA)

        final_path = _next_available_filename(out_path)
        cv2.imwrite(final_path, canvas)
        print(f"输出已保存到：{final_path}")
        base = os.path.splitext(out_path)[0]
        cv2.imwrite(base + "_before.png", roi_before)
        cv2.imwrite(base + "_after.png", roi_after)
        cv2.imwrite(base + "_gray_before.png", gray1)
        cv2.imwrite(base + "_gray_after.png", gray2)
        cv2.imwrite(base + "_overlay.png", overlay_gray)
        cv2.imwrite(base + "_heatmap.png", diff_heat)
        cv2.imwrite(base + "_mask.png", th)
        cv2.imwrite(base + "_annotated.png", annotated)

    if return_heatmap:
        return annotated, boxes, final_path, diff_heat, img_after, img_before, roi_after, roi_before
    else:
        return annotated, boxes, final_path, img_after, img_before, roi_after, roi_before


def compute_iou(box1, box2):
    """
    box: (x, y, w, h, area)
    """
    x1, y1, w1, h1, _ = box1
    x2, y2, w2, h2, _ = box2

    # 求交集
    inter_x1 = max(x1, x2)
    inter_y1 = max(y1, y2)
    inter_x2 = min(x1 + w1, x2 + w2)
    inter_y2 = min(y1 + h1, y2 + h2)

    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0  # 无重叠

    inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)

    area1 = w1 * h1
    area2 = w2 * h2

    union = area1 + area2 - inter_area

    return inter_area / union


def merge_by_iou(boxes, image_width, image_height, iou_threshold=0.3):
    """
    对合并后的 boxes 根据 IoU 再次合并。
    限制条件：如果合并后的框面积 > 图像面积 1/2，则不合并。
    """
    if not boxes:
        return []

    image_area = image_width * image_height
    # max_area_limit = (4 * image_area) / 5
    max_area_limit = image_area
    changed = True
    print("len(boxs):", len(boxes))
    while changed:
        changed = False
        new_boxes = []
        merged_flag = [False] * len(boxes)

        for i in range(len(boxes)):
            if merged_flag[i]:
                continue

            boxA = boxes[i]
            group = [boxA]
            merged_flag[i] = True

            for j in range(i + 1, len(boxes)):
                if merged_flag[j]:
                    continue

                boxB = boxes[j]
                iou = compute_iou(boxA, boxB)
                print("boxA:", boxA, "boxB:", boxB, "iou:", iou)
                if iou >= iou_threshold:
                    # ===== ★ 预计算合并后外接框面积（不直接合并） =====
                    min_x = min(boxA[0], boxB[0])
                    min_y = min(boxA[1], boxB[1])
                    max_x = max(boxA[0] + boxA[2], boxB[0] + boxB[2])
                    max_y = max(boxA[1] + boxA[3], boxB[1] + boxB[3])

                    merged_w = max_x - min_x
                    merged_h = max_y - min_y
                    merged_area = merged_w * merged_h

                    # ===== ★ 大框限制：超过图像的四分之一不合并 =====
                    if merged_area > max_area_limit:
                        continue  # ❌ 不合并这两个框
                    else:
                        group.append(boxB)
                        merged_flag[j] = True
                        changed = True

            # ===== 合并 group =====
            min_x = min(b[0] for b in group)
            min_y = min(b[1] for b in group)
            max_x = max(b[0] + b[2] for b in group)
            max_y = max(b[1] + b[3] for b in group)

            w = max_x - min_x
            h = max_y - min_y
            area = w * h

            new_boxes.append((min_x, min_y, w, h, area))

        boxes = new_boxes

    return boxes


def draw_and_save_final_boxes_big(image, final_boxes, save_dir, filename="final_merged_result.jpg"):
    """
    image: 原图 (numpy array)
    final_boxes: [(x, y, w, h, area), ...] IoU 合并后的结果
    save_dir: 保存目录
    filename: 保存文件名
    """

    os.makedirs(save_dir, exist_ok=True)

    # 拷贝图像用于画框
    result_img = image.copy()

    # 找最大框（面积最大）
    if len(final_boxes) > 0:
        final_boxes_sorted = sorted(final_boxes, key=lambda b: b[4], reverse=True)
        largest_box = final_boxes_sorted[0]
    else:
        print("没有最终合并框可以绘制")
        return

    # 画框
    for (x, y, w, h, area) in final_boxes:
        if (x, y, w, h, area) == largest_box:
            color = (255, 0, 0)  # 最大框绿色
            thickness = 4
        else:
            color = (255, 0, 0)  # 其他框蓝色
            thickness = 2

        cv2.rectangle(result_img, (x, y), (x + w, y + h), color, thickness)
        # cv2.putText(result_img, f"A:{area}", (x, y - 10),
        #             cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    # 保存图像
    save_path = os.path.join(save_dir, filename)
    cv2.imwrite(save_path, result_img)

    print(f"最终合并框图像已保存: {save_path}")


# =====================================================================
# 模块3：SLIC + 背景过滤 + 分类鉴定（原样移植自 ssim2_new.py）
# =====================================================================
def draw_and_save_final_boxes(image, final_boxes, save_dir, kind, kind_prob, filename, save_dir_new,
                              image_origin_area, model, net):
    """
    image: 原图 (numpy array)
    final_boxes: [(x, y, w, h, area), ...] IoU 合并后的结果
    save_dir: 保存目录
    filename: 保存文件名
    """
    transparent_dir = os.path.join(save_dir_new, "transparent_boxes")
    os.makedirs(transparent_dir, exist_ok=True)
    os.makedirs(save_dir, exist_ok=True)
    # 拷贝图像用于画框
    result_img = image.copy()

    # 找最大框（面积最大）
    if len(final_boxes) > 0:
        print("开始绘制")
    else:
        print("没有最终合并框可以绘制")
        return "null"
    save_box_path = "null"
    # 画框
    from PIL import Image, ImageDraw
    import numpy as np
    import cv2

    # 先把 OpenCV 图像转换成 PIL 的 RGB 图像
    img_pil = Image.fromarray(cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    font = _load_pil_font(40)  # 字体大小可调；Windows 用微软雅黑，Linux 自动查找 CJK 字体
    combined = list(zip(final_boxes, kind, kind_prob))
    combined.sort(key=lambda x: x[2], reverse=True)
    # 再拆回三个数组
    final_boxes, kind, kind_prob = map(list, zip(*combined))
    is_draw = False
    box_num = 0
    prob_all = []
    for idx, name in enumerate(kind):
        color = (255, 0, 0)
        thickness = 5
        (x, y, w, h, area) = final_boxes[idx]
        print("name:", name)
        if box_num > 100:
            break
        if name == "null":
            continue
        if area > 0.5 * image_origin_area:
            img = image[y:y + h, x:x + w]
            x_o = x
            y_o = y
            print("big")
            slic = cv2.ximgproc.createSuperpixelSLIC(img, region_size=240, ruler=20.0)
            slic.iterate(100)
            # 获取超像素标签和数量
            label_slic = slic.getLabels()
            number_slic = slic.getNumberOfSuperpixels()
            box_second = []
            box_second_prob = []
            for i in range(number_slic):

                # 创建超像素掩码
                mask = np.zeros(label_slic.shape, dtype=np.uint8)
                mask[label_slic == i] = 255
                # 如果该超像素没有像素，则跳过
                if mask.max() == 0:
                    print(f"Superpixel {i} is empty. Skipping.")
                    continue
                # 获取外接矩形
                x, y, w, h = cv2.boundingRect(mask)
                # 如果矩形宽或高为 0，则跳过
                if w == 0 or h == 0:
                    print(f"Superpixel {i} has zero width/height. Skipping.")
                    continue
                # 裁剪图像区域
                cropped_img = img[y:y + h, x:x + w]
                # 防止裁剪结果为空
                if cropped_img is None or cropped_img.size == 0:
                    print(f"Superpixel {i} cropped image is empty. Skipping.")
                    continue
                # 用于保存框图经过超像素后的结果
                img_box_slic_folder = "second_slic_" + str(idx)
                img_box_slic_folder_path = os.path.join(save_dir, img_box_slic_folder)
                os.makedirs(img_box_slic_folder_path, exist_ok=True)
                # 用于保存筛选出的背景区域图像
                img_box_slic_folder_path_del = os.path.join(img_box_slic_folder_path, "del")
                os.makedirs(img_box_slic_folder_path_del, exist_ok=True)
                # 保存裁剪图像
                save_img_path = f"{img_box_slic_folder_path}/superpixel_second_{i}.jpg"
                cv2.imwrite(save_img_path, cropped_img)
                is_delete = test_model(net, save_img_path)
                if is_delete == 0:
                    del_name = os.path.join(img_box_slic_folder_path_del, "superpixel_second_" + str(i) + ".jpg")
                    shutil.move(save_img_path, del_name)
                else:
                    print(save_img_path)
                    row = big_img_classification(model, save_img_path)
                    name_new = row[1]
                    if name_new == "null":
                        continue
                    # if name_new != yao_name:
                    #     continue
                    # --- 用 PIL 画方框 ---
                    box_second.append((x, y, w, h, w * h))
                    prob_t = row[2:]
                    max_idx = np.argmax(prob_t)
                    box_second_prob.append(prob_t[max_idx])
            if len(box_second) == 0:
                continue
            combined_box = list(zip(box_second, box_second_prob))
            combined_box.sort(key=lambda x: x[1], reverse=True)
            # 再拆回数组
            box_second, box_second_prob = map(list, zip(*combined_box))
            # box_in_num = 0
            for i in range(len(box_second)):
                if box_num > 100:
                    break
                # box_in_num = box_in_num + 1
                box_num = box_num + 1
                box_in_porb = box_second_prob[i]
                prob_all.append(round(float(box_in_porb), 4))
                (x, y, w, h, area) = box_second[i]
                x = x + x_o
                y = y + y_o
                for t in range(thickness):
                    draw.rectangle(
                        [x - t, y - t, x + w + t, y + h + t],
                        outline=color
                    )

                # --- 文字绘制位置（框内左上角）---
                text_x = x + 5  # 左偏移 5 px
                text_y = y + 5  # 上偏移 5 px
                draw.text((text_x, text_y),
                          f"Y:{name}",
                          font=font,
                          fill=color)  # 与框同色
                is_draw = True
        else:
            # --- 用 PIL 画方框 ---
            x = x
            y = y
            for t in range(thickness):
                draw.rectangle(
                    [x - t, y - t, x + w + t, y + h + t],
                    outline=color
                )

            # --- 文字绘制位置（框内左上角）---
            text_x = x + 5  # 左偏移 5 px
            text_y = y + 5  # 上偏移 5 px

            draw.text((text_x, text_y),
                      f"Y:{name}",
                      font=font,
                      fill=color)  # 与框同色
            is_draw = True
            box_num = box_num + 1
            prob_all.append(round(float(kind_prob[idx]), 4))

    # 转回 OpenCV 格式
    result_img = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    box_img = result_img
    # 保存图像
    save_path = os.path.join(save_dir_new, filename)
    cv2.imwrite(save_path, result_img)
    print(f"最终合并框图像已保存: {save_path}")
    return save_box_path, prob_all


# =====================================================================
# 全链路驱动
# =====================================================================

def _safe_folder_key(path):
    """
    将图像对所在文件夹映射为 time_deal 中的唯一子目录名。
    例如 ./sift_test_new\\chenpi\\409103 -> sift_test_new__chenpi__409103
    （原脚本把该文件夹作为 sift_circle/box_txt_circle 的父目录；这里保持同样的分组语义）
    """
    norm = os.path.normpath(path)
    key = norm.replace("\\", "/").replace(":", "")
    key = key.strip("/")
    key = key.replace("..", "up")
    key = key.replace("/", "__")
    for ch in '<>:"|?*':
        key = key.replace(ch, "_")
    return key if key else "root"


def _fmt_seconds(value):
    """None 安全的时间格式化"""
    if isinstance(value, (int, float)):
        return f"{value:.3f}s"
    return "N/A"


def process_image_pair(row, num, model, net, run_dirs, record, scan_mode="boxfilter"):
    """
    处理一组图像对：配准 -> 差异检测 -> 鉴定。
    处理逻辑、参数、执行顺序与两个原脚本完全一致，仅输出路径改到 time_deal。
    """
    image1_path = row['img1_path']
    image2_path = row['img2_path']
    label = row['label']

    chufang_id = label + "_" + str(num)
    yaocai_true_name = KEYS[label]
    record["pair_id"] = chufang_id

    test_img_folder = os.path.dirname(image1_path)
    folder_key = _safe_folder_key(test_img_folder)
    record["folder_key"] = folder_key

    # ---- 模块1 输出目录（对应原脚本的 sift_circle / box_txt_circle / result.png / crop*.png）----
    reg_pair_dir = os.path.join(run_dirs["registration"], folder_key)
    save_sift_folder = os.path.join(reg_pair_dir, "sift_circle")
    save_box_folder = os.path.join(reg_pair_dir, "box_txt_circle")
    os.makedirs(save_sift_folder, exist_ok=True)
    os.makedirs(save_box_folder, exist_ok=True)

    # 与原脚本完全一致：img1_path 是配准目标（原 image2），img2_path 将被变换（原 image1）
    img1_path = image2_path
    img2_path = image1_path
    image_before = os.path.basename(img2_path)
    image_before_stem = image_before.split(".")[0]

    # ================= 模块1：圆形区域 + 配准 =================
    t_circle_start = time.perf_counter()

    save_folder = os.path.join(reg_pair_dir, "circle", os.path.basename(img1_path).split('.')[0])
    os.makedirs(save_folder, exist_ok=True)
    cx1, cy1, r1 = circular_relitu(img1_path, save_folder, scan_mode=scan_mode)
    circle1 = (cx1, cy1, r1)

    save_folder = os.path.join(reg_pair_dir, "circle", os.path.basename(img2_path).split('.')[0])
    os.makedirs(save_folder, exist_ok=True)
    cx2, cy2, r2 = circular_relitu(img2_path, save_folder, scan_mode=scan_mode)
    circle2 = (cx2, cy2, r2)

    img1 = cv2.imread(img1_path)  # 配准目标
    img2 = cv2.imread(img2_path)  # 将被变换到img1

    t_circle_end = time.perf_counter()

    result = register_images_with_circle(
        img1=img1,
        img2=img2,
        circle1=circle1,
        circle2=circle2,
        sift_step=1,
        region_size=3,
        min_matches=44
    )

    record["success"] = bool(result["success"])
    record["reg_failure_reason"] = result.get("failure_reason") or ""
    record["matchRatio"] = result["match_ratio"]
    record["inlierRatio"] = result["inlier_ratio"]
    record["inlierFeatureRatio"] = result["inlier_feature_ratio"]
    record["num_features_img1s"] = result["num_features_img1"]
    record["num_features_img2s"] = result["num_features_img2"]
    record["match_featuress"] = result["match_features"]

    # 查看结果（打印内容与原脚本一致）
    if result["success"]:
        print("配准成功！")
        print(f"PCA主成分数: {result['pca_components']}")
        print(f"匹配点数: {result['num_matches']}")
        print(f"内点数: {result['num_inliers']} ({result['inlier_ratio']:.2%})")
        print(f"重投影误差: {result['mean_reproj_error']:.2f} 像素")
        print(f"缩放: {result['scale']:.4f}")
        print(f"旋转: {result['rotation_deg']:.2f}°")
        print(f"平移: ({result['translation'][0]:.1f}, {result['translation'][1]:.1f}) 像素")
        # 保存结果
        sif_img = os.path.join(save_sift_folder, image_before)

        if "aligned_img" in result:
            cv2.imwrite(sif_img, result["aligned_img"])
            cx1, cy1, r1 = circle1
            cx2, cy2, r2 = circle2
            M_global = result["transform_matrix"]
            img2_aligned = result["aligned_img"]
            fin_r = visualize_registration_before_after_with_two_circles(
                img1=img1,
                img2=img2,
                img2_aligned=img2_aligned,
                center1=(cx1, cy1),
                radius1=r1,
                center2=(cx2, cy2),
                radius2=r2,
                M_global=M_global,
                alpha=0.5
            )
            if fin_r is not None:
                # 原脚本保存为 test_img_folder/result.png；
                # 这里同一文件夹可能有多组图像对，为避免互相覆盖，文件名带上 image1 主名
                save_path = os.path.join(reg_pair_dir, f"result_{image_before_stem}.png")
                cv2.imwrite(save_path, fin_r)
        # if "overlay_img" in result:
        #     cv2.imwrite("./sift_test/overlay.jpg", result["overlay_img"])
        cropp_img_path = os.path.join(reg_pair_dir, f"crop_{image_before_stem}.png")
        cv2.imwrite(cropp_img_path, result["cropped_img"])
        cropp_img_path = os.path.join(reg_pair_dir, f"crop2_{image_before_stem}.png")
        cv2.imwrite(cropp_img_path, result["cropped_img2"])
        print(result["crop_bbox"])
        save_box_txt = os.path.join(save_box_folder, image_before_stem + ".txt")
        with open(save_box_txt, "w") as f:
            f.write("True\n")
            for v in result["crop_bbox"]:
                f.write(str(v) + "\n")
        print("保存完毕！")

    else:
        print("配准失败")
        sif_img = os.path.join(save_sift_folder, image_before)
        cv2.imwrite(sif_img, img2)
        save_box_txt = os.path.join(save_box_folder, image_before_stem + ".txt")
        with open(save_box_txt, "w") as f:
            f.write("False\n")
        print(f"失败原因: {result['failure_reason']}")

    t_registration_end = time.perf_counter()
    record["time_circle_detect_s"] = t_circle_end - t_circle_start
    record["time_registration_s"] = t_registration_end - t_circle_end

    # ================= 模块2：SSIM 差异检测 =================
    t_diff_start = time.perf_counter()

    sift_img = save_sift_folder
    box_folder = save_box_folder
    before_path = os.path.join(sift_img, image_before)
    after_path = img1_path
    loaded = []
    save_box_txt = os.path.join(box_folder, image_before_stem + ".txt")
    with open(save_box_txt, "r") as f:
        for line in f:
            loaded.append(line.strip())
    print("读取的数据：", loaded)
    save_name = chufang_id + "_crop"
    diff_dir = os.path.join(run_dirs["diff"], save_name)
    os.makedirs(diff_dir, exist_ok=True)
    if loaded[0] == "False":
        xmin = None
        ymin = None
        xmax = None
        ymax = None
    else:
        xmin = int(loaded[1])
        ymin = int(loaded[3])
        xmax = int(loaded[2])
        ymax = int(loaded[4])
    print(xmin, xmax, ymin, ymax)
    show_path = os.path.join(diff_dir, "show.jpg")
    ssim_result, boxes, out_path, image_after2, image_before2, roi_after, roi_before = ssim_diff(
        before_path, after_path,
        x_min=xmin, x_max=xmax, y_min=ymin, y_max=ymax,
        threshold_mode="percentile",
        top_percent=25.0,
        out_path=show_path
    )
    h, w = image_after2.shape[:2]
    # ===== 2. 删除内部框 =====
    boxes_filtered = remove_boxes_inside_others(boxes)

    # ===== 3. 合并距离近的区域 =====
    merged_boxes = merge_close_boxes(boxes_filtered, h, w, merge_threshold=300)
    # 第二次 IoU 合并
    # final_boxes = merge_by_iou(merged_boxes, h, w, iou_threshold=0.3)
    final_boxes_filtered = remove_boxes_inside_others(merged_boxes)
    # 保存合并后的框
    draw_and_save_final_boxes_big(image_after2, final_boxes_filtered, diff_dir)

    t_diff_end = time.perf_counter()
    record["time_diff_s"] = t_diff_end - t_diff_start

    # ================= 模块3：SLIC + 背景过滤 + 分类鉴定 =================
    t_ident_start = time.perf_counter()

    ident_dir = os.path.join(run_dirs["ident"], save_name)
    crop_save_dir = os.path.join(ident_dir, 'crop_result')
    save_re_folder = os.path.join(ident_dir, 'fin_result')
    os.makedirs(crop_save_dir, exist_ok=True)
    os.makedirs(save_re_folder, exist_ok=True)
    box_kind = []  # 用于保存框中药材的类别
    box_kind_prob = []
    box_fin = []
    yaocai_img_prob = []
    image_origin_area = h * w
    for idx, (x, y, w, h, area) in enumerate(final_boxes_filtered):
        crop = image_after2[y:y + h, x:x + w]
        crop_path = os.path.join(crop_save_dir, f"crop_{idx:02d}.jpg")
        cv2.imwrite(crop_path, crop)
        print(f"已保存裁剪框: {crop_path}")
        slic_yao_kind = []  # 用于保存超像素区域的药材类别
        slic_yao_kind_prob = []
        # 用于保存框图经过超像素后的结果
        img_box_slic_folder = f"crop_{idx:02d}"
        img_box_slic_folder_path = os.path.join(ident_dir, img_box_slic_folder)
        os.makedirs(img_box_slic_folder_path, exist_ok=True)
        # 用于保存筛选出的背景区域图像
        img_box_slic_folder_path_del = os.path.join(img_box_slic_folder_path, "del")
        os.makedirs(img_box_slic_folder_path_del, exist_ok=True)
        # 删除过小的框
        img = cv2.imread(crop_path)
        h, w = img.shape[:2]
        if h < 100 or w < 100:
            box_kind.append("null")
            box_kind_prob.append(0)
            box_fin.append((x, y, w, h, area))
            continue
        box_fin.append((x, y, w, h, area))
        slic = cv2.ximgproc.createSuperpixelSLIC(img, region_size=100, ruler=20.0)
        slic.iterate(100)
        # 获取超像素标签和数量
        label_slic = slic.getLabels()
        number_slic = slic.getNumberOfSuperpixels()
        save_class_paths = []
        mask_slic = slic.getLabelContourMask(thick_line=True)
        contours, _ = cv2.findContours(mask_slic, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        img_slic = img.copy()
        cv2.drawContours(img_slic, contours, -1, (0, 0, 255), thickness=2, lineType=cv2.LINE_AA)  # 红色，线宽2
        cv2.imwrite(img_box_slic_folder_path + "/img_slic.jpg", img_slic)
        for i in range(number_slic):

            # 创建超像素掩码
            mask = np.zeros(label_slic.shape, dtype=np.uint8)
            mask[label_slic == i] = 255
            # 如果该超像素没有像素，则跳过
            if mask.max() == 0:
                print(f"Superpixel {i} is empty. Skipping.")
                continue
            # 获取外接矩形
            x, y, w, h = cv2.boundingRect(mask)
            # 如果矩形宽或高为 0，则跳过
            if w == 0 or h == 0:
                print(f"Superpixel {i} has zero width/height. Skipping.")
                continue
            # 裁剪图像区域
            cropped_img = img[y:y + h, x:x + w]
            # 防止裁剪结果为空
            if cropped_img is None or cropped_img.size == 0:
                print(f"Superpixel {i} cropped image is empty. Skipping.")
                continue
            # 保存裁剪图像
            save_img_path = f"{img_box_slic_folder_path}/superpixel_{i}.jpg"
            cv2.imwrite(save_img_path, cropped_img)
            # start_time_third = time.perf_counter()  # 开始计时
            is_delete = test_model(net, save_img_path)
            if is_delete == 0:
                del_name = os.path.join(img_box_slic_folder_path_del, "superpixel_" + str(i) + ".jpg")
                shutil.move(save_img_path, del_name)
            else:
                save_class_paths.append(save_img_path)
        rows = big_img_classification_mul(model, save_class_paths, batch_size=16)
        for row_r in rows:
            slic_yao_kind.append(row_r[1])
            slic_yao_kind_prob.append(row_r[2:])
        if len(slic_yao_kind) == 0:
            box_kind.append("null")
            box_kind_prob.append(0)
            continue
        arr = np.array(slic_yao_kind_prob)  # 转成 N×10 的矩阵
        mean_vec = arr.mean(axis=0)  # 对每列求平均
        max_idx = mean_vec.argmax()  # 找到最大平均值的索引
        yaocai_name = KEYS_NAME[max_idx]
        print("最大平均值的位置：", max_idx)
        print("最大平均值：", mean_vec[max_idx])
        print("最大平均值的药材名称：", yaocai_name)
        box_kind.append(yaocai_name)
        box_kind_prob.append(mean_vec[max_idx])
        yaocai_img_prob.append(mean_vec)
        print(mean_vec)
    save_box_img_name = chufang_id + "_result_fin.jpg"
    img_after = cv2.imread(after_path)
    save_dir_new = save_re_folder
    os.makedirs(save_dir_new, exist_ok=True)
    save_box_path, box_prob_all = draw_and_save_final_boxes(img_after, box_fin, ident_dir, box_kind,
                                                            box_kind_prob,
                                                            save_box_img_name, save_dir_new, image_origin_area,
                                                            model, net)
    print(box_kind)
    box_kind_arr = np.array(box_kind)
    box_kind_valid = box_kind_arr[box_kind_arr != 'null']
    print(box_kind_valid)
    print(yaocai_true_name)
    kind_pros_arr = np.array(yaocai_img_prob)
    kind_pros_mean = kind_pros_arr.mean(axis=0)
    record["yaocai_name"] = yaocai_true_name
    index_true = KEYS_NAME.index(yaocai_true_name)
    print("真实药材为：", yaocai_true_name)
    print("真实药材序号：", index_true)
    record["yaocai_prob"] = float(kind_pros_mean[index_true])
    counter = Counter(box_kind_valid)
    # 找到最大出现次数
    max_count = max(counter.values())
    # 取出所有最大数量的元素（返回数组）
    max_elements = [
        k for k, v in counter.items()
        if v == max_count
    ]
    # 判断 yaocai_true_name 是否存在于最大元素数组中
    # exists = yaocai_true_name in max_elements
    existt = yaocai_true_name in box_kind_valid
    # if ratio >= 0.5:
    if existt:
        print("包含真实新增药材：", yaocai_true_name)
        record["is_success"] = True
    else:
        print("不含有真实新增药材")
        record["is_success"] = False

    t_ident_end = time.perf_counter()
    record["time_identify_s"] = t_ident_end - t_ident_start


def _empty_record(csv_path, num, row):
    return {
        "csv": csv_path,
        "row": num,
        "pair_id": None,
        "folder_key": None,
        "label": row.get("label"),
        "img1_path": row.get("img1_path"),
        "img2_path": row.get("img2_path"),
        "success": None,                 # 配准是否成功（对应原脚本 success 列）
        "reg_failure_reason": "",
        "matchRatio": None,
        "inlierRatio": None,
        "inlierFeatureRatio": None,
        "num_features_img1s": None,
        "num_features_img2s": None,
        "match_featuress": None,
        "is_success": None,              # 鉴定是否包含真实新增药材（对应原脚本 is_success 列）
        "yaocai_name": None,
        "yaocai_prob": None,
        "time_circle_detect_s": None,
        "time_registration_s": None,
        "time_diff_s": None,
        "time_identify_s": None,
        "time_total_s": None,
        "error": "",
    }


def warmup_once(csv_path, model, net, output_root, scan_mode="boxfilter"):
    """
    用第一个 CSV 的第一组图像对完整预热一次：
    预热输出写入 <output_root>/_warmup，结束后删除，不计入任何组的耗时。
    这样测出的第一组不再承担 DenseNet169 / GradCAM / 分类模型的首次 CUDA 冷启动。
    """
    scratch_root = os.path.join(output_root, "_warmup")
    try:
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            row = next(reader, None)
        if row is None:
            print("[WARMUP] CSV 没有数据行，跳过预热。")
            return False

        row = _normalize_row(row)
        shutil.rmtree(scratch_root, ignore_errors=True)
        run_dirs = {
            "registration": os.path.join(scratch_root, "registration"),
            "diff": os.path.join(scratch_root, "diff"),
            "ident": os.path.join(scratch_root, "ident"),
        }
        for d in run_dirs.values():
            os.makedirs(d, exist_ok=True)

        record = _empty_record(csv_path, 0, row)
        print("\n" + "=" * 72)
        print("[WARMUP] 使用第一组图像对预热完整链路（输出与耗时均丢弃）...")
        print(f"[WARMUP] {row.get('img1_path')} vs {row.get('img2_path')}")
        print("=" * 72)
        t0 = time.perf_counter()
        process_image_pair(row, 0, model, net, run_dirs, record, scan_mode=scan_mode)
        print(f"[WARMUP] 预热完成，用时 {time.perf_counter() - t0:.2f}s")
        return True
    except Exception as exc:
        print(f"[WARMUP][WARN] 预热失败（不影响正式统计）：{type(exc).__name__}: {exc}")
        traceback.print_exc()
        return False
    finally:
        shutil.rmtree(scratch_root, ignore_errors=True)


def write_run_info(output_root, csv_paths, warmup, model_cache, warmup_ok=False, scan_mode="boxfilter"):
    """记录运行环境与开关，便于集群复现。"""
    info_path = os.path.join(output_root, "run_info.txt")
    with open(info_path, "w", encoding="utf-8") as f:
        f.write(f"time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("script: full_pipeline_time.py\n")
        f.write(f"cwd: {os.getcwd()}\n")
        f.write(f"output_root: {os.path.abspath(output_root)}\n")
        f.write("csv_inputs:\n")
        for p in csv_paths:
            f.write(f"  - {p}\n")
        f.write(f"warmup: {warmup}\n")
        f.write(f"warmup_ok: {warmup_ok}\n")
        f.write(f"model_cache: {model_cache}\n")
        f.write(f"scan_mode: {scan_mode}\n")
        f.write(f"python: {sys.version.split()[0]}\n")
        f.write(f"torch: {torch.__version__}\n")
        f.write(f"opencv: {cv2.__version__}\n")
        f.write(f"cuda_available: {torch.cuda.is_available()}\n")
        if torch.cuda.is_available():
            f.write(f"gpu: {torch.cuda.get_device_name(0)}\n")
    print(f"[INFO] 运行环境已保存: {info_path}")


def run_csv(csv_path, run_name, model, net, output_root, clean=False, scan_mode="boxfilter"):
    """处理一个 CSV：逐组执行全链路，并把结果/耗时写入 time_deal/<run_name>/"""
    run_dir = os.path.join(output_root, run_name)
    if clean and os.path.isdir(run_dir):
        print(f"[CLEAN] 删除已存在的输出目录: {run_dir}")
        shutil.rmtree(run_dir, ignore_errors=True)

    run_dirs = {
        "registration": os.path.join(run_dir, "registration"),
        "diff": os.path.join(run_dir, "diff"),
        "ident": os.path.join(run_dir, "ident"),
    }
    for d in run_dirs.values():
        os.makedirs(d, exist_ok=True)

    records = []
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for num, row in enumerate(reader, start=1):
            # Linux 上把 CSV 中的反斜杠路径转成 /
            row = _normalize_row(row)
            print("\n" + "=" * 72)
            print(f"[{run_name}] 第 {num} 组图像对 | label={row.get('label')}")
            print(f"  img1_path = {row.get('img1_path')}")
            print(f"  img2_path = {row.get('img2_path')}")
            print("=" * 72)

            record = _empty_record(csv_path, num, row)
            t_pair_start = time.perf_counter()
            try:
                process_image_pair(row, num, model, net, run_dirs, record, scan_mode=scan_mode)
            except Exception as exc:
                # 原脚本遇到异常会直接中断；这里捕获后记录并继续后续组，处理逻辑本身不变
                record["error"] = f"{type(exc).__name__}: {exc}"
                print(f"[ERROR] 第 {num} 组处理失败：{record['error']}")
                traceback.print_exc()
            finally:
                record["time_total_s"] = time.perf_counter() - t_pair_start

            records.append(record)
            print(f"[TIME] 第 {num} 组总耗时: {_fmt_seconds(record['time_total_s'])} "
                  f"| 圆形检测 {_fmt_seconds(record['time_circle_detect_s'])} "
                  f"| 配准 {_fmt_seconds(record['time_registration_s'])} "
                  f"| 差异 {_fmt_seconds(record['time_diff_s'])} "
                  f"| 鉴定 {_fmt_seconds(record['time_identify_s'])}")

    if not records:
        print(f"[WARN] {csv_path} 中没有数据行，跳过。")
        return records

    df = pd.DataFrame(records)

    result_csv = os.path.join(run_dir, f"result_{run_name}.csv")
    df.to_csv(result_csv, index=False, encoding="utf-8-sig")

    time_cols = ["csv", "row", "pair_id", "label", "img1_path", "img2_path",
                 "success", "is_success",
                 "time_circle_detect_s", "time_registration_s", "time_diff_s",
                 "time_identify_s", "time_total_s", "error"]
    time_csv = os.path.join(run_dir, f"time_{run_name}.csv")
    df[time_cols].to_csv(time_csv, index=False, encoding="utf-8-sig")

    print(f"\n[{run_name}] 结果已保存: {result_csv}")
    print(f"[{run_name}] 耗时已保存: {time_csv}")

    ok_total = df["time_total_s"].dropna()
    if len(ok_total) > 0:
        print(f"[{run_name}] 组数: {len(df)} | 平均总耗时: {ok_total.mean():.3f}s | "
              f"最大: {ok_total.max():.3f}s | 最小: {ok_total.min():.3f}s")
    return records


def resolve_csv_inputs(inputs):
    """支持：一个/多个 CSV 文件路径，或包含 CSV 的文件夹（不递归）"""
    csv_paths = []
    for item in inputs:
        if os.path.isdir(item):
            found = sorted(
                os.path.join(item, name)
                for name in os.listdir(item)
                if name.lower().endswith(".csv")
            )
            if not found:
                print(f"[WARN] 目录中没有找到 CSV 文件: {item}")
            csv_paths.extend(found)
        elif os.path.isfile(item):
            csv_paths.append(item)
        else:
            print(f"[WARN] 路径不存在，已跳过: {item}")

    # 去重（保持顺序）
    unique = []
    seen = set()
    for p in csv_paths:
        key = os.path.normcase(os.path.abspath(p))
        if key not in seen:
            seen.add(key)
            unique.append(p)
    return unique


def load_models():
    """加载分类模型与背景判定模型（与 ssim2_new.py 一致）"""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = Mymodel_resnet(num_classes=10).to(device)
    model.load_state_dict(torch.load(CLASSIFIER_WEIGHTS, map_location=device))
    # 加载背景判定模型
    net = Mymodel_resnet_back(2).to(device)
    net.load_state_dict(torch.load(BACKGROUND_WEIGHTS, map_location=device))
    print(f"模型加载完成，device = {device}")
    return model, net


def main():
    parser = argparse.ArgumentParser(
        description="配准 + 差异检测 + 鉴定全链路，并统计每组图像对的耗时（输出到 time_deal）"
    )
    parser.add_argument(
        "--csv", nargs="+", default=DEFAULT_CSVS,
        help="一个或多个 CSV 文件路径，或包含 CSV 文件的文件夹（不递归）；CSV 必填列：img1_path,img2_path,label"
    )
    parser.add_argument(
        "--output", default=OUTPUT_ROOT,
        help=f"结果根目录，默认 {OUTPUT_ROOT}"
    )
    parser.add_argument(
        "--clean", action="store_true",
        help="处理前删除 output/<run_name> 目录（谨慎使用）"
    )
    parser.add_argument(
        "--no-warmup", action="store_true",
        help="跳过正式计时前的预热（默认先用第一个 CSV 的第一组图像对预热一次）"
    )
    parser.add_argument(
        "--no-model-cache", action="store_true",
        help="禁用 circular_relitu 内部 DenseNet169 的进程级缓存"
    )
    parser.add_argument(
        "--scan-mode", choices=["original", "boxfilter"], default="boxfilter",
        help="滑窗方法：original=原始双层扫描，boxfilter=cv2.boxFilter候选+精确重算（默认）"
    )
    parser.add_argument(
        "--no-fast-scan", action="store_true",
        help="等价于 --scan-mode original（兼容旧参数）"
    )
    args = parser.parse_args()

    csv_paths = resolve_csv_inputs(args.csv)
    if not csv_paths:
        print("没有可处理的 CSV，退出。")
        return

    os.makedirs(args.output, exist_ok=True)
    model, net = load_models()

    # 先启用模型缓存，再预热；预热输出写临时目录后删除，不计入统计
    install_model_cache(enabled=not args.no_model_cache)
    scan_mode = "original" if args.no_fast_scan else args.scan_mode
    warmup_requested = not args.no_warmup
    warmup_ok = False
    if warmup_requested:
        warmup_ok = warmup_once(csv_paths[0], model, net, args.output, scan_mode=scan_mode)
    write_run_info(args.output, csv_paths,
                   warmup=warmup_requested,
                   warmup_ok=warmup_ok,
                   model_cache=not args.no_model_cache,
                   scan_mode=scan_mode)

    all_records = []
    used_run_names = set()
    for csv_path in csv_paths:
        stem = os.path.splitext(os.path.basename(csv_path))[0]
        run_name = stem
        i = 2
        while run_name in used_run_names:
            run_name = f"{stem}_{i}"
            i += 1
        used_run_names.add(run_name)
        all_records.extend(run_csv(csv_path, run_name, model, net, args.output,
                                   clean=args.clean, scan_mode=scan_mode))

    if all_records:
        df_all = pd.DataFrame(all_records)
        summary_cols = ["csv", "row", "pair_id", "label", "success", "is_success",
                        "time_circle_detect_s", "time_registration_s", "time_diff_s",
                        "time_identify_s", "time_total_s", "error"]
        summary_path = os.path.join(args.output, "time_all_summary.csv")
        df_all[summary_cols].to_csv(summary_path, index=False, encoding="utf-8-sig")
        print(f"\n全部耗时汇总已保存: {summary_path}")


if __name__ == "__main__":
    main()
