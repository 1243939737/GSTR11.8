#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
import numpy as np
import cv2
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision.models import resnet50
import os

class Extractor:
    def __init__(self, model_path=None, use_cuda=True):
        self.device = torch.device('cuda' if use_cuda and torch.cuda.is_available() else 'cpu')
        
        # 使用预训练的ResNet50作为特征提取器
        self.model = resnet50(weights=None)  # 不自动下载权重
        # 加载本地权重
        if model_path and os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        else:
            # 如果指定路径不存在，尝试在deepsort_main目录下查找
            default_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 
                                      'resnet50-0676ba61.pth')
            if os.path.exists(default_path):
                self.model.load_state_dict(torch.load(default_path, map_location=self.device))
            else:
                raise FileNotFoundError("ResNet50 weights not found. Please specify the correct path.")
        
        # 移除最后的全连接层
        self.model = nn.Sequential(*list(self.model.children())[:-1])
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # 图像预处理
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((128, 64)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        self.size = (64, 128)

    def _preprocess(self, im_crops):
        """
        预处理图像
        1. 调整大小到 (64, 128)
        2. 转换为张量
        3. 标准化
        """
        im_batch = []
        for im in im_crops:
            im = self.transform(im)
            im_batch.append(im)

        im_batch = torch.stack(im_batch)
        return im_batch.to(self.device)

    def __call__(self, im_crops):
        """
        提取特征
        Args:
            im_crops: 图像列表，每个图像是一个numpy数组
        Returns:
            features: 特征向量，shape为 (N, 2048)
        """
        if len(im_crops) == 0:
            return np.array([])
            
        im_batch = self._preprocess(im_crops)
        
        with torch.no_grad():
            features = self.model(im_batch)
            features = features.squeeze()
            
        return features.cpu().numpy()
