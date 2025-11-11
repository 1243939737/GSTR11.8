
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
import scipy.linalg


chi2inv95 = {
    1: 3.8415,
    2: 5.9915,
    3: 7.8147,
    4: 9.4877,
    5: 11.070,
    6: 12.592,
    7: 14.067,
    8: 15.507,
    9: 16.919}


class KalmanFilter:
    """
    改进版卡尔曼滤波器，状态为[x, y, s, r, vx, vy, vs, vr]。
    观测为[x, y, s, r]，适合油滴运动和形变建模。
    添加了向下运动方向约束（vy > 0）。
    """
    def __init__(self, enforce_downward_motion=True, upward_penalty_factor=2.0):
        ndim, dt = 4, 1.
        # 状态: [x, y, s, r, vx, vy, vs, vr]
        self._motion_mat = np.eye(2 * ndim, 2 * ndim)
        for i in range(ndim):
            self._motion_mat[i, ndim + i] = dt
        self._update_mat = np.eye(ndim, 2 * ndim)
        # 噪声参数恢复为原始DeepSORT设置
        self._std_weight_position = 1. / 20
        self._std_weight_velocity = 1. / 160
        
        # 运动方向约束参数
        self.enforce_downward_motion = enforce_downward_motion  # 是否启用向下运动约束
        self.upward_penalty_factor = upward_penalty_factor      # 向上运动时的惩罚因子（增加不确定性）

    def initiate(self, measurement):
        # measurement: [x, y, s, r]
        mean_pos = measurement
        mean_vel = np.zeros_like(mean_pos)
        mean = np.r_[mean_pos, mean_vel]
        std = [
            2 * self._std_weight_position * measurement[2],  # x
            2 * self._std_weight_position * measurement[2],  # y
            1e-2,                                            # s
            2 * self._std_weight_position * measurement[2],  # r
            10 * self._std_weight_velocity * measurement[2], # vx
            10 * self._std_weight_velocity * measurement[2], # vy
            1e-5,                                            # vs
            10 * self._std_weight_velocity * measurement[2]  # vr
        ]
        covariance = np.diag(np.square(std))
        return mean, covariance

    def predict(self, mean, covariance):
        std_pos = [
            self._std_weight_position * mean[2],
            self._std_weight_position * mean[2],
            1e-2,
            self._std_weight_position * mean[2]
        ]
        std_vel = [
            self._std_weight_velocity * mean[2],
            self._std_weight_velocity * mean[2],
            1e-5,
            self._std_weight_velocity * mean[2]
        ]
        
        # 运动方向约束：如果启用且当前速度向上（vy < 0），增加y方向速度的不确定性
        if self.enforce_downward_motion:
            vy = mean[5]  # 当前y方向速度（索引5对应vy）
            if vy < 0:  # 向上运动
                # 增加y方向速度的噪声，使向上运动的不确定性更大
                std_vel[1] *= self.upward_penalty_factor
        
        motion_cov = np.diag(np.square(np.r_[std_pos, std_vel]))
        mean = np.dot(self._motion_mat, mean)
        covariance = np.linalg.multi_dot((self._motion_mat, covariance, self._motion_mat.T)) + motion_cov
        
        # 可选：对预测后的速度进行软约束（如果预测的vy明显为负，轻微调整）
        if self.enforce_downward_motion:
            predicted_vy = mean[5]
            if predicted_vy < -1.0:  # 如果预测的vy明显向上（小于-1像素/帧）
                # 软约束：轻微向0调整，但不强制为0（允许小幅波动）
                mean[5] = predicted_vy * 0.5  # 将向上速度减半
        
        return mean, covariance

    def project(self, mean, covariance):
        std = [
            self._std_weight_position * mean[2],
            self._std_weight_position * mean[2],
            1e-1,
            self._std_weight_position * mean[2]
        ]
        innovation_cov = np.diag(np.square(std))
        mean = np.dot(self._update_mat, mean)
        covariance = np.linalg.multi_dot((self._update_mat, covariance, self._update_mat.T))
        return mean, covariance + innovation_cov

    def update(self, mean, covariance, measurement):
        projected_mean, projected_cov = self.project(mean, covariance)
        chol_factor, lower = scipy.linalg.cho_factor(
            projected_cov, lower=True, check_finite=False)
        kalman_gain = scipy.linalg.cho_solve(
            (chol_factor, lower), np.dot(covariance, self._update_mat.T).T,
            check_finite=False).T
        innovation = measurement - projected_mean
        new_mean = mean + np.dot(innovation, kalman_gain.T)
        new_covariance = covariance - np.linalg.multi_dot((
            kalman_gain, projected_cov, kalman_gain.T))
        
        # 运动方向约束：更新后如果vy明显向上，增加其不确定性
        if self.enforce_downward_motion:
            updated_vy = new_mean[5]
            if updated_vy < -2.0:  # 如果更新后的vy明显向上（小于-2像素/帧）
                # 增加y方向速度的协方差，表示对向上运动的不确定性更大
                new_covariance[5, 5] *= (1.0 + self.upward_penalty_factor * 0.5)
                # 可选：轻微调整速度，但不强制（允许检测器纠正）
                # new_mean[5] = max(updated_vy, -1.0)  # 限制向上速度不超过-1
        
        return new_mean, new_covariance

    def gating_distance(self, mean, covariance, measurements, only_position=False):
        mean, covariance = self.project(mean, covariance)
        if only_position:
            mean, covariance = mean[:2], covariance[:2, :2]
            measurements = measurements[:, :2]
        cholesky_factor = np.linalg.cholesky(covariance)
        d = measurements - mean
        z = scipy.linalg.solve_triangular(
            cholesky_factor, d.T, lower=True, check_finite=False,
            overwrite_b=True)
        squared_maha = np.sum(z * z, axis=0)
        return squared_maha
