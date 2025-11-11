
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

from __future__ import absolute_import
import numpy as np
from . import kalman_filter
from . import linear_assignment
from . import iou_matching
from .track import Track, TrackState
from .linear_assignment import center_distance


class Tracker:
    """
    This is the multi-target tracker.

    Parameters
    ----------
    metric : nn_matching.NearestNeighborDistanceMetric
        A distance metric for measurement-to-track association.
    max_age : int
        Maximum number of missed misses before a track is deleted.
    n_init : int
        Number of consecutive detections before the track is confirmed. The
        track state is set to `Deleted` if a miss occurs within the first
        `n_init` frames.

    Attributes
    ----------
    metric : nn_matching.NearestNeighborDistanceMetric
        The distance metric used for measurement to track association.
    max_age : int
        Maximum number of missed misses before a track is deleted.
    n_init : int
        Number of frames that a track remains in initialization phase.
    kf : kalman_filter.KalmanFilter
        A Kalman filter to filter target trajectories in image space.
    tracks : List[Track]
        The list of active tracks at the current time step.

    """

    def __init__(self, metric, max_iou_distance=0.7, max_age=70, n_init=3, 
                 enforce_downward_motion=True, upward_velocity_threshold=-3.0):
        self.metric = metric
        self.max_iou_distance = max_iou_distance
        self.max_age = max_age
        self.n_init = n_init

        # 运动方向约束参数
        self.enforce_downward_motion = enforce_downward_motion  # 是否启用向下运动约束
        self.upward_velocity_threshold = upward_velocity_threshold  # 向上速度阈值，超过此值删除轨迹（像素/帧）

        self.kf = kalman_filter.KalmanFilter(enforce_downward_motion=enforce_downward_motion)
        self.tracks = []
        self._next_id = 1
        
        # 静止目标检测参数
        self.static_position_threshold = 5.0  # 位置变化阈值（像素）
        self.static_frames_threshold = 10     # 静止帧数阈值
        self.static_memory_frames = 20        # 记忆帧数
        self.static_filtered_regions = []     # 已过滤的静止区域
        self.static_detection_history = {}    # 检测历史记录
        self.static_region_timeout = 100      # 过滤区域超时帧数（如果该区域长时间没有检测到目标，则移除）
        self.current_frame = 0                # 当前帧数

    def predict(self):
        """Propagate track state distributions one time step forward.

        This function should be called once every time step, before `update`.
        """
        for track in self.tracks:
            track.predict(self.kf)

    def update(self, detections):
        """Perform measurement update and track management.

        Parameters
        ----------
        detections : List[deep_sort.detection.Detection]
            A list of detections at the current time step.

        """
        self.current_frame += 1
        
        # 更新过滤区域（移除超时的区域）
        self._update_filtered_regions()
        
        # 过滤静止目标
        filtered_detections = self._filter_static_objects(detections)
        
        # Run matching cascade.
        matches, unmatched_tracks, unmatched_detections = \
            self._match(filtered_detections)

        # Update track set.
        for track_idx, detection_idx in matches:
            self.tracks[track_idx].update(
                self.kf, filtered_detections[detection_idx])
            
            # 运动方向约束：检查更新后的轨迹是否明显向上运动
            if self.enforce_downward_motion:
                track = self.tracks[track_idx]
                vy = track.mean[5]  # y方向速度（索引5对应vy）
                if vy < self.upward_velocity_threshold:  # 如果速度明显向上
                    # 删除明显向上运动的轨迹
                    track.state = TrackState.Deleted
                    print(f"删除向上运动轨迹 ID={track.track_id}, vy={vy:.2f}")
        
        for track_idx in unmatched_tracks:
            self.tracks[track_idx].mark_missed()
        for detection_idx in unmatched_detections:
            self._initiate_track(filtered_detections[detection_idx])
        self.tracks = [t for t in self.tracks if not t.is_deleted()]

        # Update distance metric.
        active_targets = [t.track_id for t in self.tracks if t.is_confirmed()]
        features, targets = [], []
        for track in self.tracks:
            if not track.is_confirmed():
                continue
            features += track.features
            targets += [track.track_id for _ in track.features]
            track.features = []
        self.metric.partial_fit(
            np.asarray(features), np.asarray(targets), active_targets)

    def _match(self, detections):

        def gated_metric(tracks, dets, track_indices, detection_indices):
            features = np.array([dets[i].feature for i in detection_indices])
            targets = np.array([tracks[i].track_id for i in track_indices])
            cost_matrix = self.metric.distance(features, targets)
            cost_matrix = linear_assignment.gate_cost_matrix(
                self.kf, cost_matrix, tracks, dets, track_indices,
                detection_indices)

            return cost_matrix

        # Split track set into confirmed and unconfirmed tracks.
        confirmed_tracks = [
            i for i, t in enumerate(self.tracks) if t.is_confirmed()]
        unconfirmed_tracks = [
            i for i, t in enumerate(self.tracks) if not t.is_confirmed()]

        # Associate confirmed tracks using appearance features.
        matches_a, unmatched_tracks_a, unmatched_detections = \
            linear_assignment.matching_cascade(
                gated_metric, self.metric.matching_threshold, self.max_age,
                self.tracks, detections, confirmed_tracks)

        # Associate remaining tracks together with unconfirmed tracks using IOU.
        iou_track_candidates = unconfirmed_tracks + [
            k for k in unmatched_tracks_a if
            self.tracks[k].time_since_update == 1]
        unmatched_tracks_a = [
            k for k in unmatched_tracks_a if
            self.tracks[k].time_since_update != 1]
        matches_b, unmatched_tracks_b, unmatched_detections = \
            linear_assignment.min_cost_matching(
                iou_matching.iou_cost, self.max_iou_distance, self.tracks,
                detections, iou_track_candidates, unmatched_detections)

        matches = matches_a + matches_b
        unmatched_tracks = list(set(unmatched_tracks_a + unmatched_tracks_b))

        # --- 中心点距离补救匹配 ---
        center_dist_thresh = 30  # 你可以根据实际情况调整
        if unmatched_tracks and unmatched_detections:
            cost_matrix = center_distance(self.tracks, detections, unmatched_tracks, unmatched_detections)
            for i, track_idx in enumerate(unmatched_tracks[:]):
                min_j = np.argmin(cost_matrix[i])
                det_idx = unmatched_detections[min_j]
                dist = cost_matrix[i, min_j]
                if dist < center_dist_thresh:
                    matches.append((track_idx, det_idx))
                    # 提升track置信度
                    self.tracks[track_idx].hits += 1
                    self.tracks[track_idx].time_since_update = 0
            # 更新未匹配集合
            matched_tracks = [m[0] for m in matches]
            matched_dets = [m[1] for m in matches]
            unmatched_tracks = [t for t in unmatched_tracks if t not in matched_tracks]
            unmatched_detections = [d for d in unmatched_detections if d not in matched_dets]
        # --- end ---

        return matches, unmatched_tracks, unmatched_detections

    def _initiate_track(self, detection):
        mean, covariance = self.kf.initiate(detection.to_xyah())
        self.tracks.append(Track(
            mean, covariance, self._next_id, self.n_init, self.max_age,
            detection.feature))
        self._next_id += 1
    
    def _filter_static_objects(self, detections):
        """过滤静止目标"""
        filtered_detections = []
        
        for i, detection in enumerate(detections):
            # 获取检测框的中心点
            bbox = detection.to_tlbr()  # [x1, y1, x2, y2]
            center_x = (bbox[0] + bbox[2]) / 2
            center_y = (bbox[1] + bbox[3]) / 2
            
            # 检查是否在已过滤的静止区域
            if self._is_in_filtered_region(center_x, center_y):
                # 更新该区域的最后检测时间
                self._update_region_detection_time(center_x, center_y)
                continue
            
            # 更新检测历史
            if i not in self.static_detection_history:
                self.static_detection_history[i] = []
            
            self.static_detection_history[i].append({
                'center_x': center_x,
                'center_y': center_y,
                'frame': len(self.static_detection_history[i])
            })
            
            # 保持历史记录在指定长度内
            if len(self.static_detection_history[i]) > self.static_memory_frames:
                self.static_detection_history[i] = self.static_detection_history[i][-self.static_memory_frames:]
            
            # 检查是否为静止目标
            if self._is_static_object(i):
                # 添加到过滤区域
                self._add_filtered_region(center_x, center_y)
                print(f"过滤静止目标 - 位置: ({center_x:.1f}, {center_y:.1f})")
                continue
            
            filtered_detections.append(detection)
        
        return filtered_detections
    
    def _is_static_object(self, detection_id):
        """判断是否为静止目标"""
        if detection_id not in self.static_detection_history:
            return False
        
        history = self.static_detection_history[detection_id]
        if len(history) < self.static_frames_threshold:
            return False
        
        # 计算位置变化
        positions = [(h['center_x'], h['center_y']) for h in history]
        max_position_change = 0
        
        for i in range(1, len(positions)):
            dx = abs(positions[i][0] - positions[i-1][0])
            dy = abs(positions[i][1] - positions[i-1][1])
            max_position_change = max(max_position_change, dx, dy)
        
        # 如果位置变化小于阈值，认为是静止目标
        return max_position_change <= self.static_position_threshold
    
    def _is_in_filtered_region(self, center_x, center_y):
        """检查是否在已过滤的静止区域内"""
        for region in self.static_filtered_regions:
            distance = np.sqrt((center_x - region['center_x'])**2 + (center_y - region['center_y'])**2)
            if distance <= region['radius']:
                return True
        return False
    
    def _add_filtered_region(self, center_x, center_y):
        """添加过滤区域"""
        self.static_filtered_regions.append({
            'center_x': center_x,
            'center_y': center_y,
            'radius': 20,  # 固定半径20像素
            'created_frame': self.current_frame,  # 创建时的帧数
            'last_detected_frame': self.current_frame  # 最后检测到的帧数
        })
    
    def _update_filtered_regions(self):
        """更新过滤区域，移除超时的区域"""
        current_time = self.current_frame
        regions_to_remove = []
        
        for i, region in enumerate(self.static_filtered_regions):
            # 检查是否超时（长时间没有检测到目标）
            if current_time - region['last_detected_frame'] > self.static_region_timeout:
                regions_to_remove.append(i)
                print(f"移除超时过滤区域 - 位置: ({region['center_x']:.1f}, {region['center_y']:.1f}), 超时帧数: {current_time - region['last_detected_frame']}")
        
        # 从后往前移除，避免索引变化
        for i in reversed(regions_to_remove):
            del self.static_filtered_regions[i]
    
    def _update_region_detection_time(self, center_x, center_y):
        """更新过滤区域的最后检测时间"""
        for region in self.static_filtered_regions:
            distance = np.sqrt((center_x - region['center_x'])**2 + (center_y - region['center_y'])**2)
            if distance <= region['radius']:
                region['last_detected_frame'] = self.current_frame
                break
