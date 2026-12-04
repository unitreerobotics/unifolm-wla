# -*- coding: utf-8 -*-
import os

import numpy as np

# rt/lowstate 29 个电机通道(G1JointIndex 0~28)对应的 URDF 关节名
G1_LOWSTATE_JOINT_NAMES = [
    # 0~5 左腿
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    # 6~11 右腿
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    # 12~14 腰
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    # 15~21 左臂
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    # 22~28 右臂
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]

NUM_BODY_JOINTS = 29       # q29 的长度
EE_OFFSET_X = 0.05         # 末端 = 腕关节系沿自身 x 方向平移 0.05 米
EE_POSE_DIM = 18           # 输出维度: 左 xyz+rot6d(9) + 右 xyz+rot6d(9)

# 默认 URDF 路径(和本文件放在一起的 assets/ 目录下)
DEFAULT_URDF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "g1_body29_hand14.urdf")


class G1ForwardKinematics:
    """G1 正运动学: 构建一次 pinocchio 模型, 之后反复调用 compute_ee_pose。"""

    def __init__(self, urdf_path: str = DEFAULT_URDF):
        import pinocchio as pin
        self._pin = pin
        self.urdf_path_used = urdf_path
        if not os.path.isfile(urdf_path):
            raise FileNotFoundError(f"找不到 URDF 文件: {urdf_path}")
        # URDF 的根 link 是 pelvis, 构建出来的是固定基模型,
        # pinocchio 的世界系 = pelvis 系。模型里共 43 个转动关节: 29 个身体关节 + 14 个手指关节。
        self.model = pin.buildModelFromUrdf(urdf_path)
        self.data = self.model.createData()

        # ---- 按名字建立 [lowstate 下标 -> q 向量下标] 的映射 ----
        self.q_index = np.zeros(NUM_BODY_JOINTS, dtype=np.int64)
        for i, name in enumerate(G1_LOWSTATE_JOINT_NAMES):
            if not self.model.existJointName(name):
                raise KeyError(f"URDF 里没有关节 {name!r}(lowstate 下标 {i}), 请检查 {urdf_path}")
            joint = self.model.joints[self.model.getJointId(name)]
            if joint.nq != 1:
                raise ValueError(f"关节 {name!r} 不是单自由度转动关节(nq={joint.nq}), 映射假设不成立")
            self.q_index[i] = joint.idx_q
        if len(set(self.q_index.tolist())) != NUM_BODY_JOINTS:
            raise ValueError("29 个关节映射到了重复的 q 下标, URDF 不对")

        # 左右腕关节的编号, 和末端相对腕关节系的固定偏移(沿 x 平移 0.05 米, 旋转为单位阵)
        self.left_wrist_id = self.model.getJointId("left_wrist_yaw_joint")
        self.right_wrist_id = self.model.getJointId("right_wrist_yaw_joint")
        self.ee_offset = pin.SE3(np.eye(3), np.array([EE_OFFSET_X, 0.0, 0.0]))
        # 其余关节(14 个手指)置 0: 手指在手腕的"下游", 不影响腕/末端位姿
        self.q_full = pin.neutral(self.model)

    @staticmethod
    def rot6d(R: np.ndarray) -> np.ndarray:
        """旋转矩阵 -> 6 维表示: 前两列按列展开 [R00, R10, R20, R01, R11, R21]。"""
        return np.concatenate([R[:, 0], R[:, 1]])

    def compute_one(self, q29: np.ndarray) -> np.ndarray:
        """单帧 FK: q29 (29,) -> (18,) [左 xyz+rot6d, 右 xyz+rot6d](pelvis 系)。"""
        pin = self._pin
        self.q_full[self.q_index] = q29
        pin.forwardKinematics(self.model, self.data, self.q_full)
        out = np.empty(EE_POSE_DIM, dtype=np.float64)
        for k, wrist_id in enumerate((self.left_wrist_id, self.right_wrist_id)):
            ee = self.data.oMi[wrist_id] * self.ee_offset   # 腕关节系位姿 × 固定偏移 = 末端位姿
            out[9 * k: 9 * k + 3] = ee.translation
            out[9 * k + 3: 9 * k + 9] = self.rot6d(ee.rotation)
        return out

    def compute_ee_pose(self, q: np.ndarray) -> np.ndarray:
        """
        正运动学主入口。
            输入 (29,)   -> 输出 (18,)
            输入 (N, 29) -> 输出 (N, 18)  (逐帧循环, pinocchio 单帧 FK 约 20 微秒, 够快)
        """
        q = np.asarray(q, dtype=np.float64)
        if q.ndim == 1:
            if q.shape[0] != NUM_BODY_JOINTS:
                raise ValueError(f"q29 应是 {NUM_BODY_JOINTS} 维, 现在是 {q.shape[0]} 维")
            return self.compute_one(q)
        if q.ndim == 2 and q.shape[1] == NUM_BODY_JOINTS:
            out = np.empty((q.shape[0], EE_POSE_DIM), dtype=np.float64)
            for i in range(q.shape[0]):
                out[i] = self.compute_one(q[i])
            return out
        raise ValueError(f"q 的形状应是 (29,) 或 (N, 29), 现在是 {q.shape}")


# ---- 模块级惰性单例: 每个进程第一次调用时才构建模型(pinocchio 模型不能 pickle, 不能跨进程传递) ----
_FK: G1ForwardKinematics | None = None


def compute_ee_pose(q: np.ndarray, urdf_path: str = DEFAULT_URDF) -> np.ndarray:
    """模块级便捷入口: compute_ee_pose(q29 (29,) 或 (N,29)) -> (18,) 或 (N,18)。"""
    global _FK
    if _FK is None or _FK.urdf_path_used != urdf_path:
        _FK = G1ForwardKinematics(urdf_path)
    return _FK.compute_ee_pose(q)


if __name__ == "__main__":
    # 直接运行本文件: 打印零位姿态下左右末端的位姿, 肉眼检查对称性(y 坐标符号相反, x/z 相同)
    np.set_printoptions(precision=4, suppress=True)
    pose = compute_ee_pose(np.zeros(NUM_BODY_JOINTS))
    print("零位姿态 左末端 xyz:", pose[0:3], " rot6d:", pose[3:9])
    print("零位姿态 右末端 xyz:", pose[9:12], " rot6d:", pose[12:18])
