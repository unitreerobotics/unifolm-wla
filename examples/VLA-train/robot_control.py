# -*- coding: utf-8 -*-
"""
robot_control.py —— 和 Unitree G1 真机通信工具类, 供 deploy.py 使用。

末端执行器(EEF)一览(每侧维度 d, 状态/动作里按 [左手 d 维, 右手 d 维] 拼接, 左在前):
    dex1 / dex1_internal: d=1, 电机弧度, 0=闭合, 约 5.4=全开(二者数据一样, 只是驱动接口不同)
    dex3:                 d=7, 电机弧度(左右手关节命名顺序不同, 但都按 0..6 号电机顺序读写)
    inspire_ftp / dfx:    d=6, 归一化 [0,1], 1=全开 0=全闭(二者数据一样, 只是 DDS 话题/消息不同)
    brainco:              d=6, 归一化 [0,1], 0=全开 1=全闭(极性和 inspire 相反!)
统一接口: get_state() 返回 (2d,) 当前位置, set_target((2d,)) 设置目标, available 属性表示是否收到过状态。
用 make_eef_controller(eef, ...) 工厂函数按名称创建, 不用记类名。

依赖:
    unitree_sdk2py (DDS 通信, 来自 https://github.com/unitreerobotics/unitree_sdk2_python)
    pyzmq + opencv (接收图像)
    pin (pinocchio, 可选, 用于重力补偿; 没装也能跑, 只是力矩前馈为 0)
"""

import os
import time
import threading
from enum import IntEnum

import numpy as np


# =============================================================================
# 1. G1 关节编号
# =============================================================================
class G1JointIndex(IntEnum):
    """G1(29 自由度版本) 全身 35 个电机通道里各关节的编号。"""
    # 左腿
    LeftHipPitch = 0; LeftHipRoll = 1; LeftHipYaw = 2; LeftKnee = 3; LeftAnklePitch = 4; LeftAnkleRoll = 5
    # 右腿
    RightHipPitch = 6; RightHipRoll = 7; RightHipYaw = 8; RightKnee = 9; RightAnklePitch = 10; RightAnkleRoll = 11
    # 腰
    WaistYaw = 12; WaistRoll = 13; WaistPitch = 14
    # 左臂
    LeftShoulderPitch = 15; LeftShoulderRoll = 16; LeftShoulderYaw = 17; LeftElbow = 18
    LeftWristRoll = 19; LeftWristPitch = 20; LeftWristYaw = 21
    # 右臂
    RightShoulderPitch = 22; RightShoulderRoll = 23; RightShoulderYaw = 24; RightElbow = 25
    RightWristRoll = 26; RightWristPitch = 27; RightWristYaw = 28
    # 29~34 未使用, 其中 29 在运动模式下用作"手臂控制权重"
    NotUsed0 = 29


# 双臂 14 个关节, 顺序和数据集里 observation.state 的前 14 维一致
ARM_JOINTS = [
    G1JointIndex.LeftShoulderPitch, G1JointIndex.LeftShoulderRoll, G1JointIndex.LeftShoulderYaw, G1JointIndex.LeftElbow,
    G1JointIndex.LeftWristRoll, G1JointIndex.LeftWristPitch, G1JointIndex.LeftWristYaw,
    G1JointIndex.RightShoulderPitch, G1JointIndex.RightShoulderRoll, G1JointIndex.RightShoulderYaw, G1JointIndex.RightElbow,
    G1JointIndex.RightWristRoll, G1JointIndex.RightWristPitch, G1JointIndex.RightWristYaw,
]
WRIST_JOINTS = {G1JointIndex.LeftWristRoll, G1JointIndex.LeftWristPitch, G1JointIndex.LeftWristYaw,
                G1JointIndex.RightWristRoll, G1JointIndex.RightWristPitch, G1JointIndex.RightWristYaw}
# "弱电机"(小功率电机), 锁定时用较小的 kp
WEAK_JOINTS = {G1JointIndex.LeftAnklePitch, G1JointIndex.RightAnklePitch,
               G1JointIndex.LeftShoulderPitch, G1JointIndex.LeftShoulderRoll, G1JointIndex.LeftShoulderYaw, G1JointIndex.LeftElbow,
               G1JointIndex.RightShoulderPitch, G1JointIndex.RightShoulderRoll, G1JointIndex.RightShoulderYaw, G1JointIndex.RightElbow}

# URDF 里双臂关节的名字(顺序同 ARM_JOINTS), 用于重力补偿
ARM_JOINT_NAMES_URDF = [
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]

# 每侧末端维度(手指/夹爪自由度)。状态/动作里末端部分共 2d 维: [左手 d 维, 右手 d 维]。
EEF_DIM_PER_SIDE = {"dex1": 1, "dex1_internal": 1, "dex3": 7, "inspire_ftp": 6, "inspire_dfx": 6, "brainco": 6}

_dds_initialized = False


def init_dds(network_interface: str | None = None, simulation: bool = False):
    """初始化 DDS 通信(整个进程只需要调用一次)。"""
    global _dds_initialized
    if _dds_initialized:
        return
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    ChannelFactoryInitialize(1 if simulation else 0, network_interface)
    _dds_initialized = True


# =============================================================================
# 2. 双臂控制
# =============================================================================
class G1ArmController:
    """
    控制 G1 的两条手臂(14 个关节), 其余关节锁定在当前位置。

    工作方式:
        - 一个后台线程不停订阅 rt/lowstate, 保存最新的全身关节角度;
        - 另一个后台线程以 250Hz 不停发布 rt/lowcmd(调试模式)或 rt/arm_sdk(运动模式);
        - 外部只需调用 set_arm_target(q, tau) 更新目标, 发布线程会自动限速平滑地跟过去。
    """

    def __init__(self, motion_mode: bool = False, network_interface: str | None = None, simulation: bool = False):
        from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.utils.crc import CRC

        print("[G1ArmController] 初始化 ...")
        self.motion_mode = motion_mode
        self.control_dt = 1.0 / 250.0          # 发布频率 250Hz
        self.arm_velocity_limit = 20.0         # 关节最大速度 rad/s, 用于限速, 让动作平滑安全
        self.kp_high, self.kd_high = 300.0, 3.0   # 锁定大电机(腿/腰)的 PD 增益
        self.kp_low, self.kd_low = 80.0, 3.0      # 手臂大关节 / 弱电机
        self.kp_wrist, self.kd_wrist = 40.0, 1.5  # 手腕小电机

        init_dds(network_interface, simulation)
        self.publisher = ChannelPublisher("rt/arm_sdk" if motion_mode else "rt/lowcmd", LowCmd_)
        self.publisher.Init()
        self.subscriber = ChannelSubscriber("rt/lowstate", LowState_)
        self.subscriber.Init()

        # ---- 订阅线程 ----
        self._lock = threading.Lock()
        self._all_q = None      # (35,) 全身关节角度
        self._all_dq = None     # (35,) 全身关节速度
        self._mode_machine = 0
        threading.Thread(target=self._subscribe_loop, daemon=True).start()
        while self._all_q is None:
            print("[G1ArmController] 等待接收机器人状态(rt/lowstate) ...")
            time.sleep(0.5)
        print("[G1ArmController] 已收到机器人状态, 当前双臂角度:", np.round(self.get_arm_q(), 3))

        # ---- 初始化控制消息: 所有关节锁定在当前位置 ----
        self.crc = CRC()
        self.msg = unitree_hg_msg_dds__LowCmd_()
        self.msg.mode_pr = 0
        self.msg.mode_machine = self._mode_machine
        all_q = self.get_all_q()
        for j in range(35):   # 35 个电机通道全部设置(29~34 虽然没用到, 也和原工程一样锁定在当前值)
            cmd = self.msg.motor_cmd[j]
            cmd.mode = 1
            if j in ARM_JOINTS:
                cmd.kp, cmd.kd = (self.kp_wrist, self.kd_wrist) if j in WRIST_JOINTS else (self.kp_low, self.kd_low)
            else:
                cmd.kp, cmd.kd = (self.kp_low, self.kd_low) if j in WEAK_JOINTS else (self.kp_high, self.kd_high)
            cmd.q = float(all_q[j])
            cmd.dq, cmd.tau = 0.0, 0.0

        # 目标值初始化为当前位置, 保证启动时手臂不动
        self.q_target = self.get_arm_q()
        self.tau_target = np.zeros(14)
        threading.Thread(target=self._publish_loop, daemon=True).start()
        print("[G1ArmController] 初始化完成, 手臂已可控。")

    # ---------- 状态读取 ----------
    def _subscribe_loop(self):
        while True:
            msg = self.subscriber.Read()
            if msg is not None:
                q = np.array([msg.motor_state[i].q for i in range(35)])
                dq = np.array([msg.motor_state[i].dq for i in range(35)])
                with self._lock:
                    self._all_q, self._all_dq, self._mode_machine = q, dq, msg.mode_machine
            time.sleep(0.002)

    def get_all_q(self) -> np.ndarray:
        with self._lock:
            return self._all_q.copy()

    def get_arm_q(self) -> np.ndarray:
        """返回双臂 14 个关节的当前角度(顺序同数据集 state 前 14 维)。"""
        return self.get_all_q()[[int(j) for j in ARM_JOINTS]]

    def get_arm_dq(self) -> np.ndarray:
        with self._lock:
            return self._all_dq[[int(j) for j in ARM_JOINTS]].copy()

    # ---------- 指令发布 ----------
    def _publish_loop(self):
        if self.motion_mode:
            # 运动模式下, 这个通道的 q 作为"手臂控制权重": 1 表示手臂完全由我们控制
            self.msg.motor_cmd[G1JointIndex.NotUsed0].q = 1.0
        while True:
            t0 = time.time()
            with self._lock:
                q_target, tau_target = self.q_target.copy(), self.tau_target.copy()
            # 限速: 一个周期内任意关节最多移动 velocity_limit * dt, 其余关节按比例缩放
            current = self.get_arm_q()
            delta = q_target - current
            scale = np.max(np.abs(delta)) / (self.arm_velocity_limit * self.control_dt)
            q_cmd = current + delta / max(scale, 1.0)
            for i, j in enumerate(ARM_JOINTS):
                self.msg.motor_cmd[j].q = float(q_cmd[i])
                self.msg.motor_cmd[j].dq = 0.0
                self.msg.motor_cmd[j].tau = float(tau_target[i])
            self.msg.crc = self.crc.Crc(self.msg)
            self.publisher.Write(self.msg)
            time.sleep(max(0.0, self.control_dt - (time.time() - t0)))

    def set_arm_target(self, q_target: np.ndarray, tau_target: np.ndarray | None = None):
        """设置双臂目标角度(14,) 和前馈力矩(14,)。"""
        with self._lock:
            self.q_target = np.asarray(q_target, dtype=np.float64).copy()
            self.tau_target = np.zeros(14) if tau_target is None else np.asarray(tau_target, dtype=np.float64).copy()

    def move_to(self, q_goal: np.ndarray, duration: float = 3.0, gravity=None):
        """用线性插值在 duration 秒内平滑地把手臂移动到 q_goal(用于回到起始姿态)。"""
        q_start = self.get_arm_q()
        n = int(duration * 50)
        for i in range(1, n + 1):
            q = q_start + (np.asarray(q_goal) - q_start) * i / n
            self.set_arm_target(q, gravity.compute(q) if gravity is not None else None)
            time.sleep(duration / n)

    def release_motion_mode(self):
        """运动模式下退出时把手臂控制权重慢慢降到 0, 把手臂交还给机器人自己的控制器。"""
        if self.motion_mode:
            for w in np.linspace(1, 0, 101):
                self.msg.motor_cmd[G1JointIndex.NotUsed0].q = float(w)
                time.sleep(0.02)


# =============================================================================
# 3. Dex1 夹爪控制
# =============================================================================
class Dex1GripperController:
    """
    Dex1 夹爪(左右各一个电机)。
    订阅 rt/dex1/left/state、rt/dex1/right/state 得到当前开合位置 q(弧度, 0 = 闭合, 约 5.4 = 全开),
    向 rt/dex1/left/cmd、rt/dex1/right/cmd 发布目标 q。
    数据集里 observation.state / action 的最后两维就是 [左夹爪 q, 右夹爪 q]。
    """
    Q_MIN, Q_MAX = 0.0, 5.4   # 电机转 5.4 弧度对应滑轨开合 9cm

    def __init__(self, network_interface: str | None = None, simulation: bool = False, fps: float = 200.0):
        from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorCmds_, MotorStates_
        from unitree_sdk2py.idl.default import unitree_go_msg_dds__MotorCmd_

        print("[Dex1GripperController] 初始化 ...")
        init_dds(network_interface, simulation)
        self.fps = fps
        self.pub = {}
        self.sub = {}
        for side in ("left", "right"):
            self.pub[side] = ChannelPublisher(f"rt/dex1/{side}/cmd", MotorCmds_)
            self.pub[side].Init()
            self.sub[side] = ChannelSubscriber(f"rt/dex1/{side}/state", MotorStates_)
            self.sub[side].Init()

        self._lock = threading.Lock()
        self._state = None          # (2,) [左, 右] 当前位置
        threading.Thread(target=self._subscribe_loop, daemon=True).start()
        while self._state is None:
            print("[Dex1GripperController] 等待接收夹爪状态 ...")
            time.sleep(0.5)

        # 控制消息
        self.msgs = {}
        for side in ("left", "right"):
            m = MotorCmds_()
            m.cmds = [unitree_go_msg_dds__MotorCmd_()]
            m.cmds[0].dq, m.cmds[0].tau, m.cmds[0].kp, m.cmds[0].kd = 0.0, 0.0, 5.0, 0.05
            self.msgs[side] = m
        self.target = self.get_state()   # 初始目标 = 当前位置
        threading.Thread(target=self._publish_loop, daemon=True).start()
        print("[Dex1GripperController] 初始化完成, 当前夹爪位置:", np.round(self.target, 3))

    def _subscribe_loop(self):
        while True:
            l, r = self.sub["left"].Read(), self.sub["right"].Read()
            if l is not None and r is not None and len(l.states) > 0 and len(r.states) > 0:
                with self._lock:
                    self._state = np.array([l.states[0].q, r.states[0].q])
            time.sleep(0.002)

    def _publish_loop(self):
        while True:
            t0 = time.time()
            with self._lock:
                target = self.target.copy()
            for i, side in enumerate(("left", "right")):
                self.msgs[side].cmds[0].q = float(target[i])
                self.pub[side].Write(self.msgs[side])
            time.sleep(max(0.0, 1.0 / self.fps - (time.time() - t0)))

    def get_state(self) -> np.ndarray:
        """返回 [左夹爪 q, 右夹爪 q]。"""
        with self._lock:
            return self._state.copy()

    def set_target(self, target: np.ndarray):
        """设置 [左, 右] 夹爪目标位置, 会被限制在 [Q_MIN, Q_MAX] 范围内。"""
        with self._lock:
            self.target = np.clip(np.asarray(target, dtype=np.float64), self.Q_MIN, self.Q_MAX)


# =============================================================================
# 4. Dex1 内置版夹爪(dex1_internal)
# =============================================================================
class Dex1InternalGripper:
    """
    新版"内走线"Dex1 夹爪。和旧版(外接)Dex1 的区别只在驱动接口:
        - 它没有独立的 rt/dex1/* 话题, 指令发到 rt/hand_sdk(一条消息带 4 个电机指令, 0 号是左夹爪, 2 号是右夹爪);
        - 当前位置直接从全身状态 rt/lowstate 的电机 31(左)/33(右) 读取;
        - rt/hand_sdk 必须像"心跳"一样持续发送, cmds[0].mode 里存"控制权重"(0~100, 100=完全由我们控制),
          停止发送或权重为 0 时机器人自己的程序会收回夹爪控制权。
    数据集里 dex1 和 dex1_internal 的数值完全一样(电机弧度, 0=闭合, 约 5.4=全开), 训练无差别, 只有部署时选哪个类的区别。
    """
    Q_MIN, Q_MAX = 0.05, 5.4                  # 电机 q 的安全范围(弧度)
    LEFT_MOTOR, RIGHT_MOTOR = 31, 33          # rt/lowstate 里左右夹爪电机的下标
    CMD_LEFT, CMD_RIGHT = 0, 2                # rt/hand_sdk 的 4 个电机指令里, 0 是左夹爪, 2 是右夹爪
    STEP_LIMIT = 0.18                         # 每个发布周期目标最多向前走 0.18 rad(防跳变, 和采集端一致)

    def __init__(self, network_interface: str | None = None, simulation: bool = False, fps: float = 50.0):
        from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorCmds_
        from unitree_sdk2py.idl.default import unitree_go_msg_dds__MotorCmd_

        print("[Dex1InternalGripper] 初始化 ...")
        init_dds(network_interface, simulation)
        self.fps = fps
        self.pub = ChannelPublisher("rt/hand_sdk", MotorCmds_)
        self.pub.Init()
        self.sub = ChannelSubscriber("rt/lowstate", LowState_)
        self.sub.Init(self._on_lowstate, 10)

        self._lock = threading.Lock()
        self._state = None                     # (2,) [左, 右] 当前电机角度(弧度)
        while self._state is None:
            print("[Dex1InternalGripper] 等待接收机器人状态(rt/lowstate) ...")
            time.sleep(0.5)

        # 控制消息: 4 个电机指令, 只有 0(左)/2(右) 两个有用
        self.msg = MotorCmds_()
        self.msg.cmds = [unitree_go_msg_dds__MotorCmd_() for _ in range(4)]
        for i in (self.CMD_LEFT, self.CMD_RIGHT):
            self.msg.cmds[i].kp, self.msg.cmds[i].kd = 3.0, 0.5
        self.target = self.get_state()         # 初始目标 = 当前位置(防止一上电就乱动)
        self._cmd_q = self.get_state()         # 发布线程实际下发的 q(向 target 限速逼近)
        self.weight = 0.0                      # 控制权重, 初始 0 = 还没接管
        self._running = True
        threading.Thread(target=self._publish_loop, daemon=True).start()
        print("[Dex1InternalGripper] 初始化完成, 当前夹爪位置:", np.round(self.target, 3), "(权重 0, 尚未接管)")

    def _on_lowstate(self, msg):
        if len(msg.motor_state) > self.RIGHT_MOTOR:
            state = np.array([msg.motor_state[self.LEFT_MOTOR].q, msg.motor_state[self.RIGHT_MOTOR].q])
            with self._lock:
                self._state = state

    def _publish_loop(self):
        while self._running:
            t0 = time.time()
            with self._lock:
                target, weight = self.target.copy(), self.weight
            # 限幅: 每个周期最多向目标移动 STEP_LIMIT 弧度, 避免模型输出跳变时夹爪猛动
            self._cmd_q = np.clip(target, self._cmd_q - self.STEP_LIMIT, self._cmd_q + self.STEP_LIMIT)
            self.msg.cmds[0].mode = int(weight * 100)       # 控制权重写在 cmds[0].mode 里(0~100)
            for i, motor in enumerate((self.CMD_LEFT, self.CMD_RIGHT)):
                self.msg.cmds[motor].q = float(self._cmd_q[i])
                self.msg.cmds[motor].dq = 0.0
                self.msg.cmds[motor].tau = 0.0
            self.pub.Write(self.msg)
            time.sleep(max(0.0, 1.0 / self.fps - (time.time() - t0)))

    @property
    def available(self) -> bool:
        """是否已经收到过夹爪状态。"""
        with self._lock:
            return self._state is not None

    def get_state(self) -> np.ndarray:
        """返回 [左夹爪 q, 右夹爪 q](电机弧度, 和数据集同域)。"""
        with self._lock:
            return self._state.copy()

    def set_target(self, target: np.ndarray):
        """设置 [左, 右] 夹爪目标位置(电机弧度), 会被限制在 [Q_MIN, Q_MAX] 范围内。"""
        with self._lock:
            self.target = np.clip(np.asarray(target, dtype=np.float64), self.Q_MIN, self.Q_MAX)

    def take_over(self, duration: float = 0.5):
        """用 duration 秒把控制权重平滑地升到 1(开始控制前必须调用, 否则指令不生效)。"""
        self._ramp_weight(1.0, duration)
        print("[Dex1InternalGripper] 已接管夹爪控制权。")

    def release(self, duration: float = 0.5):
        """用 duration 秒把控制权重平滑地降到 0, 把夹爪交还给机器人自己的程序(退出前调用)。"""
        self._ramp_weight(0.0, duration)
        print("[Dex1InternalGripper] 已交还夹爪控制权。")

    def _ramp_weight(self, target: float, duration: float):
        start = self.weight
        n = 20
        for i in range(1, n + 1):
            with self._lock:
                self.weight = float(np.clip(start + (target - start) * i / n, 0.0, 1.0))
            time.sleep(duration / n)

    def stop(self):
        self._running = False


# =============================================================================
# 5. Dex3 三指灵巧手
# =============================================================================
class Dex3Controller:
    """
    Unitree Dex3-1 三指灵巧手(左右各 7 个电机, 共 14 维, 数值是电机弧度, 不归一化)。
    订阅 rt/dex3/{left,right}/state(unitree_hg HandState_), 发布 rt/dex3/{left,right}/cmd(HandCmd_)。
    注意: 左右手的关节"命名顺序"不同(左手是 拇指x3+中指x2+食指x2, 右手是 拇指x3+食指x2+中指x2),
    但数据集和这里都直接按 0..6 号电机顺序读写, 不需要做任何换序。
    每个电机的 mode 字节是 RIS 格式: 低 4 位是电机 ID, 0x10 位是"位置控制使能", 即 mode = 0x10 | i。
    """
    NUM_MOTORS = 7                      # 每只手 7 个电机
    KP, KD = 1.5, 0.2                   # 位置环增益(照抄 unitree_lerobot 的 Dex3_1_Controller)

    def __init__(self, network_interface: str | None = None, simulation: bool = False, fps: float = 100.0):
        from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import HandCmd_, HandState_
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__HandCmd_

        print("[Dex3Controller] 初始化 ...")
        init_dds(network_interface, simulation)
        self.fps = fps
        self.pub, self.sub = {}, {}
        for side in ("left", "right"):
            self.pub[side] = ChannelPublisher(f"rt/dex3/{side}/cmd", HandCmd_)
            self.pub[side].Init()
            self.sub[side] = ChannelSubscriber(f"rt/dex3/{side}/state", HandState_)
            self.sub[side].Init()

        self._lock = threading.Lock()
        self._state = None                  # (14,) [左手 7, 右手 7] 当前角度
        threading.Thread(target=self._subscribe_loop, daemon=True).start()
        while self._state is None:
            print("[Dex3Controller] 等待接收灵巧手状态(rt/dex3/*/state) ...")
            time.sleep(0.5)

        # 控制消息: 默认构造的 HandCmd_ 自带 7 个电机指令
        self.msgs = {}
        for side in ("left", "right"):
            m = unitree_hg_msg_dds__HandCmd_()
            for i in range(self.NUM_MOTORS):
                m.motor_cmd[i].mode = 0x10 | i          # RIS mode: 使能位置控制 + 电机 ID
                m.motor_cmd[i].kp, m.motor_cmd[i].kd = self.KP, self.KD
                m.motor_cmd[i].dq, m.motor_cmd[i].tau = 0.0, 0.0
            self.msgs[side] = m
        self.target = self.get_state()      # 初始目标 = 当前位置
        threading.Thread(target=self._publish_loop, daemon=True).start()
        print("[Dex3Controller] 初始化完成, 当前手指角度:", np.round(self.target, 2))

    def _subscribe_loop(self):
        while True:
            l, r = self.sub["left"].Read(), self.sub["right"].Read()
            if l is not None and r is not None:
                state = np.array([l.motor_state[i].q for i in range(self.NUM_MOTORS)] +
                                 [r.motor_state[i].q for i in range(self.NUM_MOTORS)])
                with self._lock:
                    self._state = state
            time.sleep(0.002)

    def _publish_loop(self):
        while True:
            t0 = time.time()
            with self._lock:
                target = self.target.copy()
            for k, side in enumerate(("left", "right")):
                for i in range(self.NUM_MOTORS):
                    self.msgs[side].motor_cmd[i].q = float(target[k * self.NUM_MOTORS + i])
                self.pub[side].Write(self.msgs[side])
            time.sleep(max(0.0, 1.0 / self.fps - (time.time() - t0)))

    @property
    def available(self) -> bool:
        with self._lock:
            return self._state is not None

    def get_state(self) -> np.ndarray:
        """返回 (14,) 当前手指角度 = [左手 0..6 号电机, 右手 0..6 号电机](弧度)。"""
        with self._lock:
            return self._state.copy()

    def set_target(self, target: np.ndarray):
        """设置 (14,) 手指目标角度(弧度), 顺序同 get_state。"""
        target = np.asarray(target, dtype=np.float64).reshape(-1)
        if target.shape[0] != 2 * self.NUM_MOTORS:
            raise ValueError(f"dex3 目标必须是 {2 * self.NUM_MOTORS} 维, 现在是 {target.shape[0]} 维")
        with self._lock:
            self.target = target.copy()


# =============================================================================
# 6. BrainCo 灵巧手
# =============================================================================
class BraincoController:
    """
    BrainCo Revolimb 灵巧手(左右各 6 个电机, 共 12 维)。
    数值已经是归一化的 [0,1]: 0=全开, 1=全闭(注意极性和 inspire 相反!), 数据集里存的就是这个值。
    订阅 rt/brainco/{left,right}/state(MotorStates_ 6 路), 发布 rt/brainco/{left,right}/cmd(MotorCmds_ 6 路)。
    指令只需要设置 q; dq 当"速度"用, 初始化时全部设 1.0(全速), 不设 kp/kd/tau/mode。
    电机顺序: 0=拇指弯曲, 1=拇指侧摆(对掌), 2=食指, 3=中指, 4=无名指, 5=小指(左右同序)。
    """
    NUM_MOTORS = 6

    def __init__(self, network_interface: str | None = None, simulation: bool = False, fps: float = 100.0):
        from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorCmds_, MotorStates_
        from unitree_sdk2py.idl.default import unitree_go_msg_dds__MotorCmd_

        print("[BraincoController] 初始化 ...")
        init_dds(network_interface, simulation)
        self.fps = fps
        self.pub, self.sub = {}, {}
        for side in ("left", "right"):
            self.pub[side] = ChannelPublisher(f"rt/brainco/{side}/cmd", MotorCmds_)
            self.pub[side].Init()
            self.sub[side] = ChannelSubscriber(f"rt/brainco/{side}/state", MotorStates_)
            self.sub[side].Init()

        self._lock = threading.Lock()
        self._state = None                  # (12,) [左手 6, 右手 6] 当前位置(0~1)
        threading.Thread(target=self._subscribe_loop, daemon=True).start()
        while self._state is None:
            print("[BraincoController] 等待接收灵巧手状态(rt/brainco/*/state), 收不到请检查机器人上的 brainco_hand 服务 ...")
            time.sleep(0.5)

        self.msgs = {}
        for side in ("left", "right"):
            m = MotorCmds_()
            m.cmds = [unitree_go_msg_dds__MotorCmd_() for _ in range(self.NUM_MOTORS)]
            for c in m.cmds:
                c.q, c.dq = 0.0, 1.0        # dq=1.0 表示全速运动; 之后只更新 q
            self.msgs[side] = m
        self.target = self.get_state()
        threading.Thread(target=self._publish_loop, daemon=True).start()
        print("[BraincoController] 初始化完成, 当前手指位置:", np.round(self.target, 2))

    def _subscribe_loop(self):
        while True:
            l, r = self.sub["left"].Read(), self.sub["right"].Read()
            if (l is not None and r is not None and
                    len(l.states) >= self.NUM_MOTORS and len(r.states) >= self.NUM_MOTORS):
                state = np.array([l.states[i].q for i in range(self.NUM_MOTORS)] +
                                 [r.states[i].q for i in range(self.NUM_MOTORS)])
                with self._lock:
                    self._state = state
            time.sleep(0.002)

    def _publish_loop(self):
        while True:
            t0 = time.time()
            with self._lock:
                target = self.target.copy()
            for k, side in enumerate(("left", "right")):
                for i in range(self.NUM_MOTORS):
                    self.msgs[side].cmds[i].q = float(target[k * self.NUM_MOTORS + i])
                self.pub[side].Write(self.msgs[side])
            time.sleep(max(0.0, 1.0 / self.fps - (time.time() - t0)))

    @property
    def available(self) -> bool:
        with self._lock:
            return self._state is not None

    def get_state(self) -> np.ndarray:
        """返回 (12,) 当前手指位置 = [左手 6, 右手 6], 都是 0(开)~1(闭) 的归一化值。"""
        with self._lock:
            return self._state.copy()

    def set_target(self, target: np.ndarray):
        """设置 (12,) 手指目标位置(0~1), 顺序同 get_state。"""
        target = np.asarray(target, dtype=np.float64).reshape(-1)
        if target.shape[0] != 2 * self.NUM_MOTORS:
            raise ValueError(f"brainco 目标必须是 {2 * self.NUM_MOTORS} 维, 现在是 {target.shape[0]} 维")
        with self._lock:
            self.target = np.clip(target, 0.0, 1.0)


# =============================================================================
# 7. Inspire 灵巧手(DFX 版, 单话题 12 路)
# =============================================================================
class InspireDfxController:
    """
    Inspire DFX 灵巧手。左右手合用一条话题: rt/inspire/cmd 和 rt/inspire/state(MotorCmds_/MotorStates_ 各 12 路)。
    消息里的电机布局是"右手在前": id 0~5 = 右手, id 6~11 = 左手(每只手顺序 小指,无名指,中指,食指,拇指弯曲,拇指旋转)。
    但本类对外的 get_state()/set_target() 仍然统一是 [左手 6, 右手 6](和数据集一致), 内部做好映射。
    数值是归一化 [0,1]: 1=全开, 0=全闭(极性和 brainco 相反)。
    """
    NUM_MOTORS = 6                       # 每只手 6 个电机(消息里共 12 路)
    RIGHT_OFFSET, LEFT_OFFSET = 0, 6     # 消息里右手占 id 0~5, 左手占 id 6~11

    def __init__(self, network_interface: str | None = None, simulation: bool = False, fps: float = 100.0):
        from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorCmds_, MotorStates_
        from unitree_sdk2py.idl.default import unitree_go_msg_dds__MotorCmd_

        print("[InspireDfxController] 初始化 ...")
        init_dds(network_interface, simulation)
        self.fps = fps
        self.pub = ChannelPublisher("rt/inspire/cmd", MotorCmds_)
        self.pub.Init()
        self.sub = ChannelSubscriber("rt/inspire/state", MotorStates_)
        self.sub.Init()

        self._lock = threading.Lock()
        self._state = None                  # (12,) [左手 6, 右手 6]
        threading.Thread(target=self._subscribe_loop, daemon=True).start()
        while self._state is None:
            print("[InspireDfxController] 等待接收灵巧手状态(rt/inspire/state) ...")
            time.sleep(0.5)

        self.msg = MotorCmds_()
        self.msg.cmds = [unitree_go_msg_dds__MotorCmd_() for _ in range(2 * self.NUM_MOTORS)]
        for c in self.msg.cmds:
            c.q = 1.0                       # 初始目标全开(1=开), 和原工程 Inspire_Controller 一致
        self.target = self.get_state()
        threading.Thread(target=self._publish_loop, daemon=True).start()
        print("[InspireDfxController] 初始化完成, 当前手指位置:", np.round(self.target, 2))

    def _subscribe_loop(self):
        while True:
            msg = self.sub.Read()
            if msg is not None and len(msg.states) >= 2 * self.NUM_MOTORS:
                state = np.array([msg.states[self.LEFT_OFFSET + i].q for i in range(self.NUM_MOTORS)] +
                                 [msg.states[self.RIGHT_OFFSET + i].q for i in range(self.NUM_MOTORS)])
                with self._lock:
                    self._state = state
            time.sleep(0.002)

    def _publish_loop(self):
        while True:
            t0 = time.time()
            with self._lock:
                target = self.target.copy()
            for i in range(self.NUM_MOTORS):
                self.msg.cmds[self.LEFT_OFFSET + i].q = float(target[i])                     # 左手 -> id 6~11
                self.msg.cmds[self.RIGHT_OFFSET + i].q = float(target[self.NUM_MOTORS + i])  # 右手 -> id 0~5
            self.pub.Write(self.msg)
            time.sleep(max(0.0, 1.0 / self.fps - (time.time() - t0)))

    @property
    def available(self) -> bool:
        with self._lock:
            return self._state is not None

    def get_state(self) -> np.ndarray:
        """返回 (12,) 当前手指位置 = [左手 6, 右手 6], 都是 0(闭)~1(开) 的归一化值。"""
        with self._lock:
            return self._state.copy()

    def set_target(self, target: np.ndarray):
        """设置 (12,) 手指目标位置(0~1), 顺序同 get_state。"""
        target = np.asarray(target, dtype=np.float64).reshape(-1)
        if target.shape[0] != 2 * self.NUM_MOTORS:
            raise ValueError(f"inspire 目标必须是 {2 * self.NUM_MOTORS} 维, 现在是 {target.shape[0]} 维")
        with self._lock:
            self.target = np.clip(target, 0.0, 1.0)


# =============================================================================
# 8. Inspire 灵巧手(FTP 版, 自定义 DDS 消息)
# =============================================================================
def make_inspire_idl_types():
    """
    Inspire FTP 手用的是厂家自定义的 DDS 消息(不在 unitree_sdk2py 里), 这里用 cyclonedds 的 idl 工具
    按官方 IDL 文件(inspire_hand_ctrl.idl / inspire_hand_state.idl)照抄两个 dataclass。
    注意 typename 必须和真机驱动一致("inspire.inspire_hand_ctrl" / "inspire.inspire_hand_state"), 否则对不上话题。
    数值量纲: angle_set/angle_act 是 0~1000 的整数(1000=全开), 归一化值乘 1000 下发、除 1000 回读。
    """
    from dataclasses import dataclass as _dataclass
    import cyclonedds.idl as idl
    import cyclonedds.idl.annotations as annotate
    import cyclonedds.idl.types as types

    @_dataclass
    @annotate.final
    @annotate.autoid("sequential")
    class inspire_hand_ctrl(idl.IdlStruct, typename="inspire.inspire_hand_ctrl"):
        pos_set: types.sequence[types.int16, 6]      # 位置控制序列(本工程不用, 置空)
        angle_set: types.sequence[types.int16, 6]    # 角度控制序列, 0~1000
        force_set: types.sequence[types.int16, 6]    # 力控序列(不用, 置空)
        speed_set: types.sequence[types.int16, 6]    # 速度序列(不用, 置空)
        mode: types.int8                             # 控制模式位: 0b0001 = 角度控制

    @_dataclass
    @annotate.final
    @annotate.autoid("sequential")
    class inspire_hand_state(idl.IdlStruct, typename="inspire.inspire_hand_state"):
        pos_act: types.sequence[types.int16, 6]
        angle_act: types.sequence[types.int16, 6]    # 当前角度, 0~1000
        force_act: types.sequence[types.int16, 6]
        current: types.sequence[types.int16, 6]
        err: types.sequence[types.uint8, 6]
        status: types.sequence[types.uint8, 6]
        temperature: types.sequence[types.uint8, 6]

    return inspire_hand_ctrl, inspire_hand_state


class InspireFtpController:
    """
    Inspire FTP 灵巧手。和 DFX 版数据格式完全一样([0,1] 归一化, 1=开), 只是 DDS 接口不同:
    左右手各自一对话题 rt/inspire_hand/ctrl/{l,r} 和 rt/inspire_hand/state/{l,r},
    消息是厂家自定义类型(见 make_inspire_idl_types), 角度用 0~1000 的整数表示。
    """
    NUM_MOTORS = 6

    def __init__(self, network_interface: str | None = None, simulation: bool = False, fps: float = 100.0):
        from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber

        print("[InspireFtpController] 初始化 ...")
        init_dds(network_interface, simulation)
        self.ctrl_type, self.state_type = make_inspire_idl_types()
        self.fps = fps
        self.pub, self.sub = {}, {}
        for side in ("l", "r"):
            self.pub[side] = ChannelPublisher(f"rt/inspire_hand/ctrl/{side}", self.ctrl_type)
            self.pub[side].Init()
            self.sub[side] = ChannelSubscriber(f"rt/inspire_hand/state/{side}", self.state_type)
            self.sub[side].Init()

        self._lock = threading.Lock()
        self._state = None                  # (12,) [左手 6, 右手 6], 0~1
        threading.Thread(target=self._subscribe_loop, daemon=True).start()
        while self._state is None:
            print("[InspireFtpController] 等待接收灵巧手状态(rt/inspire_hand/state/*) ...")
            time.sleep(0.5)

        # 控制消息: 只用 angle_set + mode=1(角度控制), 其余序列置空(照官方 SDK 的默认指令)
        self.msgs = {side: self.ctrl_type(pos_set=[], angle_set=[1000] * 6, force_set=[], speed_set=[], mode=1)
                     for side in ("l", "r")}
        self.target = self.get_state()
        threading.Thread(target=self._publish_loop, daemon=True).start()
        print("[InspireFtpController] 初始化完成, 当前手指位置:", np.round(self.target, 2))

    def _subscribe_loop(self):
        while True:
            l, r = self.sub["l"].Read(), self.sub["r"].Read()
            if (l is not None and r is not None and
                    len(l.angle_act) >= self.NUM_MOTORS and len(r.angle_act) >= self.NUM_MOTORS):
                state = np.array([l.angle_act[i] / 1000.0 for i in range(self.NUM_MOTORS)] +
                                 [r.angle_act[i] / 1000.0 for i in range(self.NUM_MOTORS)])
                with self._lock:
                    self._state = state
            time.sleep(0.002)

    def _publish_loop(self):
        while True:
            t0 = time.time()
            with self._lock:
                target = self.target.copy()
            for k, side in enumerate(("l", "r")):
                self.msgs[side].angle_set = [int(np.clip(round(q * 1000), 0, 1000))
                                             for q in target[k * self.NUM_MOTORS:(k + 1) * self.NUM_MOTORS]]
                self.pub[side].Write(self.msgs[side])
            time.sleep(max(0.0, 1.0 / self.fps - (time.time() - t0)))

    @property
    def available(self) -> bool:
        with self._lock:
            return self._state is not None

    def get_state(self) -> np.ndarray:
        """返回 (12,) 当前手指位置 = [左手 6, 右手 6], 都是 0(闭)~1(开) 的归一化值。"""
        with self._lock:
            return self._state.copy()

    def set_target(self, target: np.ndarray):
        """设置 (12,) 手指目标位置(0~1), 顺序同 get_state。"""
        target = np.asarray(target, dtype=np.float64).reshape(-1)
        if target.shape[0] != 2 * self.NUM_MOTORS:
            raise ValueError(f"inspire 目标必须是 {2 * self.NUM_MOTORS} 维, 现在是 {target.shape[0]} 维")
        with self._lock:
            self.target = np.clip(target, 0.0, 1.0)


# =============================================================================
# 9. 末端执行器工厂函数
# =============================================================================
def make_eef_controller(eef: str, network_interface: str | None = None, simulation: bool = False):
    """
    按名称创建末端执行器控制器(普通机器人版), 返回统一接口 get_state()/set_target()/available 的对象。
    eef 可选: dex1 / dex1_internal / dex3 / inspire_ftp / inspire_dfx / brainco。
    """
    makers = {
        "dex1": Dex1GripperController,
        "dex1_internal": Dex1InternalGripper,
        "dex3": Dex3Controller,
        "brainco": BraincoController,
        "inspire_dfx": InspireDfxController,
        "inspire_ftp": InspireFtpController,
    }
    if eef not in makers:
        raise ValueError(f"未知的末端执行器 {eef!r}, 可选: {sorted(makers)}")
    return makers[eef](network_interface=network_interface, simulation=simulation)


# =============================================================================
# 10. 重力补偿(可选)
# =============================================================================
class ArmGravityCompensation:
    """
    用 pinocchio 根据 URDF 计算: 手臂在当前角度下, 为了抵消重力每个关节需要多大的力矩(前馈力矩 tau)。
    有了它, 手臂 PD 控制时不会因为重力而"往下坠"。
    对照原工程 G1_29_ArmIK.solve_tau。没有安装 pinocchio 时 compute() 返回全 0。
    """

    def __init__(self, urdf_path: str):
        self.ok = False
        try:
            import pinocchio as pin
        except ImportError:
            print("[ArmGravityCompensation] 未安装 pinocchio (pip install pin), 重力补偿力矩置 0。")
            return
        # 相对路径按本文件所在目录解析, 这样在任何目录下运行 deploy.py 都能找到 URDF
        if not os.path.isabs(urdf_path):
            urdf_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), urdf_path)
        try:
            self.pin = pin
            self.model = pin.buildModelFromUrdf(urdf_path)
            self.data = self.model.createData()
            # URDF 的根(骨盆)固定在世界坐标系上(浮动基座关节在文件里被注释掉了),
            # 所以 q 一共 43 维(29 个身体关节 + 14 个手指关节), "零位"就是全 0。
            # 除手臂外的关节都保持在 0, 和原工程 buildReducedRobot(reference_configuration=0) 一致。
            self.q_neutral = pin.neutral(self.model)
            # 找到手臂 14 个关节在 q 向量和 v 向量里的下标
            self.idx_q, self.idx_v = [], []
            for name in ARM_JOINT_NAMES_URDF:
                jid = self.model.getJointId(name)
                if jid == 0:
                    raise ValueError(f"URDF 里找不到关节 {name}")
                self.idx_q.append(self.model.joints[jid].idx_q)
                self.idx_v.append(self.model.joints[jid].idx_v)
        except Exception as e:
            print(f"[ArmGravityCompensation] 加载 {urdf_path} 失败 ({e}), 重力补偿力矩置 0。")
            return
        self.ok = True
        print(f"[ArmGravityCompensation] 已加载 {urdf_path}")

    def compute(self, arm_q: np.ndarray) -> np.ndarray:
        """输入双臂角度 (14,), 返回重力补偿力矩 (14,)。"""
        if not self.ok:
            return np.zeros(14)
        q = self.q_neutral.copy()
        q[self.idx_q] = arm_q
        # rnea(逆动力学): 速度、加速度都为 0 时算出来的关节力矩就是纯粹抵抗重力所需的力矩
        tau = self.pin.rnea(self.model, self.data, q, np.zeros(self.model.nv), np.zeros(self.model.nv))
        return np.asarray(tau)[self.idx_v]


# =============================================================================
# 11. 相机图像客户端
# =============================================================================
class ImageClient:
    """
    从机器人上的 image_server (xr_teleoperate 项目) 接收图像。
    协议:
        - 先向 tcp://host:request_port 发送 b"GET_DATA", 服务器用 JSON 回复相机配置(cam_config);
        - 每个相机在各自的 zmq_port 上用 ZMQ PUB 不停广播 JPEG 字节流, 我们用 SUB 订阅并解码。
    头部相机是双目的, 一张 480x1280 的图左半边是左眼, 右半边是右眼。
    """

    def __init__(self, host: str, request_port: int = 60000):
        import zmq
        self.zmq = zmq
        self.host = host
        self.ctx = zmq.Context()

        # ---- 1. 请求相机配置 ----
        req = self.ctx.socket(zmq.REQ)
        req.setsockopt(zmq.LINGER, 0)
        req.connect(f"tcp://{host}:{request_port}")
        req.send(b"GET_DATA")
        if req.poll(3000) == 0:
            raise ConnectionError(f"连接 image_server 超时: {host}:{request_port}, 请确认机器人上已启动 image_server。")
        self.cam_config = req.recv_json()
        req.close()
        print("[ImageClient] 相机配置:", {k: v.get("image_shape") for k, v in self.cam_config.items()})

        # ---- 2. 为每个启用的相机开一个接收线程 ----
        self._lock = threading.Lock()
        self._frames = {}   # 相机 -> (最新的 BGR 图像, 收到的时间)
        self._running = True
        self._threads = []
        for cam in ("head_camera", "left_wrist_camera", "right_wrist_camera"):
            conf = self.cam_config.get(cam)
            if conf and conf.get("enable_zmq"):
                t = threading.Thread(target=self._recv_loop, args=(cam, conf["zmq_port"]), daemon=True)
                t.start()
                self._threads.append(t)

    def _recv_loop(self, cam: str, port: int):
        import cv2
        sock = self.ctx.socket(self.zmq.SUB)
        sock.setsockopt(self.zmq.RCVHWM, 1)   # 只保留最新一帧, 不排队
        sock.setsockopt(self.zmq.CONFLATE, 1)
        sock.setsockopt(self.zmq.LINGER, 0)
        sock.connect(f"tcp://{self.host}:{port}")
        sock.setsockopt_string(self.zmq.SUBSCRIBE, "")
        while self._running:
            if sock.poll(100) == 0:
                continue
            data = sock.recv()
            bgr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is not None:
                with self._lock:
                    self._frames[cam] = (bgr, time.time())
        sock.close()   # socket 只能由创建它的线程关闭

    def get_frame(self, cam: str, max_age: float = 0.5):
        """返回某个相机最新的 BGR 图像; 还没收到、或图像已超过 max_age 秒没更新(相机断流)时返回 None。"""
        with self._lock:
            item = self._frames.get(cam)
        if item is None or time.time() - item[1] > max_age:
            return None
        return item[0]

    def get_images(self) -> dict:
        """
        返回和数据集相机名一致的 RGB 图像字典:
            cam_left_high / cam_right_high (头部双目左右半边), cam_left_wrist, cam_right_wrist
        还没收到(或超过 0.5 秒没更新)的相机不会出现在字典里, 调用方要自己检查需要的相机是否都在。
        """
        import cv2
        head, lw, rw = self.get_frame("head_camera"), self.get_frame("left_wrist_camera"), self.get_frame("right_wrist_camera")
        images = {}
        if head is not None:
            half = head.shape[1] // 2
            images["cam_left_high"] = cv2.cvtColor(head[:, :half], cv2.COLOR_BGR2RGB)
            images["cam_right_high"] = cv2.cvtColor(head[:, half:], cv2.COLOR_BGR2RGB)
        if lw is not None:
            images["cam_left_wrist"] = cv2.cvtColor(lw, cv2.COLOR_BGR2RGB)
        if rw is not None:
            images["cam_right_wrist"] = cv2.cvtColor(rw, cv2.COLOR_BGR2RGB)
        return images

    def close(self):
        self._running = False
        for t in self._threads:
            t.join(timeout=1.0)
        try:
            self.ctx.term()
        except Exception:
            pass
