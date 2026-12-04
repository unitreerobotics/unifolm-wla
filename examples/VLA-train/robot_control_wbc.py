# -*- coding: utf-8 -*-
"""
robot_control_wbc.py —— 和"全身遥操作运控"版本的 Unitree G1 真机通信工具类, 供 deploy_wbc.py 使用。
依赖: unitree_sdk2py (DDS 通信), pyzmq, opencv, numpy。
明细：
    1. 机器人处于 FSM 505(全身遥操作运控)时, 它会监听 DDS 话题 rt/fsm/teleop/cmd, 消息是一个字符串(JSON):
           {"frame": [82 个 float], "name": "pico_smpl"}
       机器人自带的全身控制器会根据这 82 维"人体动捕姿态"去运动。官方建议 60Hz 持续发送。
    2. 末端执行器(夹爪/灵巧手)各有自己的 DDS 话题, 用 make_wbc_eef_controller(eef) 创建对应的控制器:
           dex1          -> rt/dex1/{left,right}/cmd           (旧版外接夹爪)
           dex1_internal -> rt/hand_sdk                        (新版内置夹爪, 要持续发"心跳"并管理控制权重)
           dex3          -> rt/dex3/{left,right}/cmd           (三指灵巧手, 弧度)
           brainco       -> rt/brainco/{left,right}/cmd        (0~1, 0=开 1=闭)
           inspire_ftp / inspire_dfx -> rt/inspire_hand/ctrl/{l,r} (0~1, 1=开; mcap 数据里 dfx 和 ftp 完全一样)
       set_target() 的输入都是 mcap 数据集里 hand_cmd 的那种数值域(夹爪 0~1 归一化, dex3 弧度, 手 0~1)。
    3. 机器人状态从 rt/lowstate 读: imu_state.quaternion 是 imu 四元数(wxyz), motor_state[0..28].q 是 29 个关节角度;
       末端状态按 eef 从各自的 state 话题(或 lowstate 的 31/33 号电机)读。模型要的 state 布局(v2)是:
           [imu 相对首帧四元数 wxyz(4), 29 个关节角, hand_state(h)]
       "相对首帧"= 开始执行时把当时的 imu 四元数记为锚点 q0, 之后喂给模型 normalize(q0⁻¹ ⊗ q_t)(和录制端一致)。
    4. 相机画面由机器人上的 image_server(wbc_nx)用 ZMQ PUB 发送裸 JPEG:
       端口 5555 是四合一大图(2560x480, 头左|头右|左腕|右腕), 5556/5557/5558 是头部双目/左腕/右腕三路兜底。
"""

import json
import time
import threading

import numpy as np

# ---- 常量 ----
FSM_TELEOP = 505          # 全身遥操作运控模式
FSM_WALKING = 801         # 走跑运控模式
NUM_JOINTS = 29
POSE_DIM = 82
DEX1_Q_MAX = 5.5          # 夹爪电机 q 的最大值(张开), 归一化时除以它
DEX1_Q_OPEN, DEX1_Q_CLOSE = 5.5, 0.05
DEX1_KP, DEX1_KD = 3.0, 0.5
DEX1_LEFT_MOTOR, DEX1_RIGHT_MOTOR = 0, 2      # rt/hand_sdk 的 4 个电机指令里, 0 是左夹爪, 2 是右夹爪
LOWSTATE_LEFT_GRIPPER, LOWSTATE_RIGHT_GRIPPER = 31, 33   # rt/lowstate 里夹爪电机的下标

# 各末端在 mcap 数据集里 hand_state/hand_cmd 的总维度(左手在前、右手在后)
WBC_HAND_DIM = {"dex1": 2, "dex1_internal": 2, "dex3": 14, "inspire_ftp": 12, "inspire_dfx": 12, "brainco": 12}

_dds_initialized = False


def init_dds(network_interface: str | None = None):
    """初始化 DDS 通信(整个进程只需要调用一次)。"""
    global _dds_initialized
    if _dds_initialized:
        return
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    ChannelFactoryInitialize(0, network_interface)
    _dds_initialized = True


# =============================================================================
# 1. 相机: ZMQ 裸 JPEG 流(wbc_nx image_server)
# =============================================================================
class _ZmqJpegStream:
    """
    订阅一路 ZMQ PUB 的裸 JPEG 流(消息就是一帧完整的 JPEG 字节, 没有 topic 前缀), 只保留最新一帧。
    count 是这一路里横向拼了几张 640x480 的小图(四合一 count=4, 头部双目 count=2, 单个腕相机 count=1),
    解码后会检查尺寸是 480 x (640*count), 不对就丢弃(说明订阅错了端口或服务端配置不同)。
    """

    def __init__(self, host: str, port: int, count: int):
        self.host, self.port, self.count = host, port, count
        self.bgr = None             # 最新一帧解码后的 BGR 大图
        self.received_at = 0.0
        self.error = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=2)

    def latest(self):
        with self._lock:
            return self.bgr, self.received_at

    def _run(self):
        import cv2
        import zmq
        ctx = zmq.Context.instance()
        sock = ctx.socket(zmq.SUB)
        sock.setsockopt(zmq.RCVHWM, 2)      # 和 C++ 录制端一样: 只缓存最新的, 不排队
        sock.setsockopt(zmq.CONFLATE, 1)
        sock.setsockopt(zmq.LINGER, 0)
        sock.connect(f"tcp://{self.host}:{self.port}")
        sock.setsockopt_string(zmq.SUBSCRIBE, "")
        while not self._stop.is_set():
            if sock.poll(100) == 0:         # 100ms 没数据就再等(顺便检查要不要退出)
                continue
            try:
                data = sock.recv()
                bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if bgr is None:
                    raise ValueError("JPEG 解码失败")
                if bgr.shape[0] != 480 or bgr.shape[1] != 640 * self.count:
                    raise ValueError(f"图像尺寸 {bgr.shape[1]}x{bgr.shape[0]}, 期望 {640 * self.count}x480")
                with self._lock:
                    self.bgr, self.received_at, self.error = bgr, time.time(), None
            except Exception as e:
                self.error = str(e)
        sock.close()    # socket 只能由创建它的线程关闭


class WbcImageClient:
    def __init__(self, host: str, port: int = 5555):
        if port == 12369:
            print("[WbcImageClient] 提示: 端口 12369 是旧版 MJPEG 协议的, 已自动改用 ZMQ 协议的 5555~5558。")
            port = 5555
        self.streams = {
            "combined": _ZmqJpegStream(host, port, 4),          # 四合一
            "head": _ZmqJpegStream(host, port + 1, 2),          # 头部双目
            "left_wrist": _ZmqJpegStream(host, port + 2, 1),    # 左腕
            "right_wrist": _ZmqJpegStream(host, port + 3, 1),   # 右腕
        }
        for s in self.streams.values():
            s.start()
        print(f"[WbcImageClient] 正在订阅 tcp://{host}:{port}~{port + 3} 的 ZMQ JPEG 图像流")

    def get_images(self, max_age: float = 0.5) -> dict:
        """返回已收到图像的相机 {相机名: RGB uint8 (480, 640, 3)}; 超过 max_age 秒没更新的相机不会出现在字典里。"""
        import cv2
        now = time.time()

        def fresh(name):
            bgr, t = self.streams[name].latest()
            return bgr if bgr is not None and now - t <= max_age else None

        images = {}
        combined = fresh("combined")
        if combined is not None:
            # 四合一大图: 按 x = i*640 竖切成 4 张小图, 顺序 = 头左眼、头右眼、左腕、右腕
            for i, cam in enumerate(("cam_left_high", "cam_right_high", "cam_left_wrist", "cam_right_wrist")):
                images[cam] = cv2.cvtColor(combined[:, i * 640:(i + 1) * 640], cv2.COLOR_BGR2RGB)
            return images
        head = fresh("head")
        if head is not None:
            images["cam_left_high"] = cv2.cvtColor(head[:, :640], cv2.COLOR_BGR2RGB)
            images["cam_right_high"] = cv2.cvtColor(head[:, 640:], cv2.COLOR_BGR2RGB)
        lw, rw = fresh("left_wrist"), fresh("right_wrist")
        if lw is not None:
            images["cam_left_wrist"] = cv2.cvtColor(lw, cv2.COLOR_BGR2RGB)
        if rw is not None:
            images["cam_right_wrist"] = cv2.cvtColor(rw, cv2.COLOR_BGR2RGB)
        return images

    def errors(self) -> dict:
        return {name: s.error for name, s in self.streams.items() if s.error}

    def close(self):
        for s in self.streams.values():
            s.stop()


# =============================================================================
# 2. 机器人状态: rt/lowstate (+ 各末端的 state 话题)
# =============================================================================
def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """四元数乘法 a ⊗ b(都是 wxyz 顺序)。"""
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def _quat_relative(q0: np.ndarray, q: np.ndarray) -> np.ndarray:
    """返回 normalize(q0⁻¹ ⊗ q): 把 q 变成"相对 q0"的姿态(锚点时刻输出单位四元数 [1,0,0,0])。"""
    q0_inv = np.array([q0[0], -q0[1], -q0[2], -q0[3]])    # 单位四元数的逆 = 共轭
    rel = _quat_mul(q0_inv, q)
    norm = np.linalg.norm(rel)
    return rel / norm if norm > 1e-8 else np.array([1.0, 0.0, 0.0, 0.0])


class WbcRobotState:
    """
    订阅 rt/lowstate(以及该末端自己的 state 话题), 输出 mcap 数据集"新布局 v2"的状态向量:
        state = [imu 相对首帧四元数 wxyz(4), 29 个关节角, hand_state(h)]   共 33 + h 维
    "相对首帧": 开始执行前调用 reset_quat_anchor() 把当时的 imu 四元数记为锚点 q0,
    之后 get_state() 里的四元数是 normalize(q0⁻¹ ⊗ q_t)(和录制端 RecordingTransform::applyImu 一致);
    没调用过锚点时输出原始四元数(只用于初始化前的打印, 正式推理前必须 reset_quat_anchor)。

    hand_state 的来源和数值域(都和 mcap 数据集一致, 左手在前):
        dex1          2 维: rt/dex1/{left,right}/state 的 q / 5.5     (0=闭 1=开)
        dex1_internal 2 维: rt/lowstate 电机 31/33 的 q / 5.5          (0=闭 1=开)
        dex3         14 维: rt/dex3/{left,right}/state 电机 0..6 的 q  (弧度)
        inspire_*    12 维: rt/inspire_hand/state/{l,r} angle_act/1000 (0=闭 1=开)
        brainco      12 维: rt/brainco/{left,right}/state 的 q         (0=开 1=闭)
    """

    def __init__(self, network_interface: str | None = None, eef: str = "dex1_internal"):
        from unitree_sdk2py.core.channel import ChannelSubscriber
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_

        if eef not in WBC_HAND_DIM:
            raise ValueError(f"未知的末端执行器 {eef!r}, 可选: {sorted(WBC_HAND_DIM)}")
        init_dds(network_interface)
        self.eef = eef
        self.hand_dim = WBC_HAND_DIM[eef]
        self._lock = threading.Lock()
        self._joints = None
        self._quat = None          # imu 原始四元数 wxyz
        self._quat_anchor = None   # 锚点 q0(reset_quat_anchor 时记录)
        self._hand = None          # (hand_dim,) 末端状态
        self.subscriber = ChannelSubscriber("rt/lowstate", LowState_)
        self.subscriber.Init(self._on_lowstate, 10)      # 回调方式接收, 10 为队列长度
        self._init_hand_subscriber(eef)
        while self._joints is None or self._hand is None:
            missing = "rt/lowstate" if self._joints is None else f"{eef} 的末端状态"
            print(f"[WbcRobotState] 等待接收机器人状态({missing}) ...")
            time.sleep(0.5)
        print(f"[WbcRobotState] 已收到机器人状态, 末端 {eef}({self.hand_dim} 维):", np.round(self.get_hand_state(), 3))

    # ---------- 订阅 ----------
    def _on_lowstate(self, msg):
        joints = np.array([msg.motor_state[i].q for i in range(NUM_JOINTS)])
        quat = np.array(msg.imu_state.quaternion, dtype=np.float64)       # wxyz
        with self._lock:
            self._joints, self._quat = joints, quat
            if self.eef == "dex1_internal":
                if len(msg.motor_state) > LOWSTATE_RIGHT_GRIPPER:
                    self._hand = np.array([msg.motor_state[LOWSTATE_LEFT_GRIPPER].q,
                                           msg.motor_state[LOWSTATE_RIGHT_GRIPPER].q]) / DEX1_Q_MAX

    def _init_hand_subscriber(self, eef: str):
        """按末端类型订阅它自己的 state 话题(dex1_internal 直接用 lowstate, 不需要额外订阅)。"""
        from unitree_sdk2py.core.channel import ChannelSubscriber

        if eef == "dex1_internal":
            return
        if eef == "dex1":
            from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorStates_
            self._dex1_subs = {}
            for k, side in enumerate(("left", "right")):
                sub = ChannelSubscriber(f"rt/dex1/{side}/state", MotorStates_)
                sub.Init((lambda msg, idx=k: self._on_dex1(msg, idx)), 10)
                self._dex1_subs[side] = sub
            self._dex1_q = [None, None]
        elif eef == "dex3":
            from unitree_sdk2py.idl.unitree_hg.msg.dds_ import HandState_
            self._dex3_subs = {}
            for k, side in enumerate(("left", "right")):
                sub = ChannelSubscriber(f"rt/dex3/{side}/state", HandState_)
                sub.Init((lambda msg, idx=k: self._on_dex3(msg, idx)), 10)
                self._dex3_subs[side] = sub
            self._dex3_q = [None, None]
        elif eef == "brainco":
            from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorStates_
            self._brainco_subs = {}
            for k, side in enumerate(("left", "right")):
                sub = ChannelSubscriber(f"rt/brainco/{side}/state", MotorStates_)
                sub.Init((lambda msg, idx=k: self._on_brainco(msg, idx)), 10)
                self._brainco_subs[side] = sub
            self._brainco_q = [None, None]
        else:   # inspire_ftp / inspire_dfx(wbc 机器人上都走 FTP 的话题)
            from robot_control import make_inspire_idl_types
            _, state_type = make_inspire_idl_types()
            self._inspire_subs = {}
            for k, side in enumerate(("l", "r")):
                sub = ChannelSubscriber(f"rt/inspire_hand/state/{side}", state_type)
                sub.Init((lambda msg, idx=k: self._on_inspire(msg, idx)), 10)
                self._inspire_subs[side] = sub
            self._inspire_q = [None, None]

    # 下面四个回调分别更新各末端的左右手状态, 两边都收到后拼成 self._hand(左在前)
    def _on_dex1(self, msg, idx: int):
        if len(msg.states) > 0:
            with self._lock:
                self._dex1_q[idx] = msg.states[0].q / DEX1_Q_MAX
                if all(v is not None for v in self._dex1_q):
                    self._hand = np.array(self._dex1_q)

    def _on_dex3(self, msg, idx: int):
        with self._lock:
            self._dex3_q[idx] = np.array([msg.motor_state[i].q for i in range(7)])
            if all(v is not None for v in self._dex3_q):
                self._hand = np.concatenate(self._dex3_q)

    def _on_brainco(self, msg, idx: int):
        if len(msg.states) >= 6:
            with self._lock:
                self._brainco_q[idx] = np.array([msg.states[i].q for i in range(6)])
                if all(v is not None for v in self._brainco_q):
                    self._hand = np.concatenate(self._brainco_q)

    def _on_inspire(self, msg, idx: int):
        if len(msg.angle_act) >= 6:
            with self._lock:
                self._inspire_q[idx] = np.array([msg.angle_act[i] / 1000.0 for i in range(6)])
                if all(v is not None for v in self._inspire_q):
                    self._hand = np.concatenate(self._inspire_q)

    # ---------- 读取 ----------
    def reset_quat_anchor(self):
        """把当前 imu 四元数记为锚点 q0(开始执行推理前必须调用一次, 让状态里的四元数从单位四元数出发)。"""
        with self._lock:
            self._quat_anchor = self._quat.copy()
        print("[WbcRobotState] 已把当前 imu 姿态设为四元数锚点:", np.round(self._quat_anchor, 4))

    def get_joints(self) -> np.ndarray:
        with self._lock:
            return self._joints.copy()

    def get_hand_state(self) -> np.ndarray:
        with self._lock:
            return self._hand.copy()

    def get_state(self) -> np.ndarray:
        """返回 (33 + h,) 状态 = [imu 相对锚点四元数 wxyz, 29 个关节角, hand_state], 和 mcap 布局 v2 一致。"""
        with self._lock:
            quat = self._quat if self._quat_anchor is None else _quat_relative(self._quat_anchor, self._quat)
            return np.concatenate([quat, self._joints, self._hand]).astype(np.float32)


# =============================================================================
# 3. 82 维动作指令: rt/fsm/teleop/cmd
# =============================================================================
class WbcPosePublisher:
    """
    后台线程以固定频率(默认 60Hz)把最新的 82 维姿态发到 rt/fsm/teleop/cmd。
    外部只需调用 set_pose(frame) 更新目标; 没有新目标时重复发送上一帧(和 C++ 工程的行为一样)。
    """

    def __init__(self, frequency: float = 60.0, network_interface: str | None = None):
        from unitree_sdk2py.core.channel import ChannelPublisher
        from unitree_sdk2py.idl.std_msgs.msg.dds_ import String_

        init_dds(network_interface)
        self.String_ = String_
        self.publisher = ChannelPublisher("rt/fsm/teleop/cmd", String_)
        self.publisher.Init()
        self.period = 1.0 / frequency
        self._lock = threading.Lock()
        self._pose = None
        self._running = True
        threading.Thread(target=self._loop, daemon=True).start()
        print(f"[WbcPosePublisher] 将以 {frequency:.0f}Hz 发送 rt/fsm/teleop/cmd")

    def set_pose(self, frame: np.ndarray):
        frame = np.asarray(frame, dtype=np.float32).reshape(-1)
        if frame.shape[0] != POSE_DIM:
            raise ValueError(f"动作指令必须是 {POSE_DIM} 维, 现在是 {frame.shape[0]} 维")
        with self._lock:
            self._pose = frame.copy()

    def clear(self):
        """清掉目标, 后台线程随即停止发送(机器人离开 505 模式时调用, 避免切回来时收到过期的姿态)。"""
        with self._lock:
            self._pose = None

    def _loop(self):
        while self._running:
            t0 = time.perf_counter()
            with self._lock:
                pose = self._pose
            if pose is not None:
                payload = json.dumps({"frame": [float(x) for x in pose], "name": "pico_smpl"})
                self.publisher.Write(self.String_(data=payload))
            time.sleep(max(0.0, self.period - (time.perf_counter() - t0)))

    def stop(self):
        self._running = False


# =============================================================================
# 4. 内置版 Dex1 夹爪: rt/hand_sdk
# =============================================================================
class Dex1InternalGripper:
    """
    通过 rt/hand_sdk 控制内置版 Dex1 夹爪(全身遥操作机器人专用)。
    set_target([左, 右]) 的输入是数据集里那种 0~1 的归一化值, 内部乘以 5.5 变成电机 q。
    后台线程以 50Hz 持续发送(心跳), weight 是控制权重: 1 = 完全由我们控制, 0 = 交还给机器人自己的程序。
    """

    def __init__(self, network_interface: str | None = None, frequency: float = 50.0):
        from unitree_sdk2py.core.channel import ChannelPublisher
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorCmds_
        from unitree_sdk2py.idl.default import unitree_go_msg_dds__MotorCmd_

        init_dds(network_interface)
        self.publisher = ChannelPublisher("rt/hand_sdk", MotorCmds_)
        self.publisher.Init()
        self.msg = MotorCmds_()
        self.msg.cmds = [unitree_go_msg_dds__MotorCmd_() for _ in range(4)]
        for i in (DEX1_LEFT_MOTOR, DEX1_RIGHT_MOTOR):
            self.msg.cmds[i].kp, self.msg.cmds[i].kd = DEX1_KP, DEX1_KD
        self.period = 1.0 / frequency
        self._lock = threading.Lock()
        self.q = np.array([DEX1_Q_OPEN, DEX1_Q_OPEN])   # 当前目标 q(电机单位), 初始张开
        self.weight = 0.0                                 # 初始权重 0: 还没接管
        self._running = True
        threading.Thread(target=self._loop, daemon=True).start()
        print("[Dex1InternalGripper] 已创建 rt/hand_sdk 发布线程(权重 0, 尚未接管)")

    def set_target(self, normalized: np.ndarray):
        """设置 [左, 右] 夹爪目标, 输入 0(闭合)~1(张开) 的归一化值。"""
        q = np.clip(np.asarray(normalized, dtype=np.float64) * DEX1_Q_MAX, DEX1_Q_CLOSE, DEX1_Q_OPEN)
        with self._lock:
            self.q = q

    def set_weight(self, weight: float):
        with self._lock:
            self.weight = float(np.clip(weight, 0.0, 1.0))

    def ramp_weight(self, target: float, duration: float = 0.5):
        """用 duration 秒把控制权重平滑地变到 target(接管用 1, 交还用 0)。"""
        start = self.weight
        n = 20
        for i in range(1, n + 1):
            self.set_weight(start + (target - start) * i / n)
            time.sleep(duration / n)

    # 下面两个方法是所有 wbc 末端控制器的统一接口(make_wbc_eef_controller 的说明里有整体介绍)
    def take_over(self):
        """开始推理前调用: 平滑接管夹爪控制权(权重 0 -> 1)。"""
        self.ramp_weight(1.0)
        print("[Dex1InternalGripper] 已接管夹爪控制权。")

    def release(self):
        """退出前调用: 平滑交还夹爪控制权(权重 -> 0)。"""
        self.ramp_weight(0.0)
        print("[Dex1InternalGripper] 已交还夹爪控制权。")

    def _loop(self):
        while self._running:
            t0 = time.perf_counter()
            with self._lock:
                q, weight = self.q.copy(), self.weight
            self.msg.cmds[0].mode = int(weight * 100)     # 权重写在 cmds[0].mode 里(0~100)
            for i, motor in enumerate((DEX1_LEFT_MOTOR, DEX1_RIGHT_MOTOR)):
                self.msg.cmds[motor].q = float(q[i])
                self.msg.cmds[motor].dq = 0.0
                self.msg.cmds[motor].tau = 0.0
            self.publisher.Write(self.msg)
            time.sleep(max(0.0, self.period - (time.perf_counter() - t0)))

    def stop(self):
        self._running = False


# =============================================================================
# 5. 其它末端执行器的 wbc 控制器 + 工厂函数
# =============================================================================
# 所有 wbc 末端控制器的统一接口(供 deploy_wbc.py 使用):
#     set_target(h 维向量): 设置目标, 数值域 = mcap 数据集里 hand_cmd 的数值域(左手在前)
#     take_over():          开始推理前调用(只有 dex1_internal 需要真正做事: 接管控制权; 其它是空操作)
#     release():            退出前调用, 把手放到安全的"交还"位置(dex1_internal 则是交还控制权)
#     stop():               停掉后台发布线程
class WbcDex1Gripper:
    """
    旧版(外接)Dex1 夹爪的 wbc 控制器。和普通机器人版(robot_control.Dex1GripperController)话题相同
    (rt/dex1/{left,right}/cmd), 但这里 set_target 的输入是 mcap 数据集的 0~1 归一化值, 内部乘 5.5 变成电机 q,
    且按 wbc_nx 的参数发指令: mode=1, kp=3.0, kd=0.5, q 限制在 [0.05, 5.5]。
    """

    def __init__(self, network_interface: str | None = None, frequency: float = 100.0):
        from unitree_sdk2py.core.channel import ChannelPublisher
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorCmds_
        from unitree_sdk2py.idl.default import unitree_go_msg_dds__MotorCmd_

        init_dds(network_interface)
        self.pub, self.msgs = {}, {}
        for side in ("left", "right"):
            self.pub[side] = ChannelPublisher(f"rt/dex1/{side}/cmd", MotorCmds_)
            self.pub[side].Init()
            m = MotorCmds_()
            m.cmds = [unitree_go_msg_dds__MotorCmd_()]
            m.cmds[0].mode = 1
            m.cmds[0].kp, m.cmds[0].kd = DEX1_KP, DEX1_KD
            m.cmds[0].dq, m.cmds[0].tau = 0.0, 0.0
            self.msgs[side] = m
        self.period = 1.0 / frequency
        self._lock = threading.Lock()
        self.q = np.array([DEX1_Q_OPEN, DEX1_Q_OPEN])   # 当前目标 q(电机单位), 初始张开
        self._running = True
        threading.Thread(target=self._loop, daemon=True).start()
        print("[WbcDex1Gripper] 已创建 rt/dex1/*/cmd 发布线程")

    def set_target(self, normalized: np.ndarray):
        """设置 [左, 右] 夹爪目标, 输入 0(闭合)~1(张开) 的归一化值。"""
        q = np.clip(np.asarray(normalized, dtype=np.float64) * DEX1_Q_MAX, DEX1_Q_CLOSE, DEX1_Q_OPEN)
        with self._lock:
            self.q = q

    def take_over(self):
        pass        # 外接夹爪发指令即生效, 不需要接管控制权

    def release(self):
        pass        # 退出时保持当前开合(不强行回零, 防止夹着东西时松开/夹坏)

    def _loop(self):
        while self._running:
            t0 = time.perf_counter()
            with self._lock:
                q = self.q.copy()
            for i, side in enumerate(("left", "right")):
                self.msgs[side].cmds[0].q = float(q[i])
                self.pub[side].Write(self.msgs[side])
            time.sleep(max(0.0, self.period - (time.perf_counter() - t0)))

    def stop(self):
        self._running = False


class WbcDex3Controller:
    """
    Dex3 三指灵巧手的 wbc 控制器(14 维 = 左 7 + 右 7, 弧度, 和 mcap 数据同域)。
    发布 rt/dex3/{left,right}/cmd(unitree_hg HandCmd_), 每个电机 mode = 0x10 | 电机号(RIS: 使能位置控制),
    kp=1.0, kd=0.2(照抄 wbc_nx eef.cpp 的参数, 比 unitree_lerobot 版的 kp=1.5 略软)。
    """
    NUM_MOTORS = 7
    # "全闭"预置(wbc_nx 进入走跑模式 801 时的手形): 电机 0 不动, 1~2 正向 1.5 rad, 3~6 反向 1.5 rad, 右手取反
    CLOSE_LEFT = np.array([0.0, 1.5, 1.5, -1.5, -1.5, -1.5, -1.5])

    def __init__(self, network_interface: str | None = None, frequency: float = 100.0):
        from unitree_sdk2py.core.channel import ChannelPublisher
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import HandCmd_
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__HandCmd_

        init_dds(network_interface)
        self.pub, self.msgs = {}, {}
        for side in ("left", "right"):
            self.pub[side] = ChannelPublisher(f"rt/dex3/{side}/cmd", HandCmd_)
            self.pub[side].Init()
            m = unitree_hg_msg_dds__HandCmd_()
            for i in range(self.NUM_MOTORS):
                m.motor_cmd[i].mode = 0x10 | i
                m.motor_cmd[i].kp, m.motor_cmd[i].kd = 1.0, 0.2
                m.motor_cmd[i].dq, m.motor_cmd[i].tau = 0.0, 0.0
            self.msgs[side] = m
        self.period = 1.0 / frequency
        self._lock = threading.Lock()
        self.q = np.zeros(2 * self.NUM_MOTORS)      # 初始目标: 自然张开(全 0)
        self._running = True
        threading.Thread(target=self._loop, daemon=True).start()
        print("[WbcDex3Controller] 已创建 rt/dex3/*/cmd 发布线程")

    def set_target(self, target: np.ndarray):
        """设置 (14,) 手指目标角度(弧度) = [左手 0..6 号电机, 右手 0..6 号电机]。"""
        target = np.asarray(target, dtype=np.float64).reshape(-1)
        if target.shape[0] != 2 * self.NUM_MOTORS:
            raise ValueError(f"dex3 目标必须是 {2 * self.NUM_MOTORS} 维, 现在是 {target.shape[0]} 维")
        with self._lock:
            self.q = target.copy()

    def take_over(self):
        pass

    def release(self):
        """退出前把手合拢到走跑预置(和 wbc_nx 退出 505 时一致), 发 0.5 秒让它到位。"""
        self.set_target(np.concatenate([self.CLOSE_LEFT, -self.CLOSE_LEFT]))
        time.sleep(0.5)

    def _loop(self):
        while self._running:
            t0 = time.perf_counter()
            with self._lock:
                q = self.q.copy()
            for k, side in enumerate(("left", "right")):
                for i in range(self.NUM_MOTORS):
                    self.msgs[side].motor_cmd[i].q = float(q[k * self.NUM_MOTORS + i])
                self.pub[side].Write(self.msgs[side])
            time.sleep(max(0.0, self.period - (time.perf_counter() - t0)))

    def stop(self):
        self._running = False


class WbcBraincoController:
    """
    BrainCo 灵巧手的 wbc 控制器(12 维 = 左 6 + 右 6, 0~1 归一化, 0=开 1=闭, 和 mcap 数据同域)。
    发布 rt/brainco/{left,right}/cmd(MotorCmds_ 6 路): 只设 q; 初始化时 dq 全 1.0(最大速度),
    每次下发把 cmds[0].dq 设成 0.3(照抄 wbc_nx eef.cpp), 不设 kp/kd/mode。
    """
    NUM_MOTORS = 6
    CLOSE = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])    # 闭合(握拳)预置

    def __init__(self, network_interface: str | None = None, frequency: float = 100.0):
        from unitree_sdk2py.core.channel import ChannelPublisher
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorCmds_
        from unitree_sdk2py.idl.default import unitree_go_msg_dds__MotorCmd_

        init_dds(network_interface)
        self.pub, self.msgs = {}, {}
        for side in ("left", "right"):
            self.pub[side] = ChannelPublisher(f"rt/brainco/{side}/cmd", MotorCmds_)
            self.pub[side].Init()
            m = MotorCmds_()
            m.cmds = [unitree_go_msg_dds__MotorCmd_() for _ in range(self.NUM_MOTORS)]
            for c in m.cmds:
                c.q, c.dq = 0.0, 1.0
            self.msgs[side] = m
        self.period = 1.0 / frequency
        self._lock = threading.Lock()
        self.q = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0] * 2)   # 初始目标: 张开预置(拇指侧摆保持 1)
        self._running = True
        threading.Thread(target=self._loop, daemon=True).start()
        print("[WbcBraincoController] 已创建 rt/brainco/*/cmd 发布线程")

    def set_target(self, target: np.ndarray):
        """设置 (12,) 手指目标位置(0=开 1=闭) = [左手 6, 右手 6]。"""
        target = np.asarray(target, dtype=np.float64).reshape(-1)
        if target.shape[0] != 2 * self.NUM_MOTORS:
            raise ValueError(f"brainco 目标必须是 {2 * self.NUM_MOTORS} 维, 现在是 {target.shape[0]} 维")
        with self._lock:
            self.q = np.clip(target, 0.0, 1.0)

    def take_over(self):
        pass

    def release(self):
        """退出前回到行走预置手形: 全 0 = 张开(和 wbc_nx eef.cpp 切 801 时的预置一致), 发 0.5 秒让它到位。"""
        self.set_target(np.zeros(12))
        time.sleep(0.5)

    def _loop(self):
        while self._running:
            t0 = time.perf_counter()
            with self._lock:
                q = self.q.copy()
            for k, side in enumerate(("left", "right")):
                for i in range(self.NUM_MOTORS):
                    self.msgs[side].cmds[i].q = float(q[k * self.NUM_MOTORS + i])
                self.msgs[side].cmds[0].dq = 0.3        # 照 wbc_nx: 每次下发把 0 号电机的速度限到 0.3
                self.pub[side].Write(self.msgs[side])
            time.sleep(max(0.0, self.period - (time.perf_counter() - t0)))

    def stop(self):
        self._running = False


class WbcInspireController:
    """
    Inspire 灵巧手的 wbc 控制器(12 维 = 左 6 + 右 6, 0~1 归一化, 1=开 0=闭, 和 mcap 数据同域)。
    wbc 机器人上 inspire_ftp 和 inspire_dfx 都走 FTP 的话题: rt/inspire_hand/ctrl/{l,r},
    消息是厂家自定义类型(robot_control.make_inspire_idl_types), angle_set = round(q*1000), mode=1(角度控制)。
    手指顺序: 0..4 = 小指~食指等 5 指弯曲, 5 = 拇指旋转。
    """
    NUM_MOTORS = 6
    WALK = np.array([0.9, 0.9, 0.9, 0.9, 0.8, 1.0])     # 行走预置(wbc_nx: {900,900,900,900,800,1000}/1000)

    def __init__(self, network_interface: str | None = None, frequency: float = 100.0):
        from unitree_sdk2py.core.channel import ChannelPublisher
        from robot_control import make_inspire_idl_types

        init_dds(network_interface)
        ctrl_type, _ = make_inspire_idl_types()
        self.pub, self.msgs = {}, {}
        for side in ("l", "r"):
            self.pub[side] = ChannelPublisher(f"rt/inspire_hand/ctrl/{side}", ctrl_type)
            self.pub[side].Init()
            self.msgs[side] = ctrl_type(pos_set=[], angle_set=[1000] * 6, force_set=[], speed_set=[], mode=1)
        self.period = 1.0 / frequency
        self._lock = threading.Lock()
        self.q = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.05] * 2)  # 初始目标: 张开预置({1000,...,1000,50}/1000)
        self._running = True
        threading.Thread(target=self._loop, daemon=True).start()
        print("[WbcInspireController] 已创建 rt/inspire_hand/ctrl/* 发布线程")

    def set_target(self, target: np.ndarray):
        """设置 (12,) 手指目标位置(1=开 0=闭) = [左手 6, 右手 6]。"""
        target = np.asarray(target, dtype=np.float64).reshape(-1)
        if target.shape[0] != 2 * self.NUM_MOTORS:
            raise ValueError(f"inspire 目标必须是 {2 * self.NUM_MOTORS} 维, 现在是 {target.shape[0]} 维")
        with self._lock:
            self.q = np.clip(target, 0.0, 1.0)

    def take_over(self):
        pass

    def release(self):
        """退出前摆到行走预置手形, 发 0.5 秒让它到位。"""
        self.set_target(np.concatenate([self.WALK, self.WALK]))
        time.sleep(0.5)

    def _loop(self):
        while self._running:
            t0 = time.perf_counter()
            with self._lock:
                q = self.q.copy()
            for k, side in enumerate(("l", "r")):
                self.msgs[side].angle_set = [int(np.clip(round(v * 1000), 0, 1000))
                                             for v in q[k * self.NUM_MOTORS:(k + 1) * self.NUM_MOTORS]]
                self.pub[side].Write(self.msgs[side])
            time.sleep(max(0.0, self.period - (time.perf_counter() - t0)))

    def stop(self):
        self._running = False


def make_wbc_eef_controller(eef: str, network_interface: str | None = None):
    """
    按名称创建 wbc 末端执行器控制器, 返回统一接口 set_target()/take_over()/release()/stop() 的对象。
    eef 可选: dex1 / dex1_internal / dex3 / inspire_ftp / inspire_dfx / brainco。
    set_target 的数值域和 mcap 数据集里 hand_cmd 一致(模型输出可以直接喂进来)。
    """
    makers = {
        "dex1": WbcDex1Gripper,
        "dex1_internal": Dex1InternalGripper,
        "dex3": WbcDex3Controller,
        "brainco": WbcBraincoController,
        "inspire_ftp": WbcInspireController,
        "inspire_dfx": WbcInspireController,    # wbc 机器人上 dfx 和 ftp 用同一套话题
    }
    if eef not in makers:
        raise ValueError(f"未知的末端执行器 {eef!r}, 可选: {sorted(makers)}")
    return makers[eef](network_interface=network_interface)


# =============================================================================
# 6. FSM 模式: rt/sportmodestate 读取 + SetFsmId 切换
# =============================================================================
def _make_sport_mode_state_type():
    """
    G1 的 rt/sportmodestate 用的是 unitree_hg 版本的 SportModeState_, Python SDK 里没有现成定义,
    这里按 C++ 头文件(unitree/idl/hg/SportModeState_.hpp)照抄一个: fsm_id, fsm_mode, task_id, task_time。
    """
    from dataclasses import dataclass as _dataclass
    import cyclonedds.idl as idl
    import cyclonedds.idl.annotations as annotate
    import cyclonedds.idl.types as types

    @_dataclass
    @annotate.final
    @annotate.autoid("sequential")
    class SportModeState_(idl.IdlStruct, typename="unitree_hg.msg.dds_.SportModeState_"):
        fsm_id: types.uint32
        fsm_mode: types.uint32
        task_id: types.uint32
        task_time: types.float32

    return SportModeState_


class WbcFsm:
    """读取机器人当前的 FSM 模式(rt/sportmodestate), 以及通过 LocoClient 切换模式。"""

    def __init__(self, network_interface: str | None = None):
        from unitree_sdk2py.core.channel import ChannelSubscriber

        init_dds(network_interface)
        self._fsm_id = None
        self.subscriber = ChannelSubscriber("rt/sportmodestate", _make_sport_mode_state_type())
        self.subscriber.Init(self._on_state, 10)
        self._client = None

    def _on_state(self, msg):
        self._fsm_id = int(msg.fsm_id)

    def get_fsm_id(self, timeout: float = 3.0) -> int | None:
        """返回当前 FSM 编号(例如 505); timeout 秒内一直没收到返回 None。收到过以后就是最新值, 不会阻塞。"""
        deadline = time.time() + timeout
        while self._fsm_id is None and time.time() < deadline:
            time.sleep(0.05)
        return self._fsm_id

    def wait_for_fsm(self, fsm_id: int, timeout: float = 5.0) -> bool:
        """等待机器人进入指定的 FSM 模式, 超时返回 False。"""
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self._fsm_id == fsm_id:
                return True
            time.sleep(0.1)
        return False

    def set_fsm_id(self, fsm_id: int) -> bool:
        """切换 FSM 模式(例如 505 进入全身遥操作运控)。返回是否成功。"""
        if self._client is None:
            from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient
            self._client = LocoClient()
            self._client.SetTimeout(10.0)
            self._client.Init()
        code = self._client.SetFsmId(fsm_id)
        if code != 0:
            print(f"[WbcFsm] SetFsmId({fsm_id}) 失败, 返回码 {code}")
            return False
        print(f"[WbcFsm] 已请求切换到 FSM {fsm_id}")
        return True
