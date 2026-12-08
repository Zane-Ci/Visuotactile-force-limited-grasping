"""GelStereo 2.0 标定 / Marker / MCD 配置"""

# ---------------------------------------------------------------------------
# 相机
# ---------------------------------------------------------------------------
# "dual" = 两个独立 USB 相机；"sbs" = 单路左右拼接
CAMERA_MODE = "dual"
STEREO_CAMERA_INDEX = 2

# 插拔后索引会变：先跑 python detect_cameras.py，再改下面两行
LEFT_CAMERA_INDEX = 0
RIGHT_CAMERA_INDEX = 1

# 预览/测力界面刷新频率（Hz）。4 ≈ 每秒 4 帧，更易读数、也更省 CPU
PREVIEW_FPS = 10

# ---------------------------------------------------------------------------
# 空气中棋盘格双目标定
# ---------------------------------------------------------------------------
CHECKERBOARD_COLS = 9
CHECKERBOARD_ROWS = 6
SQUARE_SIZE_MM = 20.0
CAPTURE_DIR = "calibration_images"
MIN_VALID_PAIRS = 15
IMAGE_FORMAT = "png"
CALIBRATION_OUTPUT = "stereo_calibration.npz"

# ---------------------------------------------------------------------------
# Marker 检测
# 柔性材料背面为白色圆点，腔体内黑色背板为背景 → 检测亮色斑点
# ---------------------------------------------------------------------------
MARKER_DARK = False
MARKER_BLOCK_SIZE = 73
MARKER_C = 2
MARKER_MIN_AREA = 1140
MARKER_MAX_AREA = 27800     #这块稍微大一点 防止按压过程中 离相机近了 变大检测不上
MARKER_MIN_CIRCULARITY = 0.40

# 固定后稳定检出的大约点数（用于自检，可改）
EXPECTED_MARKER_COUNT = 32

# ---------------------------------------------------------------------------
# 三角测量有效深度范围（mm，左相机坐标系 Z 轴）
# ---------------------------------------------------------------------------
DEPTH_Z_MIN_MM = 5.0
DEPTH_Z_MAX_MM = 200.0

# ---------------------------------------------------------------------------
# 接触检测 / 按压区域显示
# ---------------------------------------------------------------------------
CONTACT_DEPTH_THRESH_MM = 0.15
FORCE_PROXY_MAX_MM = 3.0
# 双阈值：超过低阈值=绿色轻压区，超过高阈值=红色重压区 (mm)
CONTACT_SOFT_THRESH_MM = 0.12
CONTACT_HARD_THRESH_MM = 0.35
# 滞回，减少边界闪烁 (mm)
CONTACT_HYST_MM = 0.04
# 深度时间平滑系数 (0~1，越大越跟手、越小越稳)
CONTACT_EMA_ALPHA = 0.25

# ---------------------------------------------------------------------------
# 立体匹配
# ---------------------------------------------------------------------------
STEREO_MATCH_EPI_THRESH_PX = 60.0
STEREO_MATCH_USE_EPIPOLAR = True
STEREO_MATCH_Y_TOL_RATIO = 0.45

# ---------------------------------------------------------------------------
# 固定接触面积 — 力–深度标定采集
# ---------------------------------------------------------------------------
FORCE_CALIB_DIR = "force_calib_data"
FORCE_PROBE_AREA_MM2 = 79.0
# 硬件量程约 0-3 N；1 N 变化不明显，拟合不用
FORCE_SAMPLE_NS = [0.0, 2.0, 3.0]
FORCE_LEVELS_USED = [0.0, 2.0, 3.0]
FORCE_CALIB_POLY = "force_calibration_poly.npz"
FORCE_CALIB_SPLINE = "force_calibration_spline.npz"
FORCE_CALIB_OUTPUT = "force_calibration_poly.npz"  # 兼容旧入口
FORCE_CALIB_JSON = "force_calibration_poly.json"
FORCE_MAX_N = 3.0
FORCE_MIN_MATCH = 5
PAUTA_K = 3.0
FORCE_POLY_DEGREE = 2
# 力–形变插值: "pchip" | "piecewise" | "linear"（样条程序固定用 pchip 文件）
FORCE_INTERP_MODE = "pchip"
# 本轮采集起始时间
FORCE_CALIB_MIN_STAMP = "20260914_175000"

# 自动回零：深度在窗口内几乎不变时，视为卸力后的新静止态 = 0 N
FORCE_AUTOZERO_SEC = 0.6
# 窗口内 max(d)-min(d) 小于该值视为“无明显变化”(mm)
FORCE_AUTOZERO_STABLE_MM = 0.08
# 仅当相对当前零点的估计力低于该值时才允许回零，避免恒力按住被误判为 0
FORCE_AUTOZERO_MAX_FORCE_N = 1.0

