# 采样率
sample_rate = 16000

# 梅尔频谱参数
n_fft = 1024
win_length = 1024
hop_length = 160
n_mels = 128
f_min = 50.0
f_max = 8000.0
power = 2.0

# 全局均值方差归一化参数（标准数据集统计结果）
feature_mean = -4.26
feature_std = 4.57

# AST 模型参数
MODEL_NAME = "chenmingyu/ast-finetuned-audioset-10-10-0.4593"
MODEL_SOURCE = "modelscope"     # "huggingface" or "modelscope"

# 模型推理加速设置
USE_BF16 = True