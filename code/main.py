# 这是一个示例 Python 脚本。

# 按 Shift+F10 执行或将其替换为您的代码。
# 按 Double Shift 在所有地方搜索类、文件、工具窗口、操作和设置。


def print_hi(name):
    # 在下面的代码行中使用断点来调试脚本。
    print(f'Hi, {name}')  # 按 Ctrl+F8 切换断点。
import sys
print("Basetao 启动成功")
print("python版本：",sys.version)
print("Python 路径：", sys.executable)
import torch
print("PyTorch 版本：", torch.__version__)
if torch.cuda.is_available():
    print("显卡名称：",torch.cuda.get_device_name(0))
    x = torch.tensor([1, 2, 3], device="cuda")
    print("GPU 计算结果：", (x * 2).tolist())
else:
    print("当前 PyTorch 无法使用 CUDA")

# 按装订区域中的绿色按钮以运行脚本。
if __name__ == '__main__':
    print_hi('PyCharm')
import json

with open("../data/alpaca_gpt4_data_zh.json",
          "r", encoding="utf-8") as f:
    data = json.load(f)

print(len(data))
print(data[0])
print(data[1])

# 访问 https://www.jetbrains.com/help/pycharm/ 获取 PyCharm 帮助
