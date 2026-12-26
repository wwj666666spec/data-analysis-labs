# 数据分析方法四次实验代码

对外经济贸易大学《数据分析方法》课程实验代码。四次实验分别放在四个目录中。课程原始数据未放入本仓库，运行前请按各目录 README 把数据放到指定位置。

## 目录

| 目录 | 实验 | 报告章节 |
| --- | --- | --- |
| `exp1_titanic_logistic/` | Titanic 数据处理与逻辑回归 | 第一章 |
| `exp2_titanic_knn_nn/` | Titanic 的 KNN 与神经网络 | 第二章 |
| `exp3_longtail_image/` | 长尾图像分类 | 第三章 |
| `exp4_oil_temperature/` | 油温时序序列预测 | 第四章 |

## 环境

- Windows
- Python 3.11
- 依赖见根目录 `requirements.txt`，各实验目录另有自己的依赖说明

```bash
pip install -r requirements.txt
```

实验三、实验四使用 PyTorch。有 NVIDIA GPU 时按各实验 README 安装对应 CUDA 版本。

## 数据放置

课程发放的原始数据不随仓库分发。请按下面的位置放置。

实验一、实验二，放到对应实验目录：

- `titanic_student_train_polluted.csv`
- `titanic_student_test_polluted.csv`

实验二如需复现测试准确率，再放入教师提供的测试标签。

实验三，把课程数据包放到：

- `exp3_longtail_image/student_package/`

实验四，把课程学生包放到：

- `exp4_oil_temperature/学生包/`

## 结果文件

各实验目录下都有 `results` 文件夹，保存报告中使用的提交文件、曲线和关键结果。重新运行代码后，结果会写回该实验目录。
