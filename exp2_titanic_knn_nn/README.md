# 实验二 Titanic 的 KNN 与神经网络

对应总报告第二章。KNN 与神经网络均用 NumPy 实现。

## 数据

把课程文件放到本目录：

- `titanic_student_train_polluted.csv`
- `titanic_student_test_polluted.csv`
- `titanic_teacher_test_ground_truth.csv`（仅复现测试准确率时需要，不随仓库分发）

## 运行

```bash
pip install -r requirements.txt
python titanic_submit.py
```

程序比较 KNN 的 k=3/5/7/11，以及神经网络学习率 0.1、0.01、0.001、0.0001。随机种子为 42。损失曲线写到 `output/`。

## 结果

- `results/表2_KNN结果.csv`
- `results/表3_神经网络结果.csv`
- `results/神经网络训练损失.png`
