# 实验一 Titanic 数据处理与逻辑回归

对应总报告第一章。逻辑回归和 BGD / SGD / Mini-batch 均用 NumPy 实现。

## 数据

把课程文件放到本目录：

- `titanic_student_train_polluted.csv`
- `titanic_student_test_polluted.csv`

## 运行

```bash
pip install -r requirements.txt
python titanic_logistic_regression.py
python make_submit_v4.py
```

`titanic_logistic_regression.py` 完成清洗、交叉验证、三条损失曲线，并写出单模型预测。  
`make_submit_v4.py` 按报告版本四生成网站提交文件：三种方法概率平均，阈值 0.45，再把一等舱且无舱位记录的男性改判为未存活。

随机种子为 42。

## 结果

- `results/titanic_train_cleaned.csv`：清洗后的训练集
- `results/loss_curves.png`：三条损失曲线
- `results/submit.txt`：446 行 0/1 预测
