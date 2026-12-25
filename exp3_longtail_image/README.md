# 实验三 长尾图像分类

对应总报告第三章。任务是 32×32、10 类长尾图像分类，评价指标为 Macro-F1。

## 数据

把课程 `student_package/` 放到本目录，结构为：

```text
student_package/
  train/
  test/
  train.csv
  classes.csv
  sample_submission.csv
```

## 运行

```bash
pip install -r requirements.txt
python baseline_v1.py
python baseline_v2.py
python baseline_v3.py
python baseline_v4.py
python baseline_v5.py
python baseline_v6.py
python boost_v7.py
python boost_v8.py
python boost_v9.py
```

各版脚本按报告中的版本顺序排列。最终提交对应第九版：ConvNeXt-Tiny 与 ViT-B/16 按 1:2 融合。划分使用分层 5 折，随机种子 42。

## 结果

- `results/boost_v9.json`：最终融合结果
- `results/submission_boost.csv`：测试集预测
- `results/figures/`：类别分布、各类 F1 和版本分数图
