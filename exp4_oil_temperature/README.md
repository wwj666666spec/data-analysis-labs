# 实验四 油温时序序列预测

对应总报告第四章。每条样本独立，输入为 168×6 的调度计划，预测未来 96 小时油温，评价指标为 MAE。

## 数据

把课程学生包放到本目录的 `学生包/`，至少包含：

- `train_x.npy`
- `train_y.npy`
- `test_x.npy`
- `sample_submission.csv`

## 运行

```bash
pip install -r requirements.txt
python train_predict.py
python train_v2.py
python train_full.py --run-name fulltrain_bidir_thermal_s37 --arch bidir --epochs 60 --seed 37
python train_full.py --run-name fulltrain_tcn_thermal_s41 --arch tcn --epochs 70 --seed 41
python make_report_assets.py
```

固定验证折由种子 42 和 10% 留出比例确定。训练输出写到 `outputs/`，该目录不纳入仓库。

## 结果

- `results/submission.csv`：3389 条测试预测
- `results/figures/`：报告用图和统计量
