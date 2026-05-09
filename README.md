# MKL Multiclass-SVM + 人脸表情分类

这个目录是一个独立的 Python 项目，用冻结视觉特征 + 弱化多核学习 SVM 完成 FER2013 表情分类。默认流水线是：

1. `prepare_data` 把 `FER2013` 或目录式图片数据整理成 `train/val/test` manifest。
2. `extract_features` 用冻结的 `ResNet18` 提取 embedding 并缓存。
3. `train_mkl_svm` 训练三组模型：线性 SVM、最佳单核 SVM、弱化 MKL-SVM。
4. `evaluate_model` 复评保存的模型并输出对比表与混淆矩阵。
5. `predict_image` 对单张图片做表情推理；可选先做人脸检测再分类。

## 环境

- 推荐解释器：`D:\miniconda\envs\llm\python.exe`（Python 3.10）
- 当前项目依赖写在 [pyproject.toml](/d:/edison/EDISON/ai/events/SVM/pyproject.toml)
- 如需可选检测器：

```bash
pip install -e ".[detector]"
```

## 数据放置

默认配置文件是 [configs/fer2013_resnet18_mkl.yaml](/d:/edison/EDISON/ai/events/SVM/configs/fer2013_resnet18_mkl.yaml)。

FER2013 推荐放到：

```text
data/raw/fer2013/fer2013.csv
```

也支持目录式数据：

```text
data/raw/your_dataset/
  train/<class_name>/*.png
  val/<class_name>/*.png
  test/<class_name>/*.png
```

## 运行命令

不安装项目也可以直接执行根目录脚本：

```bash
python prepare_data.py --config configs/fer2013_resnet18_mkl.yaml
python extract_features.py --config configs/fer2013_resnet18_mkl.yaml
python train_mkl_svm.py --config configs/fer2013_resnet18_mkl.yaml
python evaluate_model.py --config configs/fer2013_resnet18_mkl.yaml
python predict_image.py --config configs/fer2013_resnet18_mkl.yaml --input path/to/face.png
```

如果先做了 `pip install -e .`，也可以直接用 console script：

```bash
prepare_data --config configs/fer2013_resnet18_mkl.yaml
extract_features --config configs/fer2013_resnet18_mkl.yaml
train_mkl_svm --config configs/fer2013_resnet18_mkl.yaml
evaluate_model --config configs/fer2013_resnet18_mkl.yaml
predict_image --config configs/fer2013_resnet18_mkl.yaml --input path/to/face.png
```

## 结果与产物

训练后默认产物在 `artifacts/fer2013_resnet18_mkl/`：

- `embeddings/feature_bundle.joblib`
- `kernel_matrices/kernel_bundle.joblib`
- `models/linear_svm.joblib`
- `models/best_single_kernel.joblib`
- `models/mkl_model.joblib`
- `reports/training_summary.json`
- `reports/baseline_comparison.csv`
- `reports/confusion_matrix_*.png`
- `reports/kernel_weights.png`

## 重要说明

- 预计算核矩阵对样本数是二次复杂度。默认配置启用了按类抽样子集训练，避免在整套 FER2013 上直接构造超大核矩阵。
- `evaluate_model` 默认沿用训练阶段保存的同一批抽样索引，保证复评指标与训练摘要可对齐。
- `predict_image` 默认假设输入已经是裁剪后人脸；只有在配置里开启 `prediction.detector.enabled=true` 且安装 `ultralytics` 后，才会先做检测。
- `ResNet18` 默认使用 torchvision 预训练权重，首次运行可能触发模型下载。

## 测试

项目附带了核函数单测和端到端冒烟测试：

```bash
pytest -q
```

