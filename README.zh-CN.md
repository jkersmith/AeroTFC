# AeroTFC · Linux 训练与推理

[English quick start](README.md) · [模型下载](https://github.com/jkersmith/AeroTFC/releases/tag/v1.0.0) · [AGPL-3.0](LICENSE)

AeroTFC 传输量化后的浅层特征，供接收端执行目标检测。默认配置为静态通道尺度与 4×4 多级稀疏编码。仓库包含训练、独立编码与解码、数据集评价、概率表标定和接收端扩展。模型通过 GitHub Releases 提供。仓库和发布附件不含数据集、标注、划分清单或实验样本。

## 1　首次运行

Linux x86-64，建议 Ubuntu 24.04、Python 3.12 和 venv。安装和首次获取模型需要网络连接。请在可执行、可写的文件系统中运行。

    git clone https://github.com/jkersmith/AeroTFC.git
    cd AeroTFC
    ./setup.sh cpu
    python3 fetch_models.py inference
    ./run.sh selftest

GPU 用户在安装时将 CPU 命令换成 ./setup.sh cu130，宿主机须提供兼容 CUDA 13.0 的 NVIDIA 驱动。主模型训练需使用 GPU。已有环境可设置 AEROTFC_PYTHON 指向兼容的 Python 可执行文件。VERSIONS.json 列出原 Linux 离线环境的版本信息，安装脚本固定主要依赖，传递依赖可能有所不同。

    python3 fetch_models.py all
    python3 fetch_models.py all --verify-only
    ./run.sh selftest --device cuda

inference 下载预训练收发端、概率表和两个辅助头。all 还下载训练所需的网络对象、四类参考检测器及 E21、E28 完整状态。安装器逐项核对 models.json 中的文件尺寸和 SHA-256。只加载可信模型，完整 PyTorch 对象包含可执行的序列化内容。请勿用未经核实的权重替换。

selftest 临时生成合成输入，检查两个 q 值下的 int16 和 FP32 逐元素恢复、检测、预览和截断拒收。硬件与卷积实现可能影响量化前的浮点运算。比较特征恢复时请使用同一份码流。

## 2　发送、传输和接收

    ./run.sh encode /data/photo.jpg out/frame.seb
    ./run.sh decode out/frame.seb out/boxes.json
    ./run.sh encode /data/photo.jpg out/q12.seb --q 12 --device cuda
    ./run.sh decode out/q12.seb out/all.json --image-id 17 --preview out/preview.png --extra --device cuda

默认 q=10.699239730834961，可用 --q 指定有限、≥8 的统一量化系数。q 增大通常减少字节数，不承诺每幅图达到固定 bpp。bpp 按整个 .seb 文件字节数 × 8 / 原始像素数计算。会话标识随机，重复编码文件的哈希可以不同。已存在的输出文件会被拒绝写入。

两端预装相同的模型与静态概率表，只需传 .seb 文件。接收端从包头读取 q，不需要源图或标注。主输出为 COCO 风格列表，bbox 为原图像素 [左,上,宽,高]，category_id 使用项目四类映射 1 人、3 汽车、4 摩托车、6 卡车。--extra 追加 5 厢式车、9 公交车。--preview 只生成接收端粗略场景预览，不是无损 RGB 还原。无损性针对量化后的特征整数。报绑定或校验错误时，请核对双方的 profile、模型和表文件，勿跳过检查。

## 3　外置数据与评价

训练、评价分别指向用户准备的不同目录。每个目录包含 images/ 与 annotations/，图像及同名 .txt 位于各自目录的第一层。VisDrone DET 标注为逗号分隔的 x,y,w,h,score,category,truncation,occlusion。训练与评价统一把原类别 1、2 合为人，4、10、6 分别映射为汽车、摩托车、卡车，score 或类别为 0 的区域按忽略区处理。其余有效类别不参与四类 AP。请自行按采集序列隔离训练、校准和评价数据。不会自动下载或选择历史划分。

    ./run.sh evaluate --data /data/eval --output runs/eval --device cuda

逐图生成实文件并解码，保存编号与文件名映射、预测及 metrics.json。AP 为 0–1，COCO bbox maxDets=300，包括 macro_ap 与 gt_weighted_ap。bpp 按总字节、总像素汇总，预装概率表单独计量。更换划分或样本次序不能视为复现论文数值。

## 4　主模型训练

    ./run.sh check-train --init E21
    ./run.sh check-train --init E28 --data /data/train
    ./run.sh train --init E21 --data /data/train --output runs/base --epochs 1
    ./run.sh train --resume --data /data/train --output runs/base --epochs 1
    ./run.sh train --init E28 --data /data/train --output runs/tune --epochs 1 --max-updates 10

check-train 仅读取模型、优化器和随机状态，有 --data 时还检查标注与首个裁剪。train 是真正的单 GPU 训练，默认从联合阶段结束 E21 开始基础表示训练，可从论文 E28 继续优化。E21 已完成 21 轮联合训练，E28 是其后基础训练第 28 轮。保留原有 512×512 裁剪、AdamW 状态、每 4 个单图微批累积、预算序列、两次对称扰动、CTB6 训练代理及对偶更新。原 SEB1 静态表是训练后拟合的部署资产。

新运行必须指定不存在的输出目录。--epochs 为本次执行轮数，恢复时未完成的一轮计入其中，--max-updates 为本次更新数上限。保留 latest.pth、STUDY.json、日志和状态文件。恢复须使用相同阶段、配置及数据内容，路径可变。可在输出目录创建 PAUSE 空文件，在下个更新边界保存并返回，再移走 PAUSE 并用 --resume。发生异常时从最近成功写入的完整状态恢复。训练请预留额外磁盘空间，每个完整状态约 700 MB，原子写入还需临时空间。

如需继续第一阶段，再切换至基础训练，可使用以下两条命令。联合训练按历史逻辑需要支持 BF16 的 GPU。切换阶段使用完整轮末 latest.pth，并按基础阶段初始化率约束。

    ./run.sh train --stage joint --data /data/joint --output runs/joint --epochs 1
    ./run.sh train --from-joint runs/joint/latest.pth --data /data/train --output runs/base2 --epochs 1

交付起点是论文已有训练状态，未提供从随机权重重跑前期所有预训练与选型实验的流程。训练文件按文件名排序，使用外部划分，不会自动延用原机目录。weights/training/graph.pth 是从原工程导出的网络对象，用完整状态严格加载全部参数，省去早期构图依赖的多层旧检查点。reference.pt 提供四类检测损失定义。

## 5　新权重导出与静态概率表标定

    ./run.sh export runs/base/latest.pth /data/calibration/images runs/custom --device cuda
    ./run.sh selftest --profile runs/custom/profile.json
    ./run.sh encode /data/photo.jpg out/new.seb --profile runs/custom/profile.json
    ./run.sh decode out/new.seb out/new.json --profile runs/custom/profile.json

校准参数是直接含图片的文件夹，无需标注。先统计各通道原始特征均方根，再按四档 q 汇总各流的条件分布。临时缓存位于新目录下，导出完成后自动清理。输出包含新端点、指纹、静态尺度与概率表。部署时整体复制 runs/custom 到两端，两端指定同一版本 profile。论文预训练辅助头仅用于默认主模型。

## 6　可选接收端训练

    ./run.sh train-preview --data /data/train --output runs/preview --epochs 8 --batch 8
    ./run.sh train-extra --data /data/train --output runs/classes --epochs 20
    ./run.sh decode out/frame.seb out/adapt.json --preview out/adapt.png --preview-weights runs/preview/preview_08.pth --extra --extra-weights runs/classes/head.pt

两项均冻结论文主模型。预览训练只需 images/，使用 BF16 CUDA、L1 + 0.15(1−SSIM)，按轮保存。新增类别头在 CPU 上抽取候选并训练，要求原始标注中有类别 5 和 9 的有效匹配及负例。这里按用户提供的数据重新采样，不重建历史训练缓存或验证选型流程。

## 7　文件索引

- aerotfc.py 与 run.sh 为统一入口。子命令加 --help 可查看参数。相对输入输出路径按调用处解析。
- scripts/ 包含训练循环、数据适配、静态配置、标定、评价与辅助头。compress_connect/ 保留原模型和码流依赖，历史模块名用于反序列化。业务调用以 run.sh 为准。
- configs/ 与 weights/ 是本地资产。端点内部的 CTB6 版本描述用于继承模型身份，实际部署编码固定为静态 SEB1 4×4。不要用历史模型对象的内部 encode 方法替代统一入口。
- models.json 记录各项权重的大小与 SHA-256。公开版 reference.pt 已移除本机路径及历史评价元数据，模型张量保持不变。第三方库与原始数据集各自遵循其许可。
