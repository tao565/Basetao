import os
import json
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "base_model_215M"
TOKENIZER_DIR = PROJECT_ROOT / "tokenizer_tao"
DATA_FILE = PROJECT_ROOT / "data" / "mobvoi_seq_monkey_general_open_corpus.jsonl"
from transformers import AutoTokenizer
import math
import time
import torch
import argparse
from contextlib import nullcontext
from torch.utils.data import DataLoader
from torch import optim
from Dataset import PretrainDataset
from model import ModelConfig, Transformer
def Logger(content):
    print(content)
def get_lr(it, all):
    """
    计算当前迭代的学习率，使用余弦退火调度策略
    """
    warmup_iters = args.warmup_iters
    lr_decay_iters = all
    min_lr = args.learning_rate / 10
    # Warmup阶段：线性增长
    if it < warmup_iters:
        return args.learning_rate * it / warmup_iters
    # 超出训练步数：保持最小学习率
    if it > lr_decay_iters:
        return min_lr
    # 余弦退火阶段
    decay_ratio = (it - warmup_iters) / (lr_decay_iters - warmup_iters)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (args.learning_rate - min_lr)
def start_tracking(checkpoint):
    import sys
    import swanlab

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    path = checkpoint.with_suffix(".swanlab.json")
    state = {}
    if checkpoint.exists() and path.exists():
        state = json.loads(path.read_text(encoding="utf-8"))
    resume = {"id": state["id"], "resume": "must"} if state else {}
    run = swanlab.init(
        project="Basetao", mode="online", on_online_error="raise",
        log_dir=str(PROJECT_ROOT / "swanlog"),
        name="Basetao-Pretrain", config=vars(args), **resume,
    )
    return run, path, state


def save_progress(path, run_id, step, tokens, epoch):
    # Log progress is independent of the less frequent weight saves.
    data = {"id": run_id, "step": step, "tokens": tokens, "epoch": epoch}

    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def train_epoch(epoch):
    """
    训练一个epoch的函数
    """
    global total_tokens
    start_time = time.time()
    window_start = time.perf_counter()
    stats = torch.zeros(2, device=args.device, dtype=torch.float64)
    grad_norm = None
    # 遍历数据加载器中的每个batch
    for step, (X, Y, loss_mask) in enumerate(train_loader):
        # 将数据转移到指定设备
        X = X.to(args.device)
        Y = Y.to(args.device)
        loss_mask = loss_mask.to(args.device)
        # 计算当前步骤的学习率
        lr = get_lr(epoch * iter_per_epoch + step, args.epochs * iter_per_epoch)
        # 更新优化器中所有参数组的学习率
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        # 使用混合精度训练上下文
        with ctx:
            # 前向传播
            out = model(X, Y)
            # 计算损失并除以梯度累积步数
            loss = out.last_loss / args.accumulation_steps
            # 将loss_mask展平为一维
            loss_mask = loss_mask.view(-1)
            # 应用掩码计算有效损失，忽略padding位置
            loss = torch.sum(loss * loss_mask) / loss_mask.sum()
        # 使用scaler进行混合精度的反向传播
        scaler.scale(loss).backward()
        # 每accumulation_steps步执行一次优化器更新
        if (step + 1) % args.accumulation_steps == 0:
            # 取消梯度缩放，准备梯度裁剪
            scaler.unscale_(optimizer)
            # 梯度裁剪，防止梯度爆炸
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            # 执行优化器步骤
            scaler.step(optimizer)
            # 更新scaler的缩放因子
            scaler.update()
            # 清零梯度，set_to_none=True可以节省内存
            optimizer.zero_grad(set_to_none=True)
        # 每log_interval步记录一次日志
        valid = loss_mask.sum()
        stats[0] += loss.detach().float() * args.accumulation_steps * valid
        stats[1] += valid
        if (step + 1) % args.log_interval == 0 or step + 1 == iter_per_epoch:
            loss_sum, count = stats.tolist()
            elapsed = time.perf_counter() - window_start
            total_tokens += int(count)
            mean_loss = loss_sum / max(count, 1)
            spend_time = time.time() - start_time
            global_step = step_offset + epoch * iter_per_epoch + step + 1
            metrics = {
                "Train/Loss": mean_loss,
                "Train/PPL": math.exp(mean_loss) if mean_loss < 700 else float("inf"),
                "Train/Learning_Rate": lr,
                "Train/Epoch": epoch_offset + epoch + (step + 1) / iter_per_epoch,
                "Train/Valid_Tokens": total_tokens,
                "Speed/Valid_Tokens_per_sec": count / max(elapsed, 1e-9),
            }
            if grad_norm is not None:
                metrics["Train/Grad_Norm"] = grad_norm.item()
                grad_norm = None
            if device_type == "cuda":
                metrics["GPU/Memory_GB"] = torch.cuda.memory_allocated(args.device) / 1024**3
                metrics["GPU/Peak_GB"] = torch.cuda.max_memory_allocated(args.device) / 1024**3
            stats.zero_()
            window_start = time.perf_counter()
            Logger(
                'Epoch:[{}/{}]({}/{}) loss:{:.3f} lr:{:.7f} epoch_Time:{}min;'.format(
                    epoch + 1,
                    args.epochs,
                    step + 1,
                    iter_per_epoch,
                    mean_loss,
                    optimizer.param_groups[-1]['lr'],
                    spend_time / (step + 1) * iter_per_epoch // 60 - spend_time // 60
                )
            )
            # 如果启用SwanLab，记录训练指标
            if args.use_swanlab:
                swanlab.log(metrics, step=global_step)
                save_progress(progress_path, run.id, global_step, total_tokens, metrics["Train/Epoch"])
        # 每save_interval步保存一次模型
        if (step + 1) % args.save_interval == 0 or (step + 1) == iter_per_epoch:
            model.eval()
            # 构建检查点文件名
            ckp = f'{args.save_dir}/pretrain_{lm_config.dim}_{lm_config.n_layers}_{lm_config.vocab_size}.pth'
            # 处理多卡保存
            state_dict = model.module.state_dict() if isinstance(model, torch.nn.DataParallel) else model.state_dict()
            torch.save(state_dict, ckp)
            # 切换回训练模式
            model.train()
def init_model():
    """
    初始化模型和分词器
    """
    def count_parameters(model):
        """
        统计模型中可训练参数的数量
        """
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    # 获取项目根目录
    # 加载本地训练好的分词器
    tokenizer = AutoTokenizer.from_pretrained(
        str(TOKENIZER_DIR)
    )
    # 根据配置创建Transformer模型
    model = Transformer(lm_config)
    # 构建权重文件路径
    ckp = f'{args.save_dir}/pretrain_{lm_config.dim}_{lm_config.n_layers}_{lm_config.vocab_size}.pth'
    # 检查是否存在之前训练的权重
    if os.path.exists(ckp):
        model.load_state_dict(
            torch.load(ckp, map_location="cpu", weights_only=True)
        )
        Logger("成功加载已有模型权重，继续训练")
    else:
        Logger("未发现模型权重，从零开始训练")
    # 检查可用GPU数量
    num_gpus = torch.cuda.device_count()
    if num_gpus > 1:
        Logger(f"Using {num_gpus} GPUs with DataParallel!")
        model = torch.nn.DataParallel(model)
    # 将模型移动到指定设备
    model = model.to(args.device)
    # 打印模型参数量
    Logger(f'LLM总参数量：{count_parameters(model) / 1e6:.3f} 百万')
    return model, tokenizer
if __name__ == "__main__":
    # ==================== 命令行参数解析 ====================
    parser = argparse.ArgumentParser(description="Basetao Pretraining")
    # 基础训练参数
    parser.add_argument("--out_dir", type=str, default=str(MODEL_DIR), help="模型输出目录")
    parser.add_argument("--epochs", type=int, default=1, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=4, help="批次大小")
    parser.add_argument("--learning_rate", type=float, default=2e-4, help="学习率")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu", help="训练设备")
    parser.add_argument("--dtype", type=str, default="bfloat16", help="数据类型")

    # 实验跟踪和数据加载参数
    parser.add_argument("--use_swanlab", action=argparse.BooleanOptionalAction, default=True, help="是否使用SwanLab进行实验跟踪")
    parser.add_argument("--num_workers", type=int, default=0, help="数据加载的工作进程数")
    parser.add_argument("--data_path", type=str,
                        default=str(DATA_FILE),
                        help="训练数据路径")

    # 训练优化参数
    parser.add_argument("--accumulation_steps", type=int, default=4, help="梯度累积步数")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="梯度裁剪阈值")
    parser.add_argument("--warmup_iters", type=int, default=0, help="学习率预热迭代次数")

    # 日志和保存参数
    parser.add_argument("--log_interval", type=int, default=100, help="日志记录间隔")
    parser.add_argument("--save_interval", type=int, default=1000, help="模型保存间隔")

    # 多GPU训练参数
    parser.add_argument("--gpus", type=str, default="0", help="使用的GPU ID")

    args = parser.parse_args()
    # ==================== GPU环境设置 ====================
    if args.gpus is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus

        if torch.cuda.is_available():
            args.device = "cuda:0"
        else:
            args.device = "cpu"

    # ==================== 实验跟踪初始化 ====================
    # ==================== 模型配置 ====================
    lm_config = ModelConfig(
        dim=1024,
        n_layers=18,
    )

    # ==================== 训练环境设置 ====================
    max_seq_len = lm_config.max_seq_len

    args.save_dir = os.path.join(PROJECT_ROOT, args.out_dir)

    # 创建模型保存目录
    os.makedirs(args.save_dir, exist_ok=True)

    # 设置随机种子
    torch.manual_seed(42)

    # 确定设备类型
    device_type = "cuda" if "cuda" in args.device else "cpu"

    # 设置混合精度训练上下文
    ctx = nullcontext() if device_type == "cpu" else torch.autocast(
        device_type="cuda",
        dtype=getattr(torch, args.dtype)
    )

    # ==================== 模型和数据初始化 ====================
    model, tokenizer = init_model()

    # 创建训练数据集
    train_ds = PretrainDataset(
        args.data_path,
        tokenizer,
        max_length=max_seq_len
    )
    # 创建数据加载器
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        pin_memory=True,
        drop_last=False,
        shuffle=True,
        num_workers=args.num_workers
    )
    # ==================== 优化器初始化 ====================
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(args.dtype == "float16" and device_type == "cuda")
    )
    optimizer = optim.Adam(
        model.parameters(),
        lr=args.learning_rate
    )
    # ==================== 开始训练 ====================
    iter_per_epoch = len(train_loader)
    progress = {}
    if args.use_swanlab:
        import swanlab
        checkpoint = Path(args.save_dir) / f"pretrain_{lm_config.dim}_{lm_config.n_layers}_{lm_config.vocab_size}.pth"
        run, progress_path, progress = start_tracking(checkpoint)
    step_offset = progress.get("step", 0)
    epoch_offset = progress.get("epoch", 0)
    total_tokens = progress.get("tokens", 0)
    try:
        for epoch in range(args.epochs):
            train_epoch(epoch)
    finally:
        if args.use_swanlab:
            swanlab.finish()
