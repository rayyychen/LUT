import argparse
from pathlib import Path

import torch
import yaml
from relunn import ReluNN
from qpwl import QPWL


def main(cfg_path):
    cfg_path = Path(cfg_path).resolve()
    try:
        config_name = cfg_path.relative_to(Path(__file__).resolve().parent)
    except ValueError:
        config_name = Path(*cfg_path.parts[1:])
    output_dir = Path("log") / config_name.with_suffix("")
    torch.manual_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        torch.cuda.manual_seed(42)
    with open(cfg_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    if config.get('output_dir'):
        output_dir = Path(config['output_dir'])
    print(f"Output directory: {output_dir}")

    # Step 1: Training ReluNN
    if config['train']:
        print("=== Step 1: Training ReluNN ===")
        model = ReluNN(
            num_entries=config['num_entries'],
            x_range=tuple(config['x_range']),
            func_name=config['func_name'],
            criterion_name=config['criterion_name']
        )
        model.to(device)
        model.train_model(
            total_epochs=config['train_epochs'],
            warmup_epochs=1000,
            base_lr=config['train_lr'],
            weight_decay=config['weight_decay'],
            range_weight=config['range_weight'],
            prox_weight=config['prox_weight'],
            output_dir=output_dir,
        )

    # Step 2: QAT with QPWL
    if config['qat']:
        print("\n=== Step 2: QAT Training with QPWL ===")
        ckpt_path = output_dir / f"{config['num_entries']}entry.pt"
        qpwl_model = QPWL(
            num_entries=config['num_entries'],
            x_range=tuple(config['x_range']),
            func_name=config['func_name'],
            criterion_name=config['criterion_name'],
            ckpt_path=ckpt_path,
            bits=config['bits'],
        )
        qpwl_model.to(device)

        qpwl_model.qat(
            total_epochs=config['qat_epochs'],
            lr=config['qat_lr'],
            output_dir=output_dir,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ReluNN and QPWL from a YAML configuration.")
    parser.add_argument("--config", default="config/gelu.yaml", help="Path to the YAML configuration file.")
    args = parser.parse_args()
    main(args.config)
