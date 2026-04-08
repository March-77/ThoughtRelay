"""基准测试的结果保存工具。"""

import json
import os
from datetime import datetime
from typing import Any, Dict


def save_results(
    data: Dict[str, Any],
    output_dir: str,
    benchmark_name: str,
    model_name: str,
    mode: str,
    n_samples: int,
) -> str:
    """将基准测试结果保存到带时间戳的 JSON 文件。

    返回输出文件路径。
    """
    os.makedirs(output_dir, exist_ok=True)

    model_short = model_name.split("/")[-1].lower()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{benchmark_name}_{model_short}_{mode}_n{n_samples}_{timestamp}.json"
    output_path = os.path.join(output_dir, filename)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)
    print(f"\nResults saved to: {output_path}")

    # 同时写入最新副本以便快速访问
    latest_path = os.path.join(output_dir, f"{benchmark_name}_latest.json")
    with open(latest_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)
    print(f"Latest copy: {latest_path}")

    return output_path
