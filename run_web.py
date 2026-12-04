# -*- coding: utf-8 -*-
"""交通标志识别可视化 Web 系统启动入口（请在 conda sign 环境中运行）。"""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("POLARS_SKIP_CPU_CHECK", "1")
os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(tempfile.gettempdir()) / "yolo_cfg"))

import uvicorn  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="启动基于深度学习的交通标志识别 Web 系统")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址（默认 127.0.0.1）")
    parser.add_argument("--port", type=int, default=8000, help="监听端口（默认 8000）")
    parser.add_argument("--reload", action="store_true", help="开发模式下开启代码热重载")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    display_host = "127.0.0.1" if args.host == "0.0.0.0" else args.host
    print(f"交通标志识别 Web 系统已启动: http://{display_host}:{args.port}")
    uvicorn.run("web.app:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
