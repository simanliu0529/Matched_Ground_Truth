"""同时启动数据库拼接前端和独立验证前端。"""

from __future__ import annotations

import subprocess
import socket
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent
APPS = (
    ("数据库拼接", ROOT / "stitch_db_app.py", 8501),
    ("切割验证", ROOT / "stitch_validation_app.py", 8502),
)
LOG_DIR = ROOT / "artifacts" / "logs"


def port_is_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.25)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def wait_until_ready(process: subprocess.Popen, port: int, timeout: float = 20.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"端口 {port} 的前端启动失败，退出码 {process.returncode}")
        if port_is_open(port):
            return
        time.sleep(0.2)
    raise TimeoutError(f"等待端口 {port} 启动超时")


def main() -> None:
    processes: list[subprocess.Popen] = []
    log_files = []
    try:
        occupied = [port for _, _, port in APPS if port_is_open(port)]
        expected_ports = [port for _, _, port in APPS]
        if occupied == expected_ports:
            print("两个前端已经在运行，无需重复启动：", flush=True)
            for name, _, port in APPS:
                print(f"[运行中] {name}: http://127.0.0.1:{port}", flush=True)
            print("如需完全重启，请先关闭旧服务，再运行本命令。", flush=True)
            return
        if occupied:
            raise RuntimeError(
                f"端口 {occupied} 已被占用，但另一前端未运行。"
                "请先关闭占用端口的旧进程再重新启动。"
            )
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        for name, app, port in APPS:
            command = [
                sys.executable, "-m", "streamlit", "run", str(app),
                "--server.port", str(port),
                "--server.address", "localhost",
                "--server.headless", "true",
                "--browser.gatherUsageStats", "false",
            ]
            log_file = (LOG_DIR / f"streamlit_{port}.log").open("w", encoding="utf-8")
            log_files.append(log_file)
            process = subprocess.Popen(
                command, cwd=ROOT, stdout=log_file, stderr=subprocess.STDOUT,
            )
            processes.append(process)
        for (name, _, port), process in zip(APPS, processes):
            wait_until_ready(process, port)
            print(f"[已就绪] {name}: http://127.0.0.1:{port}", flush=True)
        print(f"日志目录: {LOG_DIR}", flush=True)
        print("两个前端已就绪；按 Ctrl+C 同时停止。", flush=True)
        for process in processes:
            process.wait()
    except (RuntimeError, TimeoutError) as exc:
        print(f"启动失败：{exc}", file=sys.stderr, flush=True)
    except KeyboardInterrupt:
        print("\n正在停止两个前端……", flush=True)
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
        for log_file in log_files:
            log_file.close()


if __name__ == "__main__":
    main()
