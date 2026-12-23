"""本地开发服务。提供真实模型 API，可选托管 Vite 编译结果。"""

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import mimetypes
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import torch

from .catalog import CHARTS, analysis_data
from .lab import Laboratory


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MAX_REQUEST_BYTES = 4096
CHART_NAMES = {name for _, name, _ in CHARTS}
ARCHITECTURES = {
    "task1": "arch_task1",
    "task2": "arch_task2",
    "task3": "arch_task3",
    "task4-one": "arch_task4",
    "task4-closed": "arch_task4",
    "task-t": "arch_task_t",
}
LOG = logging.getLogger(__name__)


class RequestHandler(BaseHTTPRequestHandler):
    """提供限定路径的同源 JSON、题图和报告图件。"""

    def _send_bytes(self, payload, media_type, status, cache):
        """写出带缓存策略与安全头的响应体。
        Args:
            payload (bytes): 响应正文。
            media_type (str): Content-Type 字段。
            status (HTTPStatus): HTTP 状态码。
            cache (str): Cache-Control 字段。
        """
        self.send_response(status)
        self.send_header("Content-Type", media_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        try:
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            # 用户切换任务时可能已取消原请求。
            return

    def _json(self, value, status=HTTPStatus.OK):
        """序列化并发送 JSON 响应。
        Args:
            value (object): 可序列化的响应对象。
            status (HTTPStatus): HTTP 状态码。
        """
        payload = json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
        self._send_bytes(payload, "application/json; charset=utf-8", status, "no-store")

    def _file(self, path, cache="no-cache"):
        """发送本地文件内容，缺失时返回 404。
        Args:
            path (Path): 允许访问的文件路径。
            cache (str): Cache-Control 字段。
        """
        if not path.is_file():
            self._json({"error": "文件不存在"}, HTTPStatus.NOT_FOUND)
            return
        guessed_type = mimetypes.guess_type(path)[0]
        media_type = guessed_type or "application/octet-stream"
        if path.suffix == ".md":
            media_type = "text/plain; charset=utf-8"
        self._send_bytes(path.read_bytes(), media_type, HTTPStatus.OK, cache)

    def do_GET(self):
        """分发状态、归档、报告及仅限 Omniglot 根目录的题图。"""
        target = urlsplit(self.path)
        try:
            if target.path == "/api/health":
                self._json({"ok": True})
            elif target.path == "/api/catalog":
                with self.server.lab.lock:
                    self._json(self.server.lab.catalog())
            elif target.path == "/api/analysis":
                self._json(analysis_data(self.server.report))
            elif target.path == "/api/analysis/source":
                self._file(PROJECT_ROOT / "docs" / "analysis.md")
            elif target.path.startswith("/api/charts/"):
                name = target.path.removeprefix("/api/charts/")
                if name not in CHART_NAMES:
                    self._json({"error": "图件不存在"}, HTTPStatus.NOT_FOUND)
                    return
                self._file(self.server.report / f"{name}.png")
            elif target.path.startswith("/api/architecture/"):
                task = target.path.removeprefix("/api/architecture/")
                name = ARCHITECTURES.get(task)
                if not name:
                    self._json({"error": "图件不存在"}, HTTPStatus.NOT_FOUND)
                    return
                self._file(PROJECT_ROOT / "docs" / "docs-figures" / f"{name}.png")
            elif target.path == "/api/image":
                query_paths = parse_qs(target.query).get("path", [""])
                image = query_paths[0]
                with self.server.lab.lock:
                    samples = self.server.lab.samples
                path = (samples.root / image).resolve()
                if image not in samples.image_paths or not path.is_relative_to(samples.root):
                    self._json({"error": "样本不存在"}, HTTPStatus.NOT_FOUND)
                    return
                self._file(path, "public, max-age=3600")
            elif not target.path.startswith("/api/"):
                relative = target.path.removeprefix("/") or "index.html"
                path = (self.server.frontend / relative).resolve()
                if not path.is_relative_to(self.server.frontend):
                    self._json({"error": "路径不存在"}, HTTPStatus.NOT_FOUND)
                    return
                self._file(path)
            else:
                self._json({"error": "接口不存在"}, HTTPStatus.NOT_FOUND)
        except (OSError, ValueError) as error:
            self._json({"error": str(error)}, HTTPStatus.UNPROCESSABLE_ENTITY)

    def do_POST(self):
        """解析一次计算请求，并以 JSON 返回可展示的真实数值。"""
        if urlsplit(self.path).path != "/api/calculate":
            self._json({"error": "接口不存在"}, HTTPStatus.NOT_FOUND)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= MAX_REQUEST_BYTES:
                raise ValueError("请求长度超出范围")
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                raise ValueError("请求应为 JSON 对象")
            identifier = data.get("archive")
            alphabet = data.get("alphabet")
            if not isinstance(identifier, str) or (alphabet is not None and not isinstance(alphabet, str)):
                raise ValueError("归档和字母表需要是文本")
            result = self.server.lab.calculate(
                identifier, data.get("seed"), alphabet, data.get("backward", False),
                data.get("margin"), data.get("augment", False),
            )
            self._json(result)
        except (OSError, ValueError) as error:
            self._json({"error": str(error)}, HTTPStatus.UNPROCESSABLE_ENTITY)
        except (RuntimeError, KeyError, TypeError) as error:
            LOG.warning("演示计算失败：%s", error, exc_info=True)
            self._json({"error": "无法加载该归档或完成计算，请检查后端日志"}, HTTPStatus.UNPROCESSABLE_ENTITY)


def main():
    """监听本机端口，前端可使用 Vite 代理或同源的编译产物。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "omniglot-py")
    parser.add_argument("--runs-dir", type=Path, default=PROJECT_ROOT / "runs")
    parser.add_argument("--report-dir", type=Path, default=PROJECT_ROOT / "docs" / "report")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads 必须是正整数")
    torch.set_num_threads(args.threads)
    # 保留操作层级；ViT 的融合快速路径可能绕过用于展示的子算子。
    torch.backends.mha.set_fastpath_enabled(False)
    with ThreadingHTTPServer(("127.0.0.1", args.port), RequestHandler) as server:
        server.lab = Laboratory(args.data_dir.resolve(), args.runs_dir.resolve())
        server.report = args.report_dir.resolve()
        server.frontend = (PROJECT_ROOT / "web" / "frontend" / "dist").resolve()
        print(f"Omniglot API  http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            return


if __name__ == "__main__":
    main()
