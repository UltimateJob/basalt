from __future__ import annotations

import asyncio
import os
import signal
from pathlib import Path

import httpx

from . import config


def _tail(path: Path, lines: int = 24) -> str:
    try:
        data = path.read_bytes()
    except OSError:
        return ""
    text = data[-12000:].decode("utf-8", "replace")
    return "\n".join(text.splitlines()[-lines:])


class Runtime:
    """Owns one local inference backend process at a time."""

    def __init__(self) -> None:
        self.proc: asyncio.subprocess.Process | None = None
        self.model_id: str | None = None
        self.model_name: str | None = None
        self.phase = "idle"          # idle | loading | ready | error
        self.error: str | None = None
        self._lock = asyncio.Lock()
        self._load_task: asyncio.Task | None = None
        self._log = None
        self._log_path: Path | None = None

    @property
    def base_url(self) -> str:
        return f"http://{config.BACKEND_HOST}:{config.BACKEND_PORT}"

    def _command(self, model: dict):
        path = Path(model["path"])
        if not path.exists():
            raise RuntimeError(f"model path not found: {path}")

        if model["backend"] == "mlx":
            if not config.MLX_PYTHON.exists():
                raise RuntimeError(f"MLX python not found: {config.MLX_PYTHON}")
            cmd = [
                str(config.MLX_PYTHON),
                "-m", "mlx_lm.server",
                "--model", str(path),
                "--host", config.BACKEND_HOST,
                "--port", str(config.BACKEND_PORT),
                "--max-tokens", "4096",
                "--log-level", "INFO",
            ]
            env = dict(os.environ)
            if config.MLX_PR_PATH.exists():
                env["PYTHONPATH"] = str(config.MLX_PR_PATH)
            return cmd, env, str(path)

        if model["backend"] == "llama":
            if not config.LLAMA_SERVER.exists():
                raise RuntimeError(f"llama-server not found: {config.LLAMA_SERVER}")
            cmd = [
                str(config.LLAMA_SERVER),
                "-m", str(path),
                "-c", "16384",
                "--host", config.BACKEND_HOST,
                "--port", str(config.BACKEND_PORT),
                "--jinja",
                "--alias", "basalt-q4km",
            ]
            return cmd, dict(os.environ), "basalt-q4km"

        raise RuntimeError(f"unknown backend: {model['backend']}")

    async def ensure(self, model_id: str | None = None) -> None:
        model = config.model_by_id(model_id or self.model_id)
        async with self._lock:
            if (
                self.phase == "ready"
                and self.model_id == model["id"]
                and self.proc is not None
                and self.proc.returncode is None
            ):
                return
            await self._stop_locked()
            self.model_id = model["id"]
            self.phase = "loading"
            self.error = None
            self._log_path = config.LOG_DIR / f"{model['id']}.log"
            self._log = self._log_path.open("wb")
            try:
                cmd, env, model_name = self._command(model)
                self.model_name = model_name
                self.proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    cwd=str(config.MODEL_ROOT),
                    env=env,
                    stdout=self._log,
                    stderr=asyncio.subprocess.STDOUT,
                    start_new_session=True,
                )
            except Exception as exc:
                self.phase = "error"
                self.error = str(exc)
                if self._log:
                    self._log.close()
                    self._log = None
                raise

            deadline = asyncio.get_running_loop().time() + 240
            async with httpx.AsyncClient(timeout=3.0) as client:
                while asyncio.get_running_loop().time() < deadline:
                    if self.proc.returncode is not None:
                        self.phase = "error"
                        self.error = (
                            f"backend exited with code {self.proc.returncode}\n"
                            + _tail(self._log_path)
                        )
                        raise RuntimeError(self.error)
                    try:
                        response = await client.get(f"{self.base_url}/v1/models")
                        if response.status_code == 200:
                            self.phase = "ready"
                            return
                    except Exception:
                        pass
                    await asyncio.sleep(0.5)

            self.phase = "error"
            self.error = "backend did not become ready within 240s\n" + _tail(self._log_path or Path())
            await self._stop_locked()
            raise RuntimeError(self.error)

    def start_background(self, model_id: str) -> None:
        if (
            self._load_task
            and not self._load_task.done()
            and self.model_id == model_id
        ):
            return
        self._load_task = asyncio.create_task(self.ensure(model_id))

    async def stop(self) -> None:
        async with self._lock:
            await self._stop_locked()

    async def _stop_locked(self) -> None:
        if self.proc and self.proc.returncode is None:
            self.phase = "idle"
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass
            try:
                await asyncio.wait_for(self.proc.wait(), timeout=8)
            except asyncio.TimeoutError:
                try:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
                await self.proc.wait()
        self.proc = None
        self.model_id = None
        self.model_name = None
        self.phase = "idle"
        self.error = None
        if self._log:
            self._log.close()
            self._log = None

    def status(self) -> dict:
        return {
            "phase": self.phase,
            "model_id": self.model_id,
            "model_name": self.model_name,
            "pid": self.proc.pid if self.proc and self.proc.returncode is None else None,
            "port": config.BACKEND_PORT,
            "error": self.error,
            "log_tail": _tail(self._log_path) if self._log_path else "",
            "workspace": str(config.WORKSPACE),
            "studio": {"host": config.STUDIO_HOST, "port": config.STUDIO_PORT},
        }


runtime = Runtime()