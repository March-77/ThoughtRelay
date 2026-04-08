"""THOUGHTRELAY HTTP/2 传输层 — 客户端和 FastAPI 服务器工厂。"""

import json
from typing import Any, Awaitable, Callable, Dict, Optional

try:
    import httpx
except ImportError:
    raise ImportError(
        "httpx 是 THOUGHTRELAY 传输层所需的依赖。安装方式：pip install thoughtrelay[transport]"
    )

from .codec import decode, encode
from .errors import HandshakeError, TransportError
from .fallback import JSONMessage
from .handshake import CompatibilityResolver, HelloMessage
from .types import (
    CONTENT_TYPE,
    THOUGHTRELAY_VERSION_HEADER,
    THOUGHTRELAYMessage,
    THOUGHTRELAYMetadata,
    CompressionLevel,
    ModelIdentity,
    SessionInfo,
)


class THOUGHTRELAYClient:
    """用于发送 THOUGHTRELAY 二进制和 JSON 消息的 HTTP/2 客户端。"""

    def __init__(
        self,
        base_url: str,
        agent_id: str = "default",
        model_identity: Optional[ModelIdentity] = None,
        token: Optional[str] = None,
        timeout: float = 30.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.agent_id = agent_id
        self.model_identity = model_identity
        self.token = token
        self._client = httpx.Client(
            http2=True,
            timeout=timeout,
            base_url=self.base_url,
        )
        self._session_info: Optional[SessionInfo] = None

    def _headers(self) -> Dict[str, str]:
        headers = {
            "Content-Type": CONTENT_TYPE,
            "THOUGHTRELAY-Version": THOUGHTRELAY_VERSION_HEADER,
            "THOUGHTRELAY-Agent-ID": self.agent_id,
        }
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    def handshake(self) -> SessionInfo:
        """与远程代理执行握手以协商通信模式。

        返回:
            包含协商模式和 session_id 的 SessionInfo。
        """
        if self.model_identity is None:
            raise HandshakeError("model_identity required for handshake")

        hello = HelloMessage(
            agent_id=self.agent_id,
            identity=self.model_identity,
        )

        headers = {
            "Content-Type": "application/json",
            "THOUGHTRELAY-Version": THOUGHTRELAY_VERSION_HEADER,
            "THOUGHTRELAY-Agent-ID": self.agent_id,
        }
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"

        resp = self._client.post(
            "/thoughtrelay/v2/handshake",
            content=json.dumps(hello.to_dict()).encode(),
            headers=headers,
        )

        if resp.status_code >= 400:
            raise HandshakeError(f"Handshake failed: {resp.status_code} {resp.text}")

        data = resp.json()
        remote_identity = ModelIdentity.from_dict(data.get("identity", {}))

        session_info = CompatibilityResolver.resolve(self.model_identity, remote_identity)
        # 使用服务器提供的 session_id（如果可用）
        if "session_id" in data:
            session_info.session_id = data["session_id"]

        self._session_info = session_info
        return session_info

    def transmit(
        self,
        payload: bytes,
        metadata: THOUGHTRELAYMetadata,
        compression: CompressionLevel = CompressionLevel.NONE,
    ) -> httpx.Response:
        """编码并发送二进制负载到远程代理。

        返回原始 httpx.Response。
        """
        data = encode(payload, metadata, compression)

        resp = self._client.post(
            "/thoughtrelay/v2/transmit", content=data, headers=self._headers()
        )

        if resp.status_code >= 400:
            raise TransportError(
                f"Transmit failed: {resp.status_code} {resp.text}",
                status_code=resp.status_code,
            )
        return resp

    def send_text(self, message: JSONMessage) -> httpx.Response:
        """发送 JSON 回退消息。

        参数:
            message: 要发送的 JSONMessage。

        返回:
            来自服务器的 httpx.Response。
        """
        headers = {
            "Content-Type": "application/json",
            "THOUGHTRELAY-Version": THOUGHTRELAY_VERSION_HEADER,
            "THOUGHTRELAY-Agent-ID": self.agent_id,
        }
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"

        resp = self._client.post(
            "/thoughtrelay/v2/text",
            content=message.to_json().encode(),
            headers=headers,
        )

        if resp.status_code >= 400:
            raise TransportError(
                f"Text send failed: {resp.status_code} {resp.text}",
                status_code=resp.status_code,
            )
        return resp

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "THOUGHTRELAYClient":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


# --- FastAPI 服务器工厂 ---

THOUGHTRELAYHandler = Callable[[THOUGHTRELAYMessage], Awaitable[dict]]
TextHandler = Callable[[JSONMessage], Awaitable[dict]]
HandshakeHandler = Callable[[HelloMessage], Awaitable[dict]]


def create_app(
    handler: THOUGHTRELAYHandler,
    text_handler: Optional[TextHandler] = None,
    handshake_handler: Optional[HandshakeHandler] = None,
    **fastapi_kwargs: Any,
) -> Any:
    """创建带有 THOUGHTRELAY 端点的 FastAPI 应用。

    端点:
        POST /thoughtrelay/v2/handshake — 握手协商
        POST /thoughtrelay/v2/transmit — 二进制负载传输
        POST /thoughtrelay/v2/text — JSON 回退消息
        GET /health — 健康检查

    参数:
        handler: 异步函数 (THOUGHTRELAYMessage) -> dict，处理二进制消息。
        text_handler: 异步函数 (JSONMessage) -> dict，处理文本消息。
        handshake_handler: 异步函数 (HelloMessage) -> dict，处理握手。
        **fastapi_kwargs: 传递给 FastAPI() 的额外关键字参数。

    返回:
        FastAPI 应用实例。
    """
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse

    app = FastAPI(title="THOUGHTRELAY Agent", **fastapi_kwargs)

    # --- THOUGHTRELAY v2 HTTP 绑定端点 ---

    @app.post("/thoughtrelay/v2/handshake")
    async def v2_handshake(request: Request) -> JSONResponse:
        try:
            body = await request.json()
            hello = HelloMessage.from_dict(body)
        except Exception as exc:
            return JSONResponse(
                {"success": False, "message": f"Invalid handshake: {exc}"},
                status_code=400,
            )

        if handshake_handler:
            result = await handshake_handler(hello)
            return JSONResponse({"success": True, **result})

        # 默认行为：回传身份信息供客户端解析
        return JSONResponse({
            "success": True,
            "agent_id": hello.agent_id,
            "identity": hello.identity.to_dict() if hello.identity else {},
        })

    @app.post("/thoughtrelay/v2/transmit")
    async def v2_transmit(request: Request) -> JSONResponse:
        body = await request.body()
        try:
            msg = decode(body)
        except Exception as exc:
            return JSONResponse(
                {"success": False, "message": str(exc)},
                status_code=400,
            )

        result = await handler(msg)
        return JSONResponse({"success": True, **result})

    @app.post("/thoughtrelay/v2/text")
    async def v2_text(request: Request) -> JSONResponse:
        if text_handler is None:
            return JSONResponse(
                {"success": False, "message": "Text handler not configured"},
                status_code=501,
            )
        try:
            body = await request.json()
            msg = JSONMessage.from_dict(body)
        except Exception as exc:
            return JSONResponse(
                {"success": False, "message": f"Invalid message: {exc}"},
                status_code=400,
            )

        result = await text_handler(msg)
        return JSONResponse({"success": True, **result})

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok"}

    return app
