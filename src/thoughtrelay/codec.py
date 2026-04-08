"""THOUGHTRELAY 二进制编解码器 —— 编码和解码 LATENT 载荷。

线路格式：
    字节 0-1:    魔数（0x4156）
    字节 2:       版本（0x01）
    字节 3:       标志（第 0 位=已压缩，第 1 位=有映射，第 2 位=KV-cache）
    字节 4-7:    载荷长度（uint32 LE）—— 元数据 + 张量字节
    字节 8-11:   元数据长度（uint32 LE）
    字节 12..N:  Protobuf 编码的 Metadata
    字节 N..:    原始张量字节（可选 zstd 压缩）
"""

import struct
import zlib

from . import thoughtrelay_pb2
from .compression import compress, decompress
from .errors import DecodeError, InvalidMagicError, UnsupportedVersionError
from .types import (
    FLAG_COMPRESSED,
    FLAG_HAS_MAP,
    FLAG_KV_CACHE,
    HEADER_SIZE,
    MAGIC,
    PROTOCOL_VERSION,
    THOUGHTRELAYHeader,
    THOUGHTRELAYMessage,
    THOUGHTRELAYMetadata,
    CommunicationMode,
    CompressionLevel,
    DataType,
    PayloadType,
)

# struct 格式：2s 魔数，B 版本，B 标志，I 载荷长度，I 元数据长度
_HEADER_FMT = "<2sBBII"


def encode(
    payload: bytes,
    metadata: THOUGHTRELAYMetadata,
    compression: CompressionLevel = CompressionLevel.NONE,
) -> bytes:
    """将二进制载荷和元数据编码为 THOUGHTRELAY 消息。

    参数:
        payload: 原始张量字节（隐藏状态、KV-cache 或嵌入向量）。
        metadata: 所有字段已设置的 THOUGHTRELAYMetadata。
        compression: 载荷的压缩级别。

    返回:
        THOUGHTRELAY 消息的原始字节。
    """
    # 构建 protobuf 元数据
    meta_pb = thoughtrelay_pb2.Metadata(
        session_id=metadata.session_id,
        source_agent_id=metadata.source_agent_id,
        target_agent_id=metadata.target_agent_id,
        model_id=metadata.model_id,
        hidden_dim=metadata.hidden_dim,
        num_layers=metadata.num_layers,
        payload_type=int(metadata.payload_type),
        dtype=int(metadata.dtype),
        tensor_shape=list(metadata.tensor_shape),
        mode=int(metadata.mode),
        thoughtrelay_map_id=metadata.thoughtrelay_map_id,
    )
    if compression != CompressionLevel.NONE:
        meta_pb.compression = "zstd"
    if metadata.extra:
        for k, v in metadata.extra.items():
            meta_pb.extra[k] = v

    # 压缩前载荷的 CRC32 校验和，用于完整性验证
    meta_pb.payload_checksum = zlib.crc32(payload) & 0xFFFFFFFF

    meta_bytes = meta_pb.SerializeToString()

    # 载荷，可选压缩
    payload_bytes = payload
    if compression != CompressionLevel.NONE:
        payload_bytes = compress(payload_bytes, level=compression)

    # 总载荷 = 元数据 + 张量字节
    total_payload_length = len(meta_bytes) + len(payload_bytes)

    # 标志位
    flags = 0
    if compression != CompressionLevel.NONE:
        flags |= FLAG_COMPRESSED
    if metadata.thoughtrelay_map_id:
        flags |= FLAG_HAS_MAP
    if metadata.payload_type == PayloadType.KV_CACHE:
        flags |= FLAG_KV_CACHE
    # 打包头部
    header = struct.pack(
        _HEADER_FMT,
        MAGIC,
        PROTOCOL_VERSION,
        flags,
        total_payload_length,
        len(meta_bytes),
    )

    return header + meta_bytes + payload_bytes


def decode(data: bytes) -> THOUGHTRELAYMessage:
    """将 THOUGHTRELAY 二进制消息解码为 THOUGHTRELAYMessage。

    参数:
        data: THOUGHTRELAY 消息的原始字节。

    返回:
        包含头部、元数据和载荷的 THOUGHTRELAYMessage。

    异常:
        InvalidMagicError: 魔数字节不匹配。
        UnsupportedVersionError: 协议版本未知。
        DecodeError: 消息格式错误。
    """
    if len(data) < HEADER_SIZE:
        raise DecodeError(f"Message too short: {len(data)} bytes, need at least {HEADER_SIZE}")

    magic, version, flags, payload_length, metadata_length = struct.unpack(
        _HEADER_FMT, data[:HEADER_SIZE]
    )

    if magic != MAGIC:
        raise InvalidMagicError(magic)
    if version != PROTOCOL_VERSION:
        raise UnsupportedVersionError(version)

    expected = HEADER_SIZE + payload_length
    if len(data) < expected:
        raise DecodeError(
            f"Message truncated: expected {expected} bytes, got {len(data)}"
        )

    # 解析 protobuf 元数据
    meta_start = HEADER_SIZE
    meta_end = meta_start + metadata_length
    meta_pb = thoughtrelay_pb2.Metadata()
    meta_pb.ParseFromString(data[meta_start:meta_end])

    # 提取原始载荷字节
    raw_payload = data[meta_end:meta_start + payload_length]

    # 如果需要则解压
    is_compressed = bool(flags & FLAG_COMPRESSED)
    if is_compressed:
        raw_payload = decompress(raw_payload)

    # 如果存在校验和则验证载荷完整性
    if meta_pb.HasField("payload_checksum"):
        expected_crc = meta_pb.payload_checksum
        actual_crc = zlib.crc32(raw_payload) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            raise DecodeError(
                f"Payload checksum mismatch: expected {expected_crc:#010x}, "
                f"got {actual_crc:#010x}. Message may be corrupted."
            )

    # 安全解码枚举 —— 拒绝未知线路值并给出明确错误，
    # 而不是崩溃（ValueError）或静默损坏（错误的 dtype）。
    try:
        dtype_enum = DataType(meta_pb.dtype)
    except ValueError:
        raise DecodeError(
            f"Unknown dtype value {meta_pb.dtype} in THOUGHTRELAY message. "
            f"Known values: {[e.value for e in DataType]}. "
            "Upgrade your THOUGHTRELAY SDK to decode this message."
        )
    try:
        payload_type_enum = PayloadType(meta_pb.payload_type)
    except ValueError:
        raise DecodeError(
            f"Unknown payload_type value {meta_pb.payload_type} in THOUGHTRELAY message. "
            f"Known values: {[e.value for e in PayloadType]}. "
            "Upgrade your THOUGHTRELAY SDK to decode this message."
        )
    try:
        mode_enum = CommunicationMode(meta_pb.mode)
    except ValueError:
        raise DecodeError(
            f"Unknown communication mode value {meta_pb.mode} in THOUGHTRELAY message. "
            f"Known values: {[e.value for e in CommunicationMode]}. "
            "Upgrade your THOUGHTRELAY SDK to decode this message."
        )

    metadata = THOUGHTRELAYMetadata(
        session_id=meta_pb.session_id,
        source_agent_id=meta_pb.source_agent_id,
        target_agent_id=meta_pb.target_agent_id,
        model_id=meta_pb.model_id,
        hidden_dim=meta_pb.hidden_dim,
        num_layers=meta_pb.num_layers,
        payload_type=payload_type_enum,
        dtype=dtype_enum,
        tensor_shape=tuple(meta_pb.tensor_shape),
        mode=mode_enum,
        compression="zstd" if is_compressed else None,
        thoughtrelay_map_id=meta_pb.thoughtrelay_map_id,
        extra=dict(meta_pb.extra),
    )

    header = THOUGHTRELAYHeader(
        magic=magic,
        version=version,
        flags=flags,
        payload_length=payload_length,
        metadata_length=metadata_length,
    )

    return THOUGHTRELAYMessage(
        header=header,
        metadata=metadata,
        payload=raw_payload,
        raw_size=len(data),
    )


# --- 便捷编码器 ---


def encode_kv_cache(
    kv_bytes: bytes,
    metadata: THOUGHTRELAYMetadata,
    compression: CompressionLevel = CompressionLevel.NONE,
) -> bytes:
    """将序列化的 KV-cache 字节编码为 THOUGHTRELAY 消息。"""
    metadata.payload_type = PayloadType.KV_CACHE
    return encode(kv_bytes, metadata, compression)
