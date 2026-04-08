"""THOUGHTRELAY binary codec — encode and decode latent payloads.

Wire format:
    Bytes 0-1:    Magic (0x4156)
    Byte 2:       Version (0x01)
    Byte 3:       Flags (bit 0=compressed, bit 1=has_map, bit 2=kv_cache)
    Bytes 4-7:    Payload length (uint32 LE) — metadata + tensor bytes
    Bytes 8-11:   Metadata length (uint32 LE)
    Bytes 12..N:  Protobuf-encoded Metadata
    Bytes N..:    Raw tensor bytes (optionally zstd-compressed)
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

# struct format: 2s magic, B version, B flags, I payload_len, I metadata_len
_HEADER_FMT = "<2sBBII"


def encode(
    payload: bytes,
    metadata: THOUGHTRELAYMetadata,
    compression: CompressionLevel = CompressionLevel.NONE,
) -> bytes:
    """Encode a binary payload + metadata into an THOUGHTRELAY message.

    Args:
        payload: Raw tensor bytes (hidden state, KV-cache, or embedding).
        metadata: THOUGHTRELAYMetadata with all fields set.
        compression: Compression level for the payload.

    Returns:
        Raw bytes of the THOUGHTRELAY message.
    """
    # Build protobuf metadata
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

    # CRC32 of pre-compression payload for integrity verification
    meta_pb.payload_checksum = zlib.crc32(payload) & 0xFFFFFFFF

    meta_bytes = meta_pb.SerializeToString()

    # Payload, optionally compressed
    payload_bytes = payload
    if compression != CompressionLevel.NONE:
        payload_bytes = compress(payload_bytes, level=compression)

    # Total payload = metadata + tensor bytes
    total_payload_length = len(meta_bytes) + len(payload_bytes)

    # Flags
    flags = 0
    if compression != CompressionLevel.NONE:
        flags |= FLAG_COMPRESSED
    if metadata.thoughtrelay_map_id:
        flags |= FLAG_HAS_MAP
    if metadata.payload_type == PayloadType.KV_CACHE:
        flags |= FLAG_KV_CACHE
    # Pack header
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
    """Decode an THOUGHTRELAY binary message into an THOUGHTRELAYMessage.

    Args:
        data: Raw bytes of an THOUGHTRELAY message.

    Returns:
        Decoded THOUGHTRELAYMessage with header, metadata, and payload.

    Raises:
        InvalidMagicError: If magic bytes don't match.
        UnsupportedVersionError: If protocol version is unknown.
        DecodeError: If the message is malformed.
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

    # Parse protobuf metadata
    meta_start = HEADER_SIZE
    meta_end = meta_start + metadata_length
    meta_pb = thoughtrelay_pb2.Metadata()
    meta_pb.ParseFromString(data[meta_start:meta_end])

    # Extract raw payload bytes
    raw_payload = data[meta_end:meta_start + payload_length]

    # Decompress if needed
    is_compressed = bool(flags & FLAG_COMPRESSED)
    if is_compressed:
        raw_payload = decompress(raw_payload)

    # Verify payload integrity if checksum is present
    if meta_pb.HasField("payload_checksum"):
        expected_crc = meta_pb.payload_checksum
        actual_crc = zlib.crc32(raw_payload) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            raise DecodeError(
                f"Payload checksum mismatch: expected {expected_crc:#010x}, "
                f"got {actual_crc:#010x}. Message may be corrupted."
            )

    # Decode enums safely — reject unknown wire values with a clear error
    # instead of crashing (ValueError) or silently corrupting (wrong dtype).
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


# --- Convenience encoders ---


def encode_kv_cache(
    kv_bytes: bytes,
    metadata: THOUGHTRELAYMetadata,
    compression: CompressionLevel = CompressionLevel.NONE,
) -> bytes:
    """Encode serialized KV-cache bytes into an THOUGHTRELAY message."""
    metadata.payload_type = PayloadType.KV_CACHE
    return encode(kv_bytes, metadata, compression)


