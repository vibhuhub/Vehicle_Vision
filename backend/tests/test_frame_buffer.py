import numpy as np

from app.source.frame_buffer import LatestFrameBuffer


def main() -> None:
    buffer = LatestFrameBuffer()

    test_frame = np.zeros(
        (480, 640, 3),
        dtype=np.uint8,
    )

    buffer.write(
        test_frame,
        frame_id=1,
        source_timestamp=0.04,
        source_fps=25.0,
    )

    packet = buffer.read()

    assert packet is not None
    assert packet.frame_id == 1
    assert packet.width == 640
    assert packet.height == 480
    assert packet.source_fps == 25.0

    print("FrameBuffer test passed.")
    print(buffer.status())
    print(packet.metadata())


if __name__ == "__main__":
    main()