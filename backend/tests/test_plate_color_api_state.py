from __future__ import annotations

from app.core.state import RecognitionResult


def main() -> None:
    result = RecognitionResult(
        plate="TN12X3196",
        plate_color="WHITE",
        plate_color_confidence=0.91,
        power_type="NON_EV",
        ev_confidence=0.97,
        valid_plate=True,
    )

    payload = result.to_dict()

    assert payload["plate_color"] == "WHITE"
    assert payload["plate_color_confidence"] == 0.91
    assert payload["power_type"] == "NON_EV"
    assert payload["ev_confidence"] == 0.97

    print("Plate-colour API state test passed.")


if __name__ == "__main__":
    main()
