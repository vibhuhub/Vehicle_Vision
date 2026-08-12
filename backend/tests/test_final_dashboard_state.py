from __future__ import annotations

from app.core.state import ApplicationState, RecognitionResult


def main() -> None:
    state = ApplicationState()

    final = RecognitionResult(
        plate="TN12X3198",
        vehicle_id=1,
        vehicle_type="car",
        plate_color="WHITE",
        plate_color_confidence=0.91,
        power_type="NON_EV",
        ev_confidence=0.97,
        consensus_text="TN12X3198",
        consensus_confidence=0.94,
        valid_plate=True,
        recognition_complete=True,
    )

    assert state.update_latest_final_recognition(final)
    assert state.snapshot()["latest_result"]["plate"] == "TN12X3198"

    temporary = RecognitionResult(
        plate=None,
        vehicle_type="car",
        plate_color="WHITE",
        power_type="NON_EV",
        valid_plate=False,
        recognition_complete=False,
    )

    state.update_latest_attempt(temporary)

    snapshot = state.snapshot()

    assert snapshot["latest_attempt"]["plate"] is None
    assert snapshot["latest_result"]["plate"] == "TN12X3198"
    assert snapshot["latest_final_recognition"]["plate"] == "TN12X3198"

    state.reset_latest_result()

    snapshot = state.snapshot()

    assert snapshot["latest_attempt"]["plate"] is None
    assert snapshot["latest_result"]["plate"] == "TN12X3198"

    print("Final dashboard state separation test passed.")


if __name__ == "__main__":
    main()
