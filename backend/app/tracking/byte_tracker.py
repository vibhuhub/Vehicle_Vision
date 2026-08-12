from ultralytics import YOLO


class ByteTrackerWrapper:

    def __init__(self):

        self.model = None

    def load(self, model_path):

        self.model = YOLO(model_path)

    def track(self, frame):

        results = self.model.track(

            source=frame,

            persist=True,

            tracker="bytetrack.yaml",

            verbose=False

        )

        return results