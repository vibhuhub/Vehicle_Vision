from app.tracking.tracker_manager import TrackerManager

tracker = TrackerManager()

tracker.update_vehicle(
    track_id=1,
    vehicle_type="car",
    confidence=0.94,
    bbox=(100, 150, 320, 280),
)

tracker.update_vehicle(
    track_id=2,
    vehicle_type="truck",
    confidence=0.91,
    bbox=(500, 180, 820, 420),
)

print("\nTracker Statistics:")
print(tracker.stats())

print("\nTracked Vehicles:")
for vehicle in tracker.get_all():
    print(vehicle.to_dict())

tracker.clear()

print("\nAfter Clear:")
print(tracker.stats())