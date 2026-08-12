from app.tracking.tracked_vehicle import TrackedVehicle


class TrackerManager:

    def __init__(self):

        self.vehicles = {}

    def update_vehicle(

        self,

        track_id,

        vehicle_type,

        confidence,

        bbox

    ):

        if track_id not in self.vehicles:

            self.vehicles[track_id] = TrackedVehicle(

                track_id,

                vehicle_type,

                confidence,

                bbox

            )

        else:

            self.vehicles[track_id].update(

                bbox,

                confidence

            )

    def remove_lost(self,max_missing=3):

        remove=[]

        for tid,v in self.vehicles.items():

            if v.missing_time>max_missing:

                remove.append(tid)

        for tid in remove:

            del self.vehicles[tid]

    def get_all(self):

        return list(self.vehicles.values())

    def clear(self):

        self.vehicles.clear()

    def stats(self):

        return {

            "active_tracks":len(self.vehicles)

        }