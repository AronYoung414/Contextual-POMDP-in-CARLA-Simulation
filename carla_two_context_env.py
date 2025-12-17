import carla
import numpy as np
import random
import time
import cv2


class CarlaContextEnv:
    def __init__(self, host="localhost", port=2000, context_id=0):
        """
        context_id = 0 → Dry (sunny)
        context_id = 1 → Wet (light rain + low friction)
        """
        self.context_id = context_id

        # Connect to the simulator
        self.client = carla.Client(host, port)
        self.client.set_timeout(10.0)
        self.world = self.client.get_world()
        self.blueprints = self.world.get_blueprint_library()

        self.ego_vehicle = None
        self.camera = None
        self.camera_image = None

    # ----------------------------------------------------------------------
    # Context Definitions (only weather + friction)
    # ----------------------------------------------------------------------
    def apply_context(self):
        if self.context_id == 0:
            # DRY Context
            weather = carla.WeatherParameters(
                cloudiness=10.0,
                precipitation=0.0,
                precipitation_deposits=0.0,
                sun_altitude_angle=70.0,
                wetness=0.0
            )
            self.world.set_weather(weather)
            self.set_vehicle_friction(3.0)  # default tire friction

        elif self.context_id == 1:
            # WET Context (light rain + slippery road)
            weather = carla.WeatherParameters(
                cloudiness=50.0,
                precipitation=30.0,  # light rain
                precipitation_deposits=20.0,
                sun_altitude_angle=45.0,
                wetness=80.0
            )
            self.world.set_weather(weather)
            self.set_vehicle_friction(1.0)  # reduced friction (slippery)

    # ----------------------------------------------------------------------
    # Vehicle Friction
    # ----------------------------------------------------------------------
    def set_vehicle_friction(self, friction_value):
        if self.ego_vehicle is None:
            return

        physics = self.ego_vehicle.get_physics_control()
        for wheel in physics.wheels:
            wheel.tire_friction = friction_value
        self.ego_vehicle.apply_physics_control(physics)

    # ----------------------------------------------------------------------
    # Reset: spawn vehicle + camera + apply context
    # ----------------------------------------------------------------------
    def reset(self):
        # Destroy previous actors
        self.cleanup()

        # Choose a random spawn point
        spawn_points = self.world.get_map().get_spawn_points()
        spawn_point = random.choice(spawn_points)

        # Spawn ego vehicle
        vehicle_bp = self.blueprints.find("vehicle.tesla.model3")
        self.ego_vehicle = self.world.try_spawn_actor(vehicle_bp, spawn_point)

        # Apply context AFTER spawning ego vehicle
        self.apply_context()

        # Attach camera
        self._setup_camera()

        # Wait until the camera produces its first frame
        for _ in range(10):
            self.world.tick()
            if self.camera_image is not None:
                break

        return self.camera_image

    # ----------------------------------------------------------------------
    # Camera Setup
    # ----------------------------------------------------------------------
    def _setup_camera(self):
        camera_bp = self.blueprints.find("sensor.camera.rgb")
        camera_bp.set_attribute("image_size_x", "256")
        camera_bp.set_attribute("image_size_y", "144")
        camera_bp.set_attribute("fov", "90")

        transform = carla.Transform(
            carla.Location(x=1.5, z=1.6)
        )

        self.camera = self.world.spawn_actor(camera_bp, transform,
                                             attach_to=self.ego_vehicle)

        self.camera.listen(lambda data: self._process_camera_image(data))

    def _process_camera_image(self, image):
        """Convert raw BGRA image to an RGB numpy array."""
        array = np.frombuffer(image.raw_data, dtype=np.uint8)
        array = np.reshape(array, (image.height, image.width, 4))[:, :, :3]
        self.camera_image = array  # store the latest frame

    # ----------------------------------------------------------------------
    # Step: apply simple control and return image
    # ----------------------------------------------------------------------
    def step(self, throttle=0.3, steer=0.0, brake=0.0):
        control = carla.VehicleControl(
            throttle=float(throttle),
            steer=float(steer),
            brake=float(brake)
        )
        self.ego_vehicle.apply_control(control)

        self.world.tick()

        return self.camera_image

    # ----------------------------------------------------------------------
    # Cleanup
    # ----------------------------------------------------------------------
    def cleanup(self):
        if self.camera is not None:
            self.camera.stop()
            self.camera.destroy()
            self.camera = None

        if self.ego_vehicle is not None:
            self.ego_vehicle.destroy()
            self.ego_vehicle = None

    # ----------------------------------------------------------------------
    # Destructor
    # ----------------------------------------------------------------------
    def __del__(self):
        self.cleanup()
