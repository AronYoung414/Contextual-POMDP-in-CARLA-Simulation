from carla_two_context_env import CarlaContextEnv
import cv2
import time

# Create dry context environment
env = CarlaContextEnv(context_id=1)
obs = env.reset()

while True:
    img = env.step(0.3, 0.2)
    if img is not None:
        cv2.imshow("camera", img)
        if cv2.waitKey(1) == ord('q'):
            break
