import random
import numpy as np
from locust import HttpUser, task, between

DATA = np.load("data/test_1000.npz")["images"]
SAMPLES = [DATA[i].tolist() for i in range(50)]


class InferenceUser(HttpUser):
    wait_time = between(0.01, 0.05)

    @task
    def predict(self):
        payload = {"image": random.choice(SAMPLES)}
        self.client.post("/predict", json=payload)
