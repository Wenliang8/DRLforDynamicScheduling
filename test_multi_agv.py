from src.scheduler.agv_scheduler import AGVScheduler, TransportManager

# Fake machine class for testing
class FakeMachine:
    def __init__(self, m_idx):
        self.m_idx = m_idx

    def job_arrival(self, job):
        print(f"[Machine {self.m_idx}] Job {job.j_idx} arrived")

# Fake job
class FakeJob:
    def __init__(self, j_idx):
        self.j_idx = j_idx

# 1️⃣ Create scheduler with multiple AGVs
scheduler = AGVScheduler(num_agvs=3, layout_size=(10, 10))

# 2️⃣ Create fake machines
machines = [FakeMachine(0), FakeMachine(1), FakeMachine(2), FakeMachine(3)]

# 3️⃣ Create TransportManager
tm = TransportManager(scheduler, machines)

# 4️⃣ Create jobs
jobs = [FakeJob(i) for i in range(3)]

# 5️⃣ Dispatch each job to a different AGV
print("\n=== TEST: Multi‑AGV Transport ===")
for i, job in enumerate(jobs):
    tm.request_transport(job, current_machine=i, next_machine=(i + 1) % len(machines))

print("\n=== TEST COMPLETE ===")
