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

# 1. Create AGV scheduler
scheduler = AGVScheduler(num_agvs=1, layout_size=(10, 10))

# 2. Create fake machines
machines = [FakeMachine(0), FakeMachine(1)]

# 3. Create TransportManager
tm = TransportManager(scheduler, machines)

# 4. Create a job
job = FakeJob(0)

# 5. Request transport from machine 0 → machine 1
print("\n=== TEST: Request Transport ===")
tm.request_transport(job, current_machine=0, next_machine=1)

print("\n=== TEST COMPLETE ===")
