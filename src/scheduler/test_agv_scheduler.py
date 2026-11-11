from src.scheduler.agv_scheduler import AGVScheduler

scheduler = AGVScheduler(num_agvs=3)
scheduler.train()
scheduler.evaluate()