"""Shared schedule for the bottle-cap learning-rate diagnostic."""
FULL = (5000, 8000, 10000, 12000)
PROBE = sorted(set(range(3000, 12001, 500)) | {5100, 5160, 5250})
RATES = {'control':'4e-4', 'medium':'2e-4', 'low':'1e-4'}
LATE = (8000, 10000, 12000)

