import numpy as np


def Tour_formulas(Datas):
    # Column indices
    COL_TIMESTAMP = 0
    COL_LOCATION = 1
    COL_VISITORS = 2
    COL_RESOURCE = 3
    COL_AIR = 4
    COL_NOISE = 5
    COL_PEAK = 7
    COL_SAT = 8
    COL_X = 11
    COL_Y = 12

    locations = np.unique(Datas[:, COL_LOCATION])
    COST_FACTOR = 10.0  # multiplier for cost
    KM_PER_UNIT = 0.5  # each timestamp step = 0.5 km (example)
    IDLE_THRESHOLD = 0.1  # threshold for idle time
    CARBON_FACTOR = 0.2  # CO₂ units per resource usage unit
    COMPLAINT_THRESHOLD = 3  # satisfaction below this = complaint

    EVAL = []
    for loc in locations:
        mask = Datas[:, COL_LOCATION] == loc
        data = Datas[mask]

        # Total Tour Duration
        total_duration = np.max(data[:, COL_TIMESTAMP]) - np.min(data[:, COL_TIMESTAMP])

        # Total Distance Traveled (use t-SNE dimensions as coordinates)
        dx = np.diff(data[:, COL_X])
        dy = np.diff(data[:, COL_Y])
        total_distance = np.sum(np.sqrt(dx ** 2 + dy ** 2))

        # Idle Time (time with minimal movement)
        step_dist = np.sqrt(dx ** 2 + dy ** 2)
        idle_time = np.sum(step_dist < IDLE_THRESHOLD)

        # Total Tour Cost
        total_cost = np.sum((data[:, COL_VISITORS] * data[:, COL_RESOURCE]) * COST_FACTOR)

        # Cost per Kilometer
        cost_per_km = total_cost / total_distance if total_distance > 0 else 0

        # Cost per Person
        total_people = np.sum(data[:, COL_VISITORS])
        cost_per_person = total_cost / total_people if total_people > 0 else 0

        # Detour Ratio (extra distance / straight-line distance)
        straight_line = np.sqrt(
            (data[-1, COL_X] - data[0, COL_X]) ** 2 +
            (data[-1, COL_Y] - data[0, COL_Y]) ** 2
        )
        detour_ratio = total_distance / straight_line if straight_line > 0 else 0

        # Vehicle Utilization Rate
        peak_hours = np.sum(data[:, COL_PEAK] == 1)
        vehicle_utilization = peak_hours / len(data)

        # Customer Satisfaction Score (CSAT)
        csat = np.mean(data[:, COL_SAT])

        # Tour Completion Rate (assume completed if visited all time slots)
        tour_completion = len(data) / (total_duration + 1) if total_duration > 0 else 1

        # Complaint Rate
        complaints = np.sum(data[:, COL_SAT] < COMPLAINT_THRESHOLD)
        complaint_rate = complaints / len(data)

        # Carbon Emissions per Tour
        carbon_emission = np.sum(data[:, COL_RESOURCE]) * CARBON_FACTOR

        EVAL.append([
            loc, total_cost, cost_per_km, cost_per_person, total_duration,
            idle_time, total_distance, detour_ratio, vehicle_utilization,
            csat, tour_completion, complaint_rate, carbon_emission
        ])

    results = np.array(EVAL, dtype=float)
    summed_metrics = np.sum(results[:, 1:], axis=0, keepdims=True)
    Eval = np.hstack(([0], summed_metrics[0]))
    return Eval


def evaluate_error(sp, act):
    A = np.squeeze(act)
    B = np.squeeze(sp)
    r = []
    x = []
    for i in range(len(A)):
        R = A[i]
        X = B[i]
        if R == 0 or X == 0:
            continue
        r.append(R)
        x.append(X)

    points = np.zeros(len(x))
    abs_r = np.zeros(len(x))
    abs_x = np.zeros(len(x))
    abs_r_x = np.zeros(len(x))
    abs_x_r = np.zeros(len(x))
    abs_r_x__r = np.zeros(len(x))
    for j in range(1, len(x)):
        points[j] = abs(x[j] - x[j - 1])
    for i in range(len(r)):
        abs_r[i] = abs(r[i])
    for i in range(len(r)):
        abs_x[i] = abs(x[i])
    for i in range(len(r)):
        abs_r_x[i] = abs(r[i] - x[i])
    for i in range(len(r)):
        abs_x_r[i] = abs(x[i] - r[i])
    for i in range(len(r)):
        abs_r_x__r[i] = abs((r[i] - x[i]) / r[i])
    mpe = (100 / len(x)) * sum(abs_r_x__r)  # Mean Error Percentage
    smape = (1 / len(x)) * sum(abs_r_x / ((abs_r + abs_x) / 2))
    mase = sum(abs_r_x) / ((1 / (len(x) - 1)) * sum(points))
    mae = sum(abs_r_x) / len(r)
    rmse = (sum(abs_x_r ** 2) / len(r)) ** 0.5
    nmse = (sum(abs_r_x ** 2) / sum(abs_r ** 2))  # Normalized Mean Squared Error
    mse = sum((r[i] - x[i]) ** 2 for i in range(len(r))) / len(r)  # Mean Squared Error
    onenorm = sum(abs_r_x)
    twonorm = (sum(abs_r_x ** 2) ** 0.5)
    infinitynorm = max(abs_r_x)
    mape = (100 / len(x)) * sum(abs_r_x / abs_r)  # Mean Absolute Percentage Error
    accuracy = 1 - (np.abs(sum(np.asarray(r) - np.asarray(x))) / sum(np.asarray(r)))
    EVAL_ERR = [mpe, smape, rmse, mase, mae, mse, nmse, onenorm, twonorm, infinitynorm, mape, accuracy]
    return EVAL_ERR

