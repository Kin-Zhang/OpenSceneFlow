import numpy as np
import pickle, h5py, os, time
from pathlib import Path
from tqdm import tqdm

from typing import Tuple, cast

def check_h5py_file_exists(h5py_file: Path, timestamps: list, verbose: bool = False) -> bool:
    if not h5py_file.exists():
        return False
    
    log_id = h5py_file.name.split(".")[0]
    try:
        with h5py.File(h5py_file, 'r') as f:
            for timestamp in timestamps:
                if str(timestamp) not in f.keys():
                    # delete the file if the timestamp is not in the file
                    # and it will reprocess this scene file
                    if verbose:
                        print(f"\n--- WARNING [data]: {log_id} has no {timestamp}, will be deleted the scene h5py.")
                    os.remove(h5py_file)
                    return False
    except Exception as e:
        if verbose:
            print(f"\n--- WARNING [data]: {log_id} has error: {e}, will be deleted the scene h5py.")
        os.remove(h5py_file)
        return False
    if verbose:
        print(f'\n--- INFO [data]: {log_id} has been processed with total {len(timestamps)} timestamps.')
    return True

def create_reading_index(data_dir: Path, flow_inside_check=False):
    pkl_file_name = 'index_total.pkl' if not flow_inside_check else 'index_flow.pkl'
    start_time = time.time()
    data_index = []
    for file_name in tqdm(os.listdir(data_dir), ncols=100):
        if not file_name.endswith(".h5"):
            continue
        scene_id = file_name.split(".")[0]
        timestamps = []
        with h5py.File(data_dir/file_name, 'r') as f:
            if flow_inside_check:
                for key in f.keys():
                    if 'flow' in f[key]:
                        # print(f"Found flow in {scene_id} at {key}")
                        timestamps.append(key)
            else:
                timestamps.extend(f.keys())
        timestamps.sort(key=lambda x: int(x)) # make sure the timestamps are in order
        for timestamp in timestamps:
            data_index.append([scene_id, timestamp])

    with open(data_dir/pkl_file_name, 'wb') as f:
        pickle.dump(data_index, f)
        print(f"Create {pkl_file_name} index Successfully, cost: {time.time() - start_time:.2f} s")

def find_closest_integer_in_ref_arr(query_int, ref_arr) -> Tuple[int, int, int]:
    """Find the closest integer to any integer inside a reference array, and the corresponding difference.

    In our use case, the query integer represents a nanosecond-discretized timestamp, and the
    reference array represents a numpy array of nanosecond-discretized timestamps.

    Instead of sorting the whole array of timestamp differences, we just
    take the minimum value (to speed up this function).

    Args:
        query_int: query integer,
        ref_arr: Numpy array of integers

    Returns:
        integer, representing the closest integer found in a reference array to a query
        integer, representing the integer difference between the match and query integers
    """
    closest_ind = np.argmin(np.absolute(ref_arr - query_int))
    closest_int = cast(
        int, ref_arr[closest_ind]
    )  # mypy does not understand numpy arrays
    int_diff = np.absolute(query_int - closest_int)
    return closest_ind, closest_int, int_diff

## ====> nuScenes to Argoverse Mapping

NusNamMap = {
    'noise': 'NONE',
    'animal': 'ANIMAL',
    'human.pedestrian.adult': 'PEDESTRIAN',
    'human.pedestrian.child': 'PEDESTRIAN',
    'human.pedestrian.construction_worker': 'PEDESTRIAN',
    'human.pedestrian.personal_mobility': 'PEDESTRIAN',
    'human.pedestrian.police_officer': 'PEDESTRIAN',
    'human.pedestrian.stroller': 'STROLLER',
    'human.pedestrian.wheelchair': 'WHEELCHAIR',
    'movable_object.barrier': 'NONE',
    'movable_object.debris': 'NONE',
    'movable_object.pushable_pullable': 'NONE',
    'movable_object.trafficcone': 'CONSTRUCTION_CONE',
    'static_object.bicycle_rack': 'NONE',
    'vehicle.bicycle': 'BICYCLE',
    'vehicle.bus.bendy': 'ARTICULATED_BUS',
    'vehicle.bus.rigid': 'BUS',
    'vehicle.car': 'REGULAR_VEHICLE',
    'vehicle.construction': 'LARGE_VEHICLE',
    'vehicle.emergency.ambulance': 'LARGE_VEHICLE',
    'vehicle.emergency.police': 'REGULAR_VEHICLE',
    'vehicle.motorcycle': 'MOTORCYCLE',
    'vehicle.trailer': 'VEHICULAR_TRAILER',
    'vehicle.truck': 'TRUCK',
    'flat.driveable_surface': 'NONE',
    'flat.other': 'NONE',
    'flat.sidewalk': 'NONE',
    'flat.terrain': 'NONE',
    'static.manmade': 'NONE',
    'static.other': 'NONE',
    'static.vegetation': 'NONE',
    'vehicle.ego': 'NONE'
}

## ====> MAN to Argoverse Mapping
ManNamMap = {
    "animal": 'NONE',
    "human.pedestrian.adult": 'PEDESTRIAN',
    "human.pedestrian.child": 'PEDESTRIAN',
    "human.pedestrian.construction_worker": 'PEDESTRIAN',
    "human.pedestrian.personal_mobility": 'PEDESTRIAN',
    "human.pedestrian.police_officer": 'PEDESTRIAN',
    "human.pedestrian.stroller": 'STROLLER',
    "human.pedestrian.wheelchair": 'WHEELCHAIR',
    "movable_object.barrier": 'NONE',
    "movable_object.debris": 'NONE',
    "movable_object.pushable_pullable": 'NONE',
    "movable_object.trafficcone": 'CONSTRUCTION_CONE',
    "static_object.bicycle_rack": 'NONE',
    "static_object.traffic_sign": 'SIGN',
    "vehicle.bicycle": 'BICYCLE',
    "vehicle.bus.bendy": 'ARTICULATED_BUS',
    "vehicle.bus.rigid": 'BUS',
    "vehicle.car": 'REGULAR_VEHICLE',
    "vehicle.construction": 'LARGE_VEHICLE',
    "vehicle.emergency.ambulance": 'LARGE_VEHICLE',
    "vehicle.emergency.police": 'REGULAR_VEHICLE',
    "vehicle.motorcycle": 'MOTORCYCLE',
    "vehicle.trailer": 'VEHICULAR_TRAILER',
    "vehicle.truck": 'TRUCK',
    "vehicle.train": 'NONE',
    "vehicle.other": 'NONE',
    "vehicle.ego_trailer": 'NONE',
}