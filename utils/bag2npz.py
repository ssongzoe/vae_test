# bag2npz.py
# ROS2 bag에서 양손 joint_trajectory 토픽을 읽어와서 20D+20D numpy npz 파일로 저장



import numpy as np

from rosbag2_py import SequentialReader, StorageOptions, ConverterOptions
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message


def _read_positions_from_jointtraj(msg, point_index: int):
    """trajectory_msgs/JointTrajectory -> positions array (D,)"""
    if len(msg.points) == 0:
        return None
    # point_index가 -1이면 마지막 point 선택
    pi = point_index if point_index >= 0 else (len(msg.points) - 1)
    pi = max(0, min(pi, len(msg.points) - 1))
    p = msg.points[pi]
    if len(p.positions) == 0:
        return None
    return np.asarray(p.positions, dtype=np.float32)


def dump_hand_jointtraj_to_npz_triple(
    bag_path: str,
    left_topic: str = "/left_hand/joint_trajectory",
    right_topic: str = "/right_hand/joint_trajectory",
    out_left: str = "hand_left20.npz",
    out_right: str = "hand_right20.npz",
    out_pair: str = "hand_bimanual40.npz",
    storage_id: str = "mcap",
    use_point_index: int = 0,
    pair_max_dt_ms: float = 50.0,  # 좌/우 timestamp 차이가 이 값 이내일 때만 페어로 저장
    drop_if_nan: bool = True,
):
    reader = SequentialReader()
    storage_options = StorageOptions(uri=bag_path, storage_id=storage_id)
    converter_options = ConverterOptions("cdr", "cdr")
    reader.open(storage_options, converter_options)

    topics = reader.get_all_topics_and_types()
    type_map = {t.name: t.type for t in topics}

    if left_topic not in type_map:
        raise ValueError(f"Left topic not found: {left_topic}. Available={list(type_map.keys())}")
    if right_topic not in type_map:
        raise ValueError(f"Right topic not found: {right_topic}. Available={list(type_map.keys())}")

    LeftMsg = get_message(type_map[left_topic])
    RightMsg = get_message(type_map[right_topic])

    # ---- 단독(left/right) 저장용 ----
    left_times, left_qs = [], []
    right_times, right_qs = [], []

    left_names = None
    right_names = None

    # ---- 페어링(bimanual) 저장용 ----
    pair_times, pair_qs = [], []
    pair_dt_ns = []  # 디버깅/분석용 (좌우 시간차)

    # 페어링을 위한 최신 샘플
    last_left_t, last_left_q = None, None
    last_right_t, last_right_q = None, None

    max_dt_ns = int(pair_max_dt_ms * 1e6)  # ms -> ns

    while reader.has_next():
        topic, data, t_ns = reader.read_next()
        t_ns = int(t_ns)

        if topic == left_topic:
            msg = deserialize_message(data, LeftMsg)
            if left_names is None:
                left_names = list(msg.joint_names)

            q = _read_positions_from_jointtraj(msg, use_point_index)
            if q is None:
                continue
            if drop_if_nan and np.isnan(q).any():
                continue

            left_times.append(t_ns)
            left_qs.append(q)

            last_left_t, last_left_q = t_ns, q

        elif topic == right_topic:
            msg = deserialize_message(data, RightMsg)
            if right_names is None:
                right_names = list(msg.joint_names)

            q = _read_positions_from_jointtraj(msg, use_point_index)
            if q is None:
                continue
            if drop_if_nan and np.isnan(q).any():
                continue

            right_times.append(t_ns)
            right_qs.append(q)

            last_right_t, last_right_q = t_ns, q

        else:
            continue

        # ---- 페어링 조건: 둘 다 있고, timestamp 차이가 threshold 이내 ----
        if last_left_q is not None and last_right_q is not None:
            dt = abs(last_left_t - last_right_t)
            if dt <= max_dt_ns:
                x = np.concatenate([last_left_q, last_right_q], axis=0)
                if (not drop_if_nan) or (not np.isnan(x).any()):
                    pair_times.append(max(last_left_t, last_right_t))
                    pair_qs.append(x)
                    pair_dt_ns.append(dt)

                # 중복 페어를 너무 많이 만들고 싶지 않으면,
                # 아래 두 줄을 켜서 "한 번 페어 만들면 둘 다 리셋" 정책으로 바꿀 수 있음.
                # last_left_t, last_left_q = None, None
                # last_right_t, last_right_q = None, None

    # ---- numpy로 변환 & 저장 ----
    def _stack_or_empty(lst):
        return np.stack(lst, axis=0) if len(lst) > 0 else np.zeros((0,), dtype=np.float32)

    left_q = _stack_or_empty(left_qs)
    right_q = _stack_or_empty(right_qs)
    pair_q = _stack_or_empty(pair_qs)

    left_t = np.asarray(left_times, dtype=np.int64)
    right_t = np.asarray(right_times, dtype=np.int64)
    pair_t = np.asarray(pair_times, dtype=np.int64)
    pair_dt_ns = np.asarray(pair_dt_ns, dtype=np.int64)

    np.savez(
        out_left,
        t=left_t,
        q=left_q,
        joint_names=np.asarray(left_names if left_names else [], dtype=object),
        source_topic=left_topic,
        use_point_index=use_point_index,
    )
    np.savez(
        out_right,
        t=right_t,
        q=right_q,
        joint_names=np.asarray(right_names if right_names else [], dtype=object),
        source_topic=right_topic,
        use_point_index=use_point_index,
    )
    np.savez(
        out_pair,
        t=pair_t,
        q=pair_q,
        left_joint_names=np.asarray(left_names if left_names else [], dtype=object),
        right_joint_names=np.asarray(right_names if right_names else [], dtype=object),
        left_topic=left_topic,
        right_topic=right_topic,
        use_point_index=use_point_index,
        pair_max_dt_ms=pair_max_dt_ms,
        pair_dt_ns=pair_dt_ns,
    )

    print(f"[LEFT ] saved {out_left}  q={left_q.shape}  t={left_t.shape}")
    print(f"[RIGHT] saved {out_right} q={right_q.shape} t={right_t.shape}")
    print(f"[PAIR ] saved {out_pair}  q={pair_q.shape}  t={pair_t.shape}  (max_dt_ms={pair_max_dt_ms})")

    if left_names is not None:
        print(f"Left joints: {len(left_names)}")
    if right_names is not None:
        print(f"Right joints: {len(right_names)}")
    if len(pair_dt_ns) > 0:
        print(f"Pair dt (ms): min={pair_dt_ns.min()/1e6:.3f}, mean={pair_dt_ns.mean()/1e6:.3f}, max={pair_dt_ns.max()/1e6:.3f}")


if __name__ == "__main__":
    dump_hand_jointtraj_to_npz_triple(
        bag_path="/jslee_volume/wuji_hand_1216",
        left_topic="/left_hand/joint_trajectory",
        right_topic="/right_hand/joint_trajectory",
        out_left="/home/ubuntu//action_vae/data/hand_left20.npz",
        out_right="/home/ubuntu/action_vae/data/hand_right20.npz",
        out_pair="/home/ubuntu/action_vae/data/hand_bimanual40.npz",
        storage_id="mcap",
        use_point_index=0,      # 필요하면 -1도 시험해봐 (마지막 waypoint)
        pair_max_dt_ms=50.0,    # 동기화 타이트하면 10~20ms로 줄여도 됨
    )
