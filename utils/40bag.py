import os
import shutil
import argparse
import numpy as np

from rosbag2_py import SequentialWriter, StorageOptions, ConverterOptions
from rosbag2_py._storage import TopicMetadata

from rclpy.serialization import serialize_message
from builtin_interfaces.msg import Time, Duration
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint


def ns_to_time_msg(t_ns: int) -> Time:
    msg = Time()
    msg.sec = int(t_ns // 1_000_000_000)
    msg.nanosec = int(t_ns % 1_000_000_000)
    return msg


def load_joint_names(npz, key, default_prefix, n):
    if key in npz:
        return [str(x) for x in npz[key].tolist()]
    return [f"{default_prefix}{i}" for i in range(n)]


def downsample_hold_last(t_src: np.ndarray, q_src: np.ndarray, t_dst: np.ndarray):
    """
    hold-last resampling:
      for each t_dst[k], pick the latest src index i where t_src[i] <= t_dst[k]
      (if none, use the first)
    """
    idx = np.searchsorted(t_src, t_dst, side="right") - 1
    idx[idx < 0] = 0
    return q_src[idx], idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True, help="input 40DoF npz (expects q:(N,40), t:(N,) ns)")
    ap.add_argument("--out_bag", required=True, help="output bag directory")
    ap.add_argument("--storage_id", default="mcap", choices=["mcap", "sqlite3"])
    ap.add_argument("--left_topic", default="/left_hand/joint_trajectory")
    ap.add_argument("--right_topic", default="/right_hand/joint_trajectory")
    ap.add_argument("--hz", type=float, default=100.0, help="target frequency (Hz), default=100")
    ap.add_argument("--overwrite", action="store_true", help="delete output dir if exists")
    ap.add_argument("--use_header_stamp", action="store_true",
                    help="set msg.header.stamp from resampled t (else stamp=0)")
    ap.add_argument("--max_gap_ms", type=float, default=50.0,
                    help="if nearest src sample is farther than this gap, drop that dst sample (ms). default=50")
    args = ap.parse_args()

    d = np.load(args.npz, allow_pickle=True)
    q = d["q"].astype(np.float32)
    if "t" not in d:
        raise ValueError("npz must include key 't' (int64 ns).")
    t = d["t"].astype(np.int64)

    assert q.ndim == 2 and q.shape[1] == 40, f"q must be (N,40). got {q.shape}"
    assert t.ndim == 1 and len(t) == len(q), f"t must be (N,), same length as q. got t={t.shape} q={q.shape}"

    # sort just in case
    order = np.argsort(t)
    t = t[order]
    q = q[order]

    # # build 100Hz timeline ## 100 Hz!!!!!
    # step_ns = int(round(1e9 / args.hz))  # 100Hz -> 10,000,000ns
    # t0 = int(t[0])
    # t1 = int(t[-1])
    # t_ds = np.arange(t0, t1 + 1, step_ns, dtype=np.int64)


    # # hold-last resample
    # q_ds, idx = downsample_hold_last(t, q, t_ds)

    # # optional: drop samples where the held src point is too far in time (avoid very stale hold)
    # # gap = t_dst - t_src[idx] (always >=0 in hold-last)
    # gap_ns = t_ds - t[idx]
    # keep = gap_ns <= int(args.max_gap_ms * 1e6)
    # t_ds = t_ds[keep]
    # q_ds = q_ds[keep]
    # gap_ns = gap_ns[keep]


    t_ds = t            
    q_ds = q              
    step_ns = None        





    # joint names
    left_names = load_joint_names(d, "left_joint_names", "j", 20)   # fallback: j0..j19
    right_names = load_joint_names(d, "right_joint_names", "j", 20) # fallback: j0..j19

    # # if only joint_names(40) exists, split
    # if "joint_names" in d and (("left_joint_names" not in d) or ("right_joint_names" not in d)):
    #     jn = [str(x) for x in d["joint_names"].tolist()]
    #     if len(jn) == 40:
    #         left_names = jn[:20]
    #         right_names = jn[20:]

    # output dir rules: rosbag2 writer.open requires target dir NOT to exist
    if os.path.exists(args.out_bag):
        if args.overwrite:
            shutil.rmtree(args.out_bag)
        else:
            raise RuntimeError(f"Output bag dir exists: {args.out_bag} (use --overwrite)")

    parent = os.path.dirname(args.out_bag)
    if parent:
        os.makedirs(parent, exist_ok=True)

    writer = SequentialWriter()
    writer.open(
        StorageOptions(uri=args.out_bag, storage_id=args.storage_id),
        ConverterOptions("cdr", "cdr"),
    )

    writer.create_topic(TopicMetadata(
        id=0,
        name=args.left_topic,
        type="trajectory_msgs/msg/JointTrajectory",
        serialization_format="cdr",
        offered_qos_profiles=[],
        type_description_hash="",
    ))
    writer.create_topic(TopicMetadata(
        id=1,
        name=args.right_topic,
        type="trajectory_msgs/msg/JointTrajectory",
        serialization_format="cdr",
        offered_qos_profiles=[],
        type_description_hash="",
    ))

    # fixed 10ms time_from_start (matches 100Hz)
    # dt_msg = Duration(sec=0, nanosec=step_ns)



    for i in range(len(t_ds)):

        if i == 0:
            dt_ns = 0
        else:
            dt_ns = int(t_ds[i] - t_ds[i-1])
        dt_msg = Duration(sec=dt_ns // 1_000_000_000, nanosec=dt_ns % 1_000_000_000)


        ts = int(t_ds[i])
        left_pos = q_ds[i, :20].astype(np.float64).tolist()
        right_pos = q_ds[i, 20:].astype(np.float64).tolist()

        mL = JointTrajectory()
        mL.joint_names = left_names
        if args.use_header_stamp:
            mL.header.stamp = ns_to_time_msg(ts)
        pL = JointTrajectoryPoint()
        pL.positions = left_pos
        pL.time_from_start = dt_msg
        mL.points = [pL]

        mR = JointTrajectory()
        mR.joint_names = right_names
        if args.use_header_stamp:
            mR.header.stamp = ns_to_time_msg(ts)
        pR = JointTrajectoryPoint()
        pR.positions = right_pos
        pR.time_from_start = dt_msg
        mR.points = [pR]

        writer.write(args.left_topic, serialize_message(mL), ts)
        writer.write(args.right_topic, serialize_message(mR), ts)

    print("Saved bag:", args.out_bag)
    print(f"src N={len(t)}  dst N={len(t_ds)}  target_hz={args.hz}  step_ns={step_ns}")
    print(f"drop rule: hold-last gap <= {args.max_gap_ms} ms")
    print(f"gap stats (ms): min={gap_ns.min()/1e6:.3f} mean={gap_ns.mean()/1e6:.3f} max={gap_ns.max()/1e6:.3f}")


if __name__ == "__main__":
    main()

"""
python3 /home/ubuntu/action_vae/utils/40bag.py \
  --npz /home/ubuntu/action_vae/output/both_vae_output_18_050403.npz \
  --out_bag /home/ubuntu/action_vae/output/bimanual40_bag_18_050403_ori \
  --storage_id mcap \
  --use_header_stamp

"""