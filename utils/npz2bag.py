import os,shutil
import numpy as np

import rclpy
from rclpy.serialization import serialize_message
from rosbag2_py import SequentialWriter, StorageOptions, ConverterOptions, TopicMetadata

from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from builtin_interfaces.msg import Duration

def npz_to_bag(npz_path: str, out_bag_dir: str,
               topic: str = "/right_hand/joint_trajectory",
               storage_id: str = "mcap"):

    d = np.load(npz_path, allow_pickle=True)
    t = d["t"].astype(np.int64)        # (N,)
    q = d["q"].astype(np.float32)      # (N,20)
    joint_names = d["joint_names"].tolist() if "joint_names" in d else [f"j{i}" for i in range(q.shape[1])]

    assert t.ndim == 1 and q.ndim == 2 and len(t) == len(q)

    if os.path.exists(out_bag_dir):
        shutil.rmtree(out_bag_dir)

    writer = SequentialWriter()
    writer.open(
        StorageOptions(uri=out_bag_dir, storage_id=storage_id),
        ConverterOptions("cdr", "cdr")
    )

    writer.create_topic(TopicMetadata(
        id=0,
        name=topic,
        type="trajectory_msgs/msg/JointTrajectory",
        serialization_format="cdr",
    ))

    for i in range(len(t)):
        msg = JointTrajectory()
        msg.joint_names = joint_names

        pt = JointTrajectoryPoint()
        pt.positions = q[i].tolist()
        pt.time_from_start = Duration(sec=0, nanosec=0)  # 컨트롤러가 이 필드를 쓰면 나중에 수정 가능
        msg.points = [pt]

        serialized = serialize_message(msg)
        writer.write(topic, serialized, int(t[i]))  # bag timestamp(ns)

    print(f"Saved bag: {out_bag_dir}  msgs={len(t)} topic={topic}")

if __name__ == "__main__":
    rclpy.init()
    npz_to_bag(
        npz_path="/home/ubuntu/action_vae/output/right_vae_recon_output.npz",
        out_bag_dir="/home/ubuntu/action_vae/output/right_vae_output_bag",
        topic="/right_hand/joint_trajectory",
        storage_id="mcap",
    )
    rclpy.shutdown()
