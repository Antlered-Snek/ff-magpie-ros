import math
from typing import Optional

import rclpy
from rclpy.node import Node
from rclpy.duration import Duration
from rclpy.time import Time
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Path
import tf2_ros


def yaw_from_quat(q) -> float:
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


def normalize_angle(a: float) -> float:
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


class Nav2DifferentialClamp(Node):
    def __init__(self) -> None:
        super().__init__('nav2_differential_clamp')

        self.declare_parameter('global_frame', 'map')
        self.declare_parameter('base_frame', 'base_link')
        self.declare_parameter('plan_topic', '/plan')
        self.declare_parameter('cmd_vel_topic', 'cmd_vel_smoothed')
        self.declare_parameter('lookahead_dist', 0.65)
        self.declare_parameter('goal_xy_tol', 0.22)
        self.declare_parameter('drive_speed', 0.60)       # Above 0.5 m/s floor
        self.declare_parameter('rotate_speed', 0.80)      # rad/s
        self.declare_parameter('enter_rotate_rad', 0.40)  # ~23 deg
        self.declare_parameter('exit_rotate_rad', 0.15)   # ~8.6 deg
        self.declare_parameter('control_hz', 20.0)

        self.global_frame	= self.get_parameter('global_frame').value
        self.base_frame		= self.get_parameter('base_frame').value
        self.lookahead_dist = float(self.get_parameter('lookahead_dist').value)
        self.goal_xy_tol 	= float(self.get_parameter('goal_xy_tol').value)
        self.drive_speed 	= float(self.get_parameter('drive_speed').value)
        self.rotate_speed 	= float(self.get_parameter('rotate_speed').value)
        self.enter_rotate 	= float(self.get_parameter('enter_rotate_rad').value)
        self.exit_rotate 	= float(self.get_parameter('exit_rotate_rad').value)
        hz = float(self.get_parameter('control_hz').value)

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.plan: Optional[Path] = None
        self.mode = 'IDLE'  # IDLE | ROTATE | DRIVE

        self.create_subscription(Path, self.get_parameter('plan_topic').value, self._on_plan, 10)
        self.cmd_pub = self.create_publisher(Twist, self.get_parameter('cmd_vel_topic').value, 10)
        self.timer = self.create_timer(1.0 / hz, self._tick)

    def _on_plan(self, msg: Path) -> None:
        if msg.poses:
            self.plan = msg
            if self.mode == 'IDLE':
                self.mode = 'ROTATE'

    def _stop(self) -> None:
        self.cmd_pub.publish(Twist())

    def _tick(self) -> None:
        if not self.plan or not self.plan.poses:
            self._stop()
            return

        try:
            tf = self.tf_buffer.lookup_transform(
                self.global_frame,
                self.base_frame,
                Time(),
                timeout=Duration(seconds=0.15),
            )
        except Exception:
            self._stop()
            return

        rx = tf.transform.translation.x
        ry = tf.transform.translation.y
        ryaw = yaw_from_quat(tf.transform.rotation)

        goal = self.plan.poses[-1].pose.position
        goal_dist = math.hypot(goal.x - rx, goal.y - ry)
        if goal_dist <= self.goal_xy_tol:
            self.plan = None
            self.mode = 'IDLE'
            self._stop()
            return

        # Pick first waypoint at least lookahead_dist ahead, else final goal.
        target = self.plan.poses[-1].pose.position
        for ps in self.plan.poses:
            px, py = ps.pose.position.x, ps.pose.position.y
            if math.hypot(px - rx, py - ry) >= self.lookahead_dist:
                target = ps.pose.position
                break

        dx = target.x - rx
        dy = target.y - ry
        desired_yaw = math.atan2(dy, dx)
        err = normalize_angle(desired_yaw - ryaw)

        if self.mode == 'ROTATE':
            if abs(err) <= self.exit_rotate:
                self.mode = 'DRIVE'
        else:
            if abs(err) > self.enter_rotate:
                self.mode = 'ROTATE'

        cmd = Twist()
        if self.mode == 'ROTATE':
            cmd.angular.z = math.copysign(self.rotate_speed, err)
        elif self.mode == 'DRIVE':
            cmd.linear.x = self.drive_speed
        self.cmd_pub.publish(cmd)


def main() -> None:
    rclpy.init()
    node = Nav2DifferentialClamp()
    try:
        rclpy.spin(node)
    finally:
        node._stop()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()