#!/usr/bin/env python3

"""Forward configured ROS messages to MQTT topics."""

import json
import math
import ssl
from pathlib import Path
from typing import Any

from ament_index_python.packages import get_package_share_directory

import paho.mqtt.client as mqtt

import rclpy
from rclpy.node import Node

from rosidl_runtime_py.convert import message_to_ordereddict
from rosidl_runtime_py.utilities import get_message

from std_msgs.msg import String

import yaml


def _json_safe(value: Any) -> Any:
    """Replace non-finite floats recursively so the result is valid JSON."""
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    # LaserScan ranges can contain infinity when the sensor sees no return.
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _parse_subscription(route: str) -> tuple[str, str, str]:
    """Split one config entry into message type, ROS topic, and MQTT topic."""
    parts = route.split('|')
    if len(parts) != 3 or not all(part.strip() for part in parts):
        # Keep the error actionable when a new route is added incorrectly.
        raise ValueError(
            'Each subscriptions entry must be '
            '"package/msg/Type|ros_topic|mqtt_topic"'
        )
    return parts[0].strip(), parts[1].strip(), parts[2].strip()


class MQTTBridge(Node):
    """Forward configured ROS topics as JSON to MQTT."""

    def __init__(self) -> None:
        super().__init__('mqtt_bridge')

        # These parameters are shared with the bridge's section in params.yaml.
        self.declare_parameter('credentials_file', '')
        self.declare_parameter('mqtt_client_id', 'ff_magpie_ros')
        self.declare_parameter('mqtt_keepalive', 60)
        self.declare_parameter('mqtt_qos', 1)
        self.declare_parameter('ros_queue_depth', 10)
        self.declare_parameter('subscriptions', [])

        # Keep secrets out of params.yaml; use the installed config by default,
        # while allowing a different credentials file to be selected.
        credentials_file = str(self.get_parameter('credentials_file').value)
        if not credentials_file:
            credentials_file = str(
                Path(get_package_share_directory('ff_magpie_ros'))
                / 'config'
                / 'mqtt_credentials.yaml'
            )
        self._credentials = self._load_credentials(Path(credentials_file))

        # Invalid settings fail at startup rather than silently changing
        # delivery reliability or message buffering.
        qos = int(self.get_parameter('mqtt_qos').value)
        if qos not in (0, 1, 2):
            raise ValueError('mqtt_qos must be 0, 1, or 2')
        keepalive = int(self.get_parameter('mqtt_keepalive').value)
        if keepalive <= 0:
            raise ValueError('mqtt_keepalive must be greater than zero')
        queue_depth = int(self.get_parameter('ros_queue_depth').value)
        if queue_depth <= 0:
            raise ValueError('ros_queue_depth must be greater than zero')
        routes = [
            _parse_subscription(str(route))
            for route in self.get_parameter('subscriptions').value
        ]
        if not routes:
            raise ValueError(
                'At least one MQTT bridge subscription is required'
            )

        # Resolve ROS interface names at startup, so misspelled types are
        # reported before the bridge begins processing messages.
        subscriptions = []
        for type_name, ros_topic, mqtt_topic in routes:
            message_type = get_message(type_name)
            subscriptions.append(
                (message_type, ros_topic, mqtt_topic)
            )

        # Use the MQTT v2 callback API and verify the broker's TLS certificate.
        client = mqtt.Client(
            callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
            client_id=str(self.get_parameter('mqtt_client_id').value),
        )
        client.username_pw_set(
            self._credentials['username'],
            self._credentials['password'],
        )
        client.tls_set(
            cert_reqs=ssl.CERT_REQUIRED,
            tls_version=ssl.PROTOCOL_TLS_CLIENT,
        )
        client.on_connect = self._on_connect
        self._mqtt_client = client

        # Create subscriptions before starting Paho's background network loop;
        # if a ROS topic is invalid, no MQTT thread is left running.
        self._subscriptions = [
            self.create_subscription(
                message_type,
                ros_topic,
                self._make_callback(mqtt_topic, qos),
                queue_depth,
            )
            for message_type, ros_topic, mqtt_topic in subscriptions
        ]

        # Paho handles network I/O on its own thread so ROS callbacks can
        # enqueue outgoing messages without waiting for a broker round trip.
        client.connect(
            self._credentials['host'],
            self._credentials['port'],
            keepalive=keepalive,
        )
        client.loop_start()
        self.get_logger().info(
            f'Forwarding {len(self._subscriptions)} ROS topic(s) to MQTT'
        )

    @staticmethod
    def _load_credentials(credentials_path: Path) -> dict[str, Any]:
        """Read broker connection details from the private YAML file."""
        with credentials_path.open(encoding='utf-8') as credentials_file:
            data = yaml.safe_load(credentials_file)
        try:
            # Credentials use the same ROS-parameter-shaped layout as
            # params.yaml.
            values = data['mqtt_bridge']['ros__parameters']
            return {
                'host': str(values['hivemq_host']),
                'port': int(values['hivemq_port']),
                'username': str(values['username']),
                'password': str(values['password']),
            }
        except (KeyError, TypeError) as error:
            raise ValueError(
                'MQTT credentials file must define '
                'mqtt_bridge.ros__parameters '
                'with hivemq_host, hivemq_port, username, and password'
            ) from error

    def _on_connect(
        self,
        client: mqtt.Client,
        userdata: Any,
        flags: Any,
        reason_code: Any,
        properties: Any,
    ) -> None:
        # A TCP connection alone does not mean the broker accepted the login.
        if reason_code.is_failure:
            self.get_logger().error(
                f'MQTT connection failed: {reason_code}'
            )
        else:
            self.get_logger().info('Connected to MQTT broker')

    def _make_callback(self, mqtt_topic: str, qos: int) -> Any:
        def publish_message(message: Any) -> None:
            # std_msgs/String often already contains JSON (camera telemetry).
            # Preserve it exactly; encode structured ROS messages as JSON.
            if isinstance(message, String):
                payload = message.data
            else:
                payload = json.dumps(
                    _json_safe(message_to_ordereddict(message)),
                    separators=(',', ':'),
                    allow_nan=False,
                )
            result = self._mqtt_client.publish(
                mqtt_topic,
                payload=payload,
                qos=qos,
            )
            # publish() queues work asynchronously; rc reports whether it
            # could be queued, not whether the broker has acknowledged it.
            if result.rc != mqtt.MQTT_ERR_SUCCESS:
                self.get_logger().error(
                    'Failed to publish ROS message to MQTT topic '
                    f'{mqtt_topic}: '
                    f'{mqtt.error_string(result.rc)}'
                )

        return publish_message

    def close(self) -> None:
        """Disconnect cleanly and stop Paho's network thread."""
        self._mqtt_client.disconnect()
        self._mqtt_client.loop_stop()


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node: MQTTBridge | None = None
    try:
        node = MQTTBridge()
        rclpy.spin(node)
    except KeyboardInterrupt:
        # Treat Ctrl+C as the normal ROS node shutdown path.
        pass
    finally:
        if node is not None:
            node.close()
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
