#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
import cv2
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import pyzed.sl as sl
import threading

# 1. Map ZED serials to topic prefixes
serial_topic_map = {
    "32543854": "zed_front",
    # "38903193": "zed_left",
    # "33535845": "zed_right"
}

class SingleZEDPublisher(threading.Thread):
    def __init__(self, node, serial_number, topic_prefix):
        threading.Thread.__init__(self)
        self.daemon = True
        self.serial_number = serial_number
        self.topic_prefix = topic_prefix
        self.bridge = CvBridge()
        self.zed = sl.Camera()
        self.node = node

        self.image_pub = self.node.create_publisher(Image, f'/{topic_prefix}/image_raw', 1)
        self.depth_pub = self.node.create_publisher(Image, f'/{topic_prefix}/depth/depth_registered', 1)

        init_params = sl.InitParameters()
        init_params.camera_resolution = sl.RESOLUTION.HD720
        init_params.depth_mode = sl.DEPTH_MODE.NEURAL
        init_params.coordinate_units = sl.UNIT.METER
        init_params.depth_minimum_distance = 0.2
        init_params.depth_maximum_distance = 20
        init_params.camera_fps = 60
        init_params.set_from_serial_number(int(serial_number))

        status = self.zed.open(init_params)
        if status != sl.ERROR_CODE.SUCCESS:
            self.node.get_logger().error(f"ZED Camera {serial_number} not opened: {status}")
            self.ready = False
        else:
            self.runtime_params = sl.RuntimeParameters()
            self.ready = True
            self.node.get_logger().info(f"✅ ZED Camera {serial_number} opened as {topic_prefix}")

    def run(self):
        if not self.ready:
            return
        image_zed = sl.Mat()
        depth_zed = sl.Mat()
        rate = self.node.create_rate(60)
        while rclpy.ok():
            if self.zed.grab(self.runtime_params) == sl.ERROR_CODE.SUCCESS:
                self.zed.retrieve_image(image_zed, sl.VIEW.LEFT)
                frame_rgba = image_zed.get_data()
                frame_rgb = cv2.cvtColor(frame_rgba, cv2.COLOR_RGBA2RGB)
                ros_image = self.bridge.cv2_to_imgmsg(frame_rgb, encoding='bgr8')
                ros_image.header.stamp = self.node.get_clock().now().to_msg()
                ros_image.header.frame_id = f"{self.topic_prefix}_camera_frame"
                self.image_pub.publish(ros_image)

                self.zed.retrieve_measure(depth_zed, sl.MEASURE.DEPTH)
                depth_data = depth_zed.get_data()
                ros_depth = self.bridge.cv2_to_imgmsg(depth_data, encoding='32FC1')
                ros_depth.header.stamp = self.node.get_clock().now().to_msg()
                ros_depth.header.frame_id = f"{self.topic_prefix}_camera_frame"
                self.depth_pub.publish(ros_depth)
            rate.sleep()
        self.zed.close()

class MultiZEDManager(Node):
    def __init__(self):
        super().__init__('multi_zed_camera_publisher')
        self.zed_publishers = []
        # List all ZEDs
        camera_list = sl.Camera.get_device_list()
        if not camera_list:
            self.get_logger().error("❌ No ZED cameras detected.")
            exit(1)

        # Only launch publishers for serials in the map
        for cam in camera_list:
            serial = str(cam.serial_number)
            if serial in serial_topic_map:
                publisher = SingleZEDPublisher(self, serial, serial_topic_map[serial])
                if publisher.ready:
                    self.zed_publishers.append(publisher)
            else:
                self.get_logger().warn(f"ZED {serial} not mapped. Skipping.")

    def run(self):
        for pub in self.zed_publishers:
            pub.start()
        try:
            rclpy.spin(self)
        except KeyboardInterrupt:
            pass
        for pub in self.zed_publishers:
            pub.zed.close()

if __name__ == "__main__":
    rclpy.init()
    manager = MultiZEDManager()
    manager.run()
    rclpy.shutdown()
