from glob import glob

from setuptools import find_packages, setup

package_name = 'ff_magpie_ros'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
        ('share/' + package_name + '/config/external', glob('config/external/*')),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/scripts', glob(package_name + '/scripts/*.py')),
    ],
    package_data={'': ['py.typed']},
    install_requires=['setuptools', 'plotly', 'scipy', 'paho-mqtt', 'pyyaml'],
    zip_safe=True,
    maintainer='Antlered-Snek',
    maintainer_email='devinhew01@gmail.com',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'vision_bridge = ff_magpie_ros.vision_bridge:main',
            'lidar_parser = ff_magpie_ros.lidar_parser:main',
            'histogram_generator = ff_magpie_ros.histogram_generator:main',
            'mqtt_bridge = ff_magpie_ros.mqtt_bridge:main',
            'serial_bridge = ff_magpie_ros.serial_bridge:main',
            'pilot_interface = ff_magpie_ros.pilot_interface:main',
            'map_saver = ff_magpie_ros.map_saver:main',
            'mission_planner = ff_magpie_ros.mission_planner:main',
            'place_test_fasteners = ff_magpie_ros.scripts.place_test_fasteners:main',
            'npz_viewer = ff_magpie_ros.scripts.npz_viewer:main',
        ],
    },
)
