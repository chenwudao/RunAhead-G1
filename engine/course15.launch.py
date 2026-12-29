"""ROS 2 Humble launch entry point for the local simulation and its monitor."""
import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument,ExecuteProcess
from launch.substitutions import LaunchConfiguration
def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('case_id',default_value='150022'),
        ExecuteProcess(cmd=['bash',os.path.join(os.path.dirname(os.path.abspath(__file__)),'demo15.sh'),'ros',LaunchConfiguration('case_id')],output='screen')
    ])
