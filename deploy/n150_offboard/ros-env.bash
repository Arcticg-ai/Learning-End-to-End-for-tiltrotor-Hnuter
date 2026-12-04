# Source before using the bundled px4_msgs from a ROS 2 shell.
_hnuter_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
if [[ ! -r /opt/ros/jazzy/setup.bash ]]; then
    printf '%s\n' 'ROS 2 Jazzy was not found at /opt/ros/jazzy. See README.md.' >&2
    return 1
fi
source /opt/ros/jazzy/setup.bash || return
export AMENT_PREFIX_PATH="$_hnuter_root${AMENT_PREFIX_PATH:+:$AMENT_PREFIX_PATH}"
export LD_LIBRARY_PATH="$_hnuter_root/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$_hnuter_root/lib/python3.12/site-packages${PYTHONPATH:+:$PYTHONPATH}"
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}"
unset _hnuter_root
