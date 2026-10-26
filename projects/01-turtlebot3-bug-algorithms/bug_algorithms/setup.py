from glob import glob

from setuptools import find_packages, setup

package_name = "bug_algorithms"

setup(
    name=package_name,
    version="1.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
        ("share/" + package_name + "/worlds", glob("worlds/*.world")),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Gil-IN",
    maintainer_email="33787316+Gil-IN@users.noreply.github.com",
    description="Bug0 / Bug1 / Bug2 reactive navigation for TurtleBot3 (ROS 2)",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "bug_node = bug_algorithms.bug_node:main",
        ],
    },
)
