from setuptools import find_packages, setup

setup(
    name="pi05_agent_sim",
    version="0.1.0",
    packages=find_packages(),
    package_data={"pi05_agent_sim": ["assets/*.xml"]},
)
