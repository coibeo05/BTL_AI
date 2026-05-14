!pip
install
roboflow

from roboflow import Roboflow

rf = Roboflow(api_key="MWXu6xJf4tH5kIp70ah1")
project = rf.workspace("baobao-rpcqi").project("plate-t7je7")
version = project.version(1)
dataset = version.download("yolov8")
