#Файл для загрузки размеченного датасета с портала roboflow

from roboflow import Roboflow
rf = Roboflow(api_key="Cw2aCWCoInARYl4fvCz6")
project = rf.workspace("gorinich7772s-workspace").project("my-first-project-baztu")
version = project.version(5)
dataset = version.download("yolo26")